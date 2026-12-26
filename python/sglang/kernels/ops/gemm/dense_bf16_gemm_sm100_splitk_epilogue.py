# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Vendored from flashinfer-ai/flashinfer PR #4266 at 629147317d4149a12e53bcef27808bac380c283f.
# With FlashInfer #7443 (854a896b3f) applied.
"""Blackwell low-M BF16/FP16 GEMM with an in-kernel cluster split-K reduction.

Each cluster rank accumulates an exact K slice in FP32. Peers publish partials
to rank 0 through DSMEM; rank 0 reduces, casts, and stores once. The public
``A[M, K] @ B[K, N]`` problem is swapped internally, so tile dimensions below
use kernel coordinates: kernel-M carries public N and kernel-N carries public M.
"""

from __future__ import annotations

import dataclasses

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.math as cute_math
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Int32
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

#: Per-CTA SMEM capacity reported by CuTeDSL on SM100/SM103.
_SMEM_CAPACITY_BYTES = 227 * 1024

#: K extent of one CTA tile.
_CTA_K = 128

#: Kernel-M tiles; 64 increases CTA count for low-M decode shapes.
_SUPPORTED_MMA_M = (64, 128)

#: Kernel-N tile sizes; kernel-N carries public M, which the grid tiles.
_SUPPORTED_MMA_N = (8, 16, 32)

#: Physical cluster-K sizes; split 1 compiles out the DSMEM path.
_SUPPORTED_SPLIT_K = (1, 2, 3, 4, 8, 16)

#: Default bound on public M for this low-M policy; callers may raise it with ``max_m``.
_MAX_M = 32

#: Bytes per FP32 partial exchanged through DSMEM.
_FP32_BYTES = 4

#: DSMEM mailbox base alignment, in bytes.
_MAILBOX_ALIGN_BYTES = 128

#: Size and alignment of one mbarrier, in bytes.
_MBARRIER_BYTES = 8

#: Size and alignment of the TMEM base pointer slot.
_TMEM_POINTER_BYTES = 4

#: Bytes per BF16/FP16 element.
_AB_ELEMENT_BYTES = 2

#: Alignment of the A/B shared-memory buffers.
_AB_BUFFER_ALIGN_BYTES = 1024

#: A/B pipeline stage bounds.
_MIN_AB_STAGES = 2
_MAX_AB_STAGES = 12


@dataclasses.dataclass(frozen=True, slots=True)
class SplitKTactic:
    """One specialization; mma_m carries public N and mma_n carries public M."""

    mma_m: int
    mma_n: int
    split_k: int
    ab_stages: int


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _smem_bytes(
    tactic: SplitKTactic,
    ab_stages: int,
) -> int:
    """Mirror the device allocator's shared-memory layout."""
    cursor = (
        _align_up(
            tactic.mma_m * _CTA_K * _AB_ELEMENT_BYTES * ab_stages,
            _AB_BUFFER_ALIGN_BYTES,
        )
        + tactic.mma_n * _CTA_K * _AB_ELEMENT_BYTES * ab_stages
    )

    cursor = _align_up(cursor, _MBARRIER_BYTES)
    cursor += 2 * ab_stages * _MBARRIER_BYTES
    cursor += 3 * _MBARRIER_BYTES
    cursor = _align_up(cursor, _TMEM_POINTER_BYTES)
    cursor += _TMEM_POINTER_BYTES

    if tactic.split_k == 1:
        return cursor

    return (
        _align_up(
            _align_up(cursor, _MAILBOX_ALIGN_BYTES)
            + (tactic.split_k - 1) * tactic.mma_m * tactic.mma_n * _FP32_BYTES,
            _MBARRIER_BYTES,
        )
        + _MBARRIER_BYTES
    )


def _max_ab_stages_for(
    tactic: SplitKTactic,
    smem_capacity: int,
) -> int:
    return next(
        (
            stages
            for stages in range(_MAX_AB_STAGES, -1, -1)
            if _smem_bytes(tactic, stages) <= smem_capacity
        ),
        0,
    )


def validate_tactic(
    tactic: SplitKTactic,
    m: int,
    n: int,
    k: int,
    *,
    smem_capacity: int = _SMEM_CAPACITY_BYTES,
    max_m: int = _MAX_M,
) -> None:
    """Reject a tactic that cannot serve ``(m, n, k)``."""
    if tactic.mma_m not in _SUPPORTED_MMA_M:
        raise ValueError(f"unsupported mma_m={tactic.mma_m}")
    if tactic.mma_n not in _SUPPORTED_MMA_N:
        raise ValueError(f"unsupported mma_n={tactic.mma_n}")
    if tactic.split_k not in _SUPPORTED_SPLIT_K:
        raise ValueError(f"unsupported split_k={tactic.split_k}")
    if not _MIN_AB_STAGES <= tactic.ab_stages <= _MAX_AB_STAGES:
        raise ValueError(
            f"ab_stages must be in [{_MIN_AB_STAGES}, {_MAX_AB_STAGES}], "
            f"got {tactic.ab_stages}"
        )
    if not 1 <= m <= max_m:
        raise ValueError(f"this low-M policy requires 1 <= M <= {max_m}, got {m}")
    if n <= 0:
        raise ValueError(f"N must be positive, got {n}")
    if k <= 0 or k % _CTA_K or (k // _CTA_K) % tactic.split_k:
        raise ValueError(
            f"K={k} with CTA_K={_CTA_K} does not divide evenly across "
            f"split_k={tactic.split_k}"
        )
    smem_bytes = _smem_bytes(tactic, tactic.ab_stages)
    if smem_bytes > smem_capacity:
        raise ValueError(
            f"tactic {tactic} needs {smem_bytes} B of shared memory but only "
            f"{smem_capacity} B are available; max ab_stages is "
            f"{_max_ab_stages_for(tactic, smem_capacity)}"
        )


def default_tactic(m: int, n: int, k: int) -> SplitKTactic:
    """Choose the default occupancy-oriented tactic.

    The rules are tuned for M <= 32; a larger-M caller passes its own tactic.
    """
    if n <= 512:
        mma_m = 64
        mma_n = 16 if n == 512 and m > 24 else 8
        requested_split = 4
    else:
        mma_n = 8 if m <= 8 else 16 if m <= 16 else 32
        if n <= 3072:
            mma_m = 128 if m <= 16 else 64
            requested_split = 4 if m <= 16 else 2
        elif n < 8192:
            mma_m = 64
            requested_split = 2
        else:
            mma_m = 128 if k <= 1024 and m <= 24 else 64
            requested_split = 1

    if k <= 4 * _CTA_K:
        requested_split = 1
    split_k = next(
        split_k
        for split_k in reversed(_SUPPORTED_SPLIT_K)
        if split_k <= requested_split and (k // _CTA_K) % split_k == 0
    )
    tactic = SplitKTactic(mma_m, mma_n, split_k, _MIN_AB_STAGES)
    max_stages = _max_ab_stages_for(tactic, _SMEM_CAPACITY_BYTES)
    tactic = dataclasses.replace(
        tactic,
        ab_stages=(
            _MIN_AB_STAGES
            if k <= 2 * _CTA_K and m > 8
            else min(max_stages, 6)
            if k <= 4 * _CTA_K
            else max_stages
        ),
    )
    validate_tactic(tactic, m, n, k)
    return tactic


__all__ = [
    "SplitKTactic",
    "default_tactic",
    "dflash_conv_prepare_applies",
    "run_splitk_dense",
    "run_splitk_dense_silu",
    "run_splitk_dense_gate",
    "run_dflash_conv_prepare",
]


@dsl_user_op
def _map_shared_rank(
    smem_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    """Map an SMEM pointer into a peer CTA's address space."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                smem_ptr.toint(loc=loc, ip=ip).ir_value(),
                peer_cta_rank_in_cluster.ir_value(),
            ],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _ld_global_v4_u32(ptr, *, loc=None, ip=None):
    ptr_i64 = llvm.ptrtoint(T.i64(), ptr.llvm_ptr, loc=loc, ip=ip)
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [ptr_i64],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip),
        llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip),
        llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip),
        llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip),
    )


@dsl_user_op
def _conv_st_v4_bf16(
    out_ptr,
    x0_u4,
    x1_u4,
    b0_u4,
    b1_u4,
    d0_0,
    d0_1,
    has_prev,
    *,
    loc=None,
    ip=None,
):
    """Apply a 2-tap grouped BF16 conv from register-cached activations and store v4."""
    o_i64 = llvm.ptrtoint(T.i64(), out_ptr.llvm_ptr, loc=loc, ip=ip)

    def _pair_ptx(x0r: str, x1r: str, b0r: str, b1r: str, outr: str) -> str:
        return (
            f"  shl.b32 u0, {x0r}, 16; mov.b32 fl0, u0; and.b32 u1, {x0r}, 0xffff0000; mov.b32 fh0, u1;\n"
            f"  shl.b32 u2, {b0r}, 16; mov.b32 fbl0, u2; and.b32 u3, {b0r}, 0xffff0000; mov.b32 fbh0, u3;\n"
            "  add.f32 fbl0, fbl0, $17; add.f32 fbh0, fbh0, $17; mul.f32 ol, fbl0, fl0; mul.f32 oh, fbh0, fh0;\n"
            f"  @p shl.b32 u0, {x1r}, 16; @p mov.b32 fl1, u0; @p and.b32 u1, {x1r}, 0xffff0000; @p mov.b32 fh1, u1;\n"
            f"  @p shl.b32 u2, {b1r}, 16; @p mov.b32 fbl1, u2; @p and.b32 u3, {b1r}, 0xffff0000; @p mov.b32 fbh1, u3;\n"
            "  @p add.f32 fbl1, fbl1, $18; @p add.f32 fbh1, fbh1, $18; @p fma.rn.f32 ol, fbl1, fl1, ol; @p fma.rn.f32 oh, fbh1, fh1, oh;\n"
            f"  cvt.rn.bf16x2.f32 {outr}, oh, ol;\n"
        )

    ptx = (
        "{\n"
        "  .reg .b32 oa, ob, oc, od, u0, u1, u2, u3;\n"
        "  .reg .f32 fl0, fh0, fl1, fh1, fbl0, fbh0, fbl1, fbh1, ol, oh;\n"
        "  .reg .pred p;\n"
        "  setp.ne.s32 p, $19, 0;\n"
        + _pair_ptx("$1", "$5", "$9", "$13", "oa")
        + _pair_ptx("$2", "$6", "$10", "$14", "ob")
        + _pair_ptx("$3", "$7", "$11", "$15", "oc")
        + _pair_ptx("$4", "$8", "$12", "$16", "od")
        + "  st.global.v4.u32 [$0], {oa, ob, oc, od};\n"
        "}"
    )
    llvm.inline_asm(
        None,
        [
            o_i64,
            x0_u4[0],
            x0_u4[1],
            x0_u4[2],
            x0_u4[3],
            x1_u4[0].ir_value(),
            x1_u4[1].ir_value(),
            x1_u4[2].ir_value(),
            x1_u4[3].ir_value(),
            b0_u4[0],
            b0_u4[1],
            b0_u4[2],
            b0_u4[3],
            b1_u4[0],
            b1_u4[1],
            b1_u4[2],
            b1_u4[3],
            d0_0.ir_value(),
            d0_1.ir_value(),
            has_prev.ir_value(),
        ],
        ptx,
        "l,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,f,f,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_conv_st_v4_bf16(
    x0_ptr,
    x1_ptr,
    out_ptr,
    b0_u4,
    b1_u4,
    d0_0,
    d0_1,
    has_prev,
    *,
    loc=None,
    ip=None,
):
    """Apply a 2-tap grouped BF16 conv to 8 contiguous channels in one v4 load/store."""
    x0_i64 = llvm.ptrtoint(T.i64(), x0_ptr.llvm_ptr, loc=loc, ip=ip)
    x1_i64 = llvm.ptrtoint(T.i64(), x1_ptr.llvm_ptr, loc=loc, ip=ip)
    o_i64 = llvm.ptrtoint(T.i64(), out_ptr.llvm_ptr, loc=loc, ip=ip)

    def _pair_ptx(x0r: str, x1r: str, b0r: str, b1r: str, outr: str) -> str:
        return (
            f"  shl.b32 u0, {x0r}, 16; mov.b32 fl0, u0; and.b32 u1, {x0r}, 0xffff0000; mov.b32 fh0, u1;\n"
            f"  shl.b32 u2, {b0r}, 16; mov.b32 fbl0, u2; and.b32 u3, {b0r}, 0xffff0000; mov.b32 fbh0, u3;\n"
            "  add.f32 fbl0, fbl0, $11; add.f32 fbh0, fbh0, $11; mul.f32 ol, fbl0, fl0; mul.f32 oh, fbh0, fh0;\n"
            f"  @p shl.b32 u0, {x1r}, 16; @p mov.b32 fl1, u0; @p and.b32 u1, {x1r}, 0xffff0000; @p mov.b32 fh1, u1;\n"
            f"  @p shl.b32 u2, {b1r}, 16; @p mov.b32 fbl1, u2; @p and.b32 u3, {b1r}, 0xffff0000; @p mov.b32 fbh1, u3;\n"
            "  @p add.f32 fbl1, fbl1, $12; @p add.f32 fbh1, fbh1, $12; @p fma.rn.f32 ol, fbl1, fl1, ol; @p fma.rn.f32 oh, fbh1, fh1, oh;\n"
            f"  cvt.rn.bf16x2.f32 {outr}, oh, ol;\n"
        )

    ptx = (
        "{\n"
        "  .reg .b32 x0a, x0b, x0c, x0d, x1a, x1b, x1c, x1d, oa, ob, oc, od, u0, u1, u2, u3;\n"
        "  .reg .f32 fl0, fh0, fl1, fh1, fbl0, fbh0, fbl1, fbh1, ol, oh;\n"
        "  .reg .pred p;\n"
        "  ld.global.v4.u32 {x0a, x0b, x0c, x0d}, [$0];\n"
        "  setp.ne.s32 p, $13, 0;\n"
        "  @p ld.global.v4.u32 {x1a, x1b, x1c, x1d}, [$1];\n"
        + _pair_ptx("x0a", "x1a", "$3", "$7", "oa")
        + _pair_ptx("x0b", "x1b", "$4", "$8", "ob")
        + _pair_ptx("x0c", "x1c", "$5", "$9", "oc")
        + _pair_ptx("x0d", "x1d", "$6", "$10", "od")
        + "  st.global.v4.u32 [$2], {oa, ob, oc, od};\n"
        "}"
    )
    llvm.inline_asm(
        None,
        [
            x0_i64,
            x1_i64,
            o_i64,
            b0_u4[0],
            b0_u4[1],
            b0_u4[2],
            b0_u4[3],
            b1_u4[0],
            b1_u4[1],
            b1_u4[2],
            b1_u4[3],
            d0_0.ir_value(),
            d0_1.ir_value(),
            has_prev.ir_value(),
        ],
        ptx,
        "l,l,l,r,r,r,r,r,r,r,r,f,f,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_shared_remote_v4(
    value0,
    value1,
    value2,
    value3,
    smem_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Publish four FP32 partials into a peer's SMEM, crediting 16 bytes."""
    llvm.inline_asm(
        None,
        [
            _map_shared_rank(
                smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
            ).ir_value(),
            value0.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value1.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value2.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value3.bitcast(Int32).ir_value(loc=loc, ip=ip),
            _map_shared_rank(
                mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
            ).ir_value(),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
        "[$0], {$1, $2, $3, $4}, [$5];",
        "r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _mbarrier_wait_acquire_cluster(
    mbar_ptr: cute.Pointer,
    phase: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """``cute.arch.mbarrier_wait`` with ``.acquire.cluster`` semantics.

    The peers' ``st.async`` complete-tx operations release at cluster scope; the
    default ``.acquire.cta`` wait does not synchronize with other CTAs' threads.
    """
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(),
            phase.ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "P1, [$0], $1, 10000000;\n\t"
        "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tcgen05_fence(*, before: bool, loc=None, ip=None) -> None:
    """``tcgen05.fence::{before,after}_thread_sync`` around an mbarrier hand-off of
    tcgen05 work (PTX ISA canonical tcgen05 synchronization patterns)."""
    llvm.inline_asm(
        None,
        [],
        f"tcgen05.fence::{'before' if before else 'after'}_thread_sync;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


#: Rank that gathers partials and stores the output.
OWNER_RANK = 0


def _sigmoid_f32(v):
    return cute_math.rcp(cute_math.exp(v * -1.0) + 1.0)


#: Epilogue modes; "none" preserves the vendored store path byte-for-byte.
_EPILOGUE_MODES = ("none", "silu", "gate", "dflash_conv_prepare")

#: Named barrier for the gate epilogue's SMEM staging round-trip.
_GATE_BARRIER_ID = 7

#: Alignment of the gate epilogue SMEM tile.
_GATE_TILE_ALIGN_BYTES = 16


class SplitKDenseGemmKernel:
    """Standalone BF16/FP16 GEMM with a cluster-local split-K reduction."""

    def __init__(
        self,
        *,
        tactic: SplitKTactic,
        use_pdl: bool,
        has_bias: bool,
        epilogue_mode: str = "none",
        epilogue_scale: float = 1.0,
        epilogue_group: int = 1,
    ) -> None:
        self.acc_dtype = cutlass.Float32
        self.cta_m = tactic.mma_m
        self.cta_n = tactic.mma_n
        self.cta_k = _CTA_K
        self.num_ab_stage = tactic.ab_stages
        self.split_k = tactic.split_k
        self.use_pdl = use_pdl
        self.has_bias = has_bias
        self.epilogue_mode = epilogue_mode
        self.epilogue_scale = epilogue_scale
        self.epilogue_group = epilogue_group

        if epilogue_mode not in _EPILOGUE_MODES:
            raise ValueError(f"unsupported epilogue_mode={epilogue_mode}")
        if epilogue_mode == "dflash_conv_prepare":
            if has_bias:
                raise ValueError("dflash_conv_prepare epilogue does not support bias")
            if tactic.mma_m < 64 or tactic.mma_m % 64:
                raise ValueError(
                    f"dflash_conv_prepare requires mma_m divisible by 64, got {tactic.mma_m}"
                )
            if epilogue_group < 1 or (epilogue_group & (epilogue_group - 1)):
                raise ValueError(
                    f"dflash_conv_prepare requires power-of-two block_size, got {epilogue_group}"
                )
            if tactic.split_k == 1:
                conv_smem = (
                    _align_up(
                        _smem_bytes(tactic, tactic.ab_stages), _GATE_TILE_ALIGN_BYTES
                    )
                    + tactic.mma_m * tactic.mma_n * _FP32_BYTES
                )
                if conv_smem > _SMEM_CAPACITY_BYTES:
                    raise ValueError(
                        f"dflash_conv_prepare needs {conv_smem} B of shared memory; "
                        f"only {_SMEM_CAPACITY_BYTES} B available"
                    )
            else:
                conv_smem = _smem_bytes(tactic, tactic.ab_stages) + _MBARRIER_BYTES
                if conv_smem > _SMEM_CAPACITY_BYTES:
                    raise ValueError(
                        f"dflash_conv_prepare needs {conv_smem} B of shared memory; "
                        f"only {_SMEM_CAPACITY_BYTES} B available"
                    )
        if epilogue_mode == "gate":
            if tactic.split_k != 1:
                raise ValueError("gate epilogue requires split_k=1")
            if has_bias:
                raise ValueError("gate epilogue does not support bias")
            if epilogue_group < 2 or tactic.mma_m % epilogue_group:
                raise ValueError(
                    f"gate epilogue_group={epilogue_group} must divide "
                    f"mma_m={tactic.mma_m}"
                )
            gate_out_elems = (tactic.mma_m // epilogue_group) * tactic.mma_n
            if gate_out_elems % 128:
                raise ValueError(
                    f"gate tile ({tactic.mma_m}, {tactic.mma_n}) gives "
                    f"{gate_out_elems} outputs; must be a multiple of 128"
                )
            gate_smem = (
                _align_up(_smem_bytes(tactic, tactic.ab_stages), _GATE_TILE_ALIGN_BYTES)
                + tactic.mma_m * tactic.mma_n * _FP32_BYTES
            )
            if gate_smem > _SMEM_CAPACITY_BYTES:
                raise ValueError(
                    f"gate epilogue needs {gate_smem} B of shared memory; "
                    f"only {_SMEM_CAPACITY_BYTES} B available"
                )

        self.threads_per_cta = 256
        self.epilog_threads = 128
        self.mma_tiler_mn = (tactic.mma_m, tactic.mma_n)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        self.cluster_shape = (1, tactic.split_k, 1)

        values_per_thread = (tactic.mma_m * tactic.mma_n) // self.epilog_threads
        if values_per_thread % 4:
            raise ValueError(
                f"CTA tile ({tactic.mma_m}, {tactic.mma_n}) gives "
                f"{values_per_thread} "
                "values per epilogue thread; remote stores require a multiple of 4"
            )
        self.mailbox_elements = (
            (tactic.split_k - 1) * self.epilog_threads * values_per_thread
        )
        self.expected_transaction_bytes = self.mailbox_elements * _FP32_BYTES

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        bias: cute.Tensor,
        x: cute.Tensor,
        out: cute.Tensor,
        stream: _cuda.CUstream,
        base: cute.Tensor = None,
    ):
        # Grid-y packs output-N tile and cluster rank.
        self.kernel(a, b, c, bias, x, out, x if base is None else base).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(utils.get_smem_capacity_in_bytes("sm_100")),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        mA: cute.Tensor,  # (Gemm_M, Gemm_K, Gemm_L), K-major
        mB: cute.Tensor,  # (Gemm_N, Gemm_K, Gemm_L), K-major
        mC: cute.Tensor,  # (Gemm_M, Gemm_N, Gemm_L), M-major
        mBias: cute.Tensor,  # Broadcast bias; dead when has_bias=False
        mX: cute.Tensor,  # Gate activation; dead unless epilogue_mode="gate"
        mOut: cute.Tensor,  # Gate output; dead unless epilogue_mode="gate"
        mBase: cute.Tensor,  # Side-0 base kernel [2, H] for dflash_conv_prepare
    ):
        """Allocate storage and dispatch the specialized warps."""
        stages = self.num_ab_stage

        ab_dtype = mA.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
            utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )

        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )

        acc_layout = cute_ext.make_tmem_layout_acc(
            tiled_mma, self.mma_tiler_mn, acc_stage=1
        )
        c_tiler_mn = (self.cta_m, self.cta_n)

        bar_full = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(stages),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_empty = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(stages),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_tma_epilog = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_mma_epilog = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_tmem_alloc = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_TMEM_POINTER_BYTES,
        ).iterator

        if cutlass.const_expr(self.split_k > 1):
            mailbox = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout(self.mailbox_elements),
                alignment=_MAILBOX_ALIGN_BYTES,
            )
            bar_reduce = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(1),
                alignment=_MBARRIER_BYTES,
            ).iterator
            bar_bcast = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(1),
                alignment=_MBARRIER_BYTES,
            ).iterator
        else:
            # Dummy operands for the compile-time-elided reduction.
            mailbox = sA
            bar_reduce = bar_mma_epilog
            bar_bcast = bar_mma_epilog

        if cutlass.const_expr(self.epilogue_mode == "gate"):
            gate_tile = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout((self.cta_m, self.cta_n)),
                alignment=_GATE_TILE_ALIGN_BYTES,
            )
        elif cutlass.const_expr(self.epilogue_mode == "dflash_conv_prepare"):
            # Reuse the split-K mailbox after reduction completes (zero extra SMEM).
            if cutlass.const_expr(self.split_k > 1):
                gate_tile = cute.make_tensor(
                    mailbox.iterator,
                    cute.make_layout((self.cta_m, self.cta_n)),
                )
            else:
                gate_tile = cute_ext.allocate(
                    cutlass.Float32,
                    cute.AddressSpace.smem,
                    cute.make_layout((self.cta_m, self.cta_n)),
                    alignment=_GATE_TILE_ALIGN_BYTES,
                )
        else:
            gate_tile = mailbox

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)

                if cutlass.const_expr(self.split_k > 1):
                    # Owner arrival plus peer transaction-byte credits.
                    cute.arch.mbarrier_init(bar_reduce, 1)
                    cute.arch.mbarrier_init(bar_bcast, 1)

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k > 1):
            # Publish peer barriers before cross-CTA stores.
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()

        # Host validation guarantees an equal, tail-free K partition.
        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count

        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_wait()

        # Warp 3 is idle; warps 4-7 run the epilogue.
        if warp_idx == 0:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)),
                sA,
                cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                k_tile_start,
                k_tile_count,
                True,
            )
        elif warp_idx == 1:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                sB,
                cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_tile_start,
                k_tile_count,
                False,
            )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full,
                bar_empty,
                bar_mma_epilog,
                bar_tmem_alloc,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
            )
        elif warp_idx >= 4:
            self.epilog_warp(
                bar_tma_epilog,
                bar_mma_epilog,
                bar_tmem_alloc,
                tmem_base_ptr,
                acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx))
                if cutlass.const_expr(self.epilogue_mode == "dflash_conv_prepare")
                else cute.local_tile(mBias, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.arch.thread_idx()[0] - 128,
                mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
                mailbox,
                bar_reduce,
                bar_bcast,
                split_rank,
                gate_tile,
                mX,
                mOut,
                bidx,
                n_idx,
                mBase,
                mBias,
            )

    @cute.experimental.jit
    def dma_warp(
        self,
        bar_full,
        bar_empty,
        bar_tma_epilog,
        g_tile: cute.Tensor,
        s_tile: cute.Tensor,
        cta_v_map: cute.Layout,
        k_tile_start: cutlass.Int32,
        k_tile_count: cutlass.Int32,
        is_a: cutlass.Constexpr,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(not is_a and self.use_pdl):
            cute.arch.griddepcontrol_wait()

        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(
                        s_tile.element_type,
                        cute.slice_(s_tile.layout, (None, None, None, 0)),
                    ),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_tile_start + k_tile],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

        if cutlass.const_expr(is_a and self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(not is_a and self.has_bias):
            cute.arch.mbarrier_arrive(bar_tma_epilog)
        self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def _drain_producer(
        self,
        bar_empty,
        empty_phase: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self,
        bar_full,
        bar_empty,
        bar_mma_epilog,
        bar_tmem_alloc,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        mma_inst_tile_k: cutlass.Constexpr,
        k_tile_count: cutlass.Int32,
    ):
        num_tmem_cols = 256
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            cute.arch.mbarrier_wait(bar_full + stage, full_phase)
            _tcgen05_fence(before=False)
            for k_block in range(mma_inst_tile_k):
                if k_block == 0:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                else:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, True)
                cute_ext.dot(
                    mma_atom,
                    cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                    cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                    accumulator,
                )
            with cute.arch.elect_one():
                tcgen05.commit(bar_empty + stage, None, self.cta_group)
            if stage == self.num_ab_stage - 1:
                full_phase = full_phase ^ 1

        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        # The release arrival must land in phase 1. Made while phase 0 is still
        # open, it counts toward phase 0, and the parity-1 wait can then pass
        # before the epilogue has read TMEM.
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        _tcgen05_fence(before=False)
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_tma_epilog,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        gBias_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        mailbox,
        bar_reduce,
        bar_bcast,
        split_rank: cutlass.Int32,
        gate_tile,
        mX: cute.Tensor,
        mOut: cute.Tensor,
        bidx: cutlass.Int32,
        n_idx: cutlass.Int32,
        mBase_in: cute.Tensor,
        mD1_out: cute.Tensor,
    ):
        # Wait until MMA publishes the TMEM base pointer.
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _tcgen05_fence(before=False)

        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
            acc_layout,
        )[((None, None), 0, 0, 0)]

        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                c_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)

        # Match each epilogue thread's TMEM partition in RMEM.
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(
            self.acc_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        rD = cute_ext.allocate(
            c_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        if cutlass.const_expr(self.has_bias):
            bias_dtype = gBias_tile.element_type
            rBias = cute_ext.allocate(
                bias_dtype,
                cute.AddressSpace.rmem,
                rmem_layout,
                alignment=32,
            )
            rBiasAcc = cute_ext.allocate(
                self.acc_dtype,
                cute.AddressSpace.rmem,
                rmem_layout,
                alignment=32,
            )
            if split_rank == OWNER_RANK:
                cute.arch.mbarrier_wait(bar_tma_epilog, 0)
                cute_ext.partition_and_copy(
                    cute.make_tiled_copy_D(
                        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), bias_dtype),
                        tiled_copy_t2r,
                    ).get_slice(epi_tid),
                    cute.flat_divide(gBias_tile, epi_tile)[None, None, 0, 0],
                    rBias,
                )
                rBiasAcc.store(rBias.load().to(self.acc_dtype))

        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        _tcgen05_fence(before=False)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        # Make tcgen05.ld visible before TMEM release and RMEM use.
        cute.arch.fence_view_async_tmem_load()
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        # Peers publish FP32 partials; only rank 0 reduces and stores.
        if cutlass.const_expr(self.split_k > 1):
            assert cute.size(rmem_layout) == self.mailbox_elements // (
                (self.split_k - 1) * self.epilog_threads
            )
            values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
            values_per_peer = cutlass.const_expr(
                self.epilog_threads * values_per_thread
            )
            if split_rank != OWNER_RANK:
                for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                    _store_shared_remote_v4(
                        rAcc[value_idx],
                        rAcc[value_idx + 1],
                        rAcc[value_idx + 2],
                        rAcc[value_idx + 3],
                        mailbox.iterator
                        + (split_rank - Int32(1)) * values_per_peer
                        + epi_tid * values_per_thread
                        + value_idx,
                        bar_reduce,
                        Int32(OWNER_RANK),
                    )
            else:
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_reduce, self.expected_transaction_bytes
                    )
                _mbarrier_wait_acquire_cluster(bar_reduce, Int32(0))
                for peer in cutlass.range_constexpr(self.split_k - 1):
                    for value_idx in cutlass.range_constexpr(values_per_thread):
                        rAcc[value_idx] = (
                            rAcc[value_idx]
                            + mailbox[
                                peer * values_per_peer
                                + epi_tid * values_per_thread
                                + value_idx
                            ]
                        )

        if cutlass.const_expr(self.epilogue_mode == "dflash_conv_prepare"):
            rows = cute.size(mOut, mode=[0])
            hs = cute.size(mOut, mode=[1])
            g_per_tile = self.cta_m // 4
            num_groups = hs // 16
            bsz = cutlass.Int32(self.epilogue_group)
            rows_per_rank = self.cta_n // self.split_k
            use_cluster_bcast = (
                self.split_k > 1
                and self.cta_n % self.split_k == 0
                and rows_per_rank >= 1
                and (g_per_tile * 2) % 4 == 0
            )
            d0_elems_per_rank = rows_per_rank * g_per_tile * 2
            # Peers reuse their unused mailbox to receive only their assigned rows of d0.
            if cutlass.const_expr(use_cluster_bcast):
                if split_rank != OWNER_RANK:
                    if epi_tid == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar_bcast, d0_elems_per_rank * _FP32_BYTES
                        )
            if split_rank == OWNER_RANK:
                if cutlass.const_expr(self.split_k > 1):
                    cute.arch.barrier(
                        barrier_id=_GATE_BARRIER_ID,
                        number_of_threads=self.epilog_threads,
                    )
                rRound = cute_ext.allocate(
                    self.acc_dtype,
                    cute.AddressSpace.rmem,
                    rmem_layout,
                    alignment=32,
                )
                rRound.store(rAcc.load().to(c_dtype).to(self.acc_dtype))
                sGate_epi = cute.flat_divide(gate_tile, epi_tile)
                cute_ext.partition_and_copy(
                    thr_t2r, rRound, sGate_epi[None, None, 0, 0]
                )
                cute.arch.barrier(
                    barrier_id=_GATE_BARRIER_ID,
                    number_of_threads=self.epilog_threads,
                )
                total_mg = g_per_tile * self.cta_n
                for it in cutlass.range_constexpr(
                    (total_mg + self.epilog_threads - 1) // self.epilog_threads
                ):
                    elem = it * self.epilog_threads + epi_tid
                    if elem < total_mg:
                        g_local = elem % g_per_tile
                        m_local = elem // g_per_tile
                        m_global = n_idx * self.cta_n + m_local
                        g_global = bidx * g_per_tile + g_local
                        if m_global < rows:
                            mD1_out[m_global, g_global] = gate_tile[
                                g_local * 4 + 2, m_local
                            ].to(c_dtype)
                            mD1_out[m_global, num_groups + g_global] = gate_tile[
                                g_local * 4 + 3, m_local
                            ].to(c_dtype)
                if cutlass.const_expr(use_cluster_bcast):
                    v4_per_rank = d0_elems_per_rank // 4
                    for peer in cutlass.range_constexpr(1, self.split_k):
                        for it in cutlass.range_constexpr(
                            (v4_per_rank + self.epilog_threads - 1)
                            // self.epilog_threads
                        ):
                            vidx = it * self.epilog_threads + epi_tid
                            if vidx < v4_per_rank:
                                r_pair = vidx % (g_per_tile // 2)
                                mr = vidx // (g_per_tile // 2)
                                m_local = peer * rows_per_rank + mr
                                g0 = r_pair * 2
                                g1 = g0 + 1
                                _store_shared_remote_v4(
                                    gate_tile[g0 * 4 + 0, m_local],
                                    gate_tile[g0 * 4 + 1, m_local],
                                    gate_tile[g1 * 4 + 0, m_local],
                                    gate_tile[g1 * 4 + 1, m_local],
                                    mailbox.iterator + vidx * 4,
                                    bar_bcast,
                                    Int32(peer),
                                )
            if cutlass.const_expr(use_cluster_bcast):
                if split_rank != OWNER_RANK:
                    _mbarrier_wait_acquire_cluster(bar_bcast, Int32(0))
            warp_in_epi = epi_tid // 32
            lane = epi_tid % 32
            bsz_mask = bsz - cutlass.Int32(1)
            for g_pass in cutlass.range_constexpr(g_per_tile // 16):
                g_off = g_pass * 16
                vec_ch = (bidx * g_per_tile + g_off) * 16 + lane * 8
                g_local_lane = g_off + lane // 2
                b0_u4 = _ld_global_v4_u32(mBase_in.iterator + vec_ch)
                b1_u4 = _ld_global_v4_u32(mBase_in.iterator + hs + vec_ch)
                if cutlass.const_expr(use_cluster_bcast):
                    # Contiguous row slices per warp: keep x_prev in registers and
                    # software-pipeline 2 rows per iteration to hide L2 latency.
                    r_per_warp = (rows_per_rank + 3) // 4
                    mr_start = warp_in_epi * r_per_warp
                    mr_end = mr_start + r_per_warp
                    if mr_end > rows_per_rank:
                        mr_end = rows_per_rank
                    m_first = n_idx * self.cta_n + split_rank * rows_per_rank + mr_start
                    xp0 = cutlass.Int32(0)
                    xp1 = cutlass.Int32(0)
                    xp2 = cutlass.Int32(0)
                    xp3 = cutlass.Int32(0)
                    if (
                        mr_start < mr_end
                        and m_first < rows
                        and (m_first & bsz_mask) != 0
                    ):
                        xp_u4 = _ld_global_v4_u32(
                            mX.iterator + (m_first - 1) * hs + vec_ch
                        )
                        xp0, xp1, xp2, xp3 = (
                            Int32(xp_u4[0]),
                            Int32(xp_u4[1]),
                            Int32(xp_u4[2]),
                            Int32(xp_u4[3]),
                        )
                    mr = mr_start
                    while (
                        mr + 1 < mr_end
                        and n_idx * self.cta_n + split_rank * rows_per_rank + mr + 1
                        < rows
                    ):
                        m0 = n_idx * self.cta_n + split_rank * rows_per_rank + mr
                        m1 = m0 + 1
                        x_a = _ld_global_v4_u32(mX.iterator + m0 * hs + vec_ch)
                        x_b = _ld_global_v4_u32(mX.iterator + m1 * hs + vec_ch)
                        ml0 = split_rank * rows_per_rank + mr
                        ml1 = ml0 + 1
                        d00 = cutlass.Float32(0.0)
                        d01 = cutlass.Float32(0.0)
                        d10 = cutlass.Float32(0.0)
                        d11 = cutlass.Float32(0.0)
                        if split_rank == OWNER_RANK:
                            d00 = gate_tile[g_local_lane * 4 + 0, ml0]
                            d01 = gate_tile[g_local_lane * 4 + 1, ml0]
                            d10 = gate_tile[g_local_lane * 4 + 0, ml1]
                            d11 = gate_tile[g_local_lane * 4 + 1, ml1]
                        else:
                            bi0 = (mr * g_per_tile + g_local_lane) * 2
                            bi1 = ((mr + 1) * g_per_tile + g_local_lane) * 2
                            d00 = mailbox[bi0]
                            d01 = mailbox[bi0 + 1]
                            d10 = mailbox[bi1]
                            d11 = mailbox[bi1 + 1]
                        hp0 = (
                            cutlass.Int32(1)
                            if (m0 & bsz_mask) != 0
                            else cutlass.Int32(0)
                        )
                        hp1 = (
                            cutlass.Int32(1)
                            if (m1 & bsz_mask) != 0
                            else cutlass.Int32(0)
                        )
                        _conv_st_v4_bf16(
                            mOut.iterator + m0 * hs + vec_ch,
                            x_a,
                            (xp0, xp1, xp2, xp3),
                            b0_u4,
                            b1_u4,
                            d00,
                            d01,
                            hp0,
                        )
                        _conv_st_v4_bf16(
                            mOut.iterator + m1 * hs + vec_ch,
                            x_b,
                            (
                                Int32(x_a[0]),
                                Int32(x_a[1]),
                                Int32(x_a[2]),
                                Int32(x_a[3]),
                            ),
                            b0_u4,
                            b1_u4,
                            d10,
                            d11,
                            hp1,
                        )
                        xp0, xp1, xp2, xp3 = (
                            Int32(x_b[0]),
                            Int32(x_b[1]),
                            Int32(x_b[2]),
                            Int32(x_b[3]),
                        )
                        mr = mr + 2
                    while mr < mr_end:
                        m_local = split_rank * rows_per_rank + mr
                        m_global = n_idx * self.cta_n + m_local
                        if m_global < rows:
                            d0_0 = cutlass.Float32(0.0)
                            d0_1 = cutlass.Float32(0.0)
                            if split_rank == OWNER_RANK:
                                d0_0 = gate_tile[g_local_lane * 4 + 0, m_local]
                                d0_1 = gate_tile[g_local_lane * 4 + 1, m_local]
                            else:
                                base_idx = (mr * g_per_tile + g_local_lane) * 2
                                d0_0 = mailbox[base_idx]
                                d0_1 = mailbox[base_idx + 1]
                            has_prev = (
                                cutlass.Int32(1)
                                if (m_global & bsz_mask) != 0
                                else cutlass.Int32(0)
                            )
                            x0_u4 = _ld_global_v4_u32(
                                mX.iterator + m_global * hs + vec_ch
                            )
                            _conv_st_v4_bf16(
                                mOut.iterator + m_global * hs + vec_ch,
                                x0_u4,
                                (xp0, xp1, xp2, xp3),
                                b0_u4,
                                b1_u4,
                                d0_0,
                                d0_1,
                                has_prev,
                            )
                            xp0, xp1, xp2, xp3 = (
                                Int32(x0_u4[0]),
                                Int32(x0_u4[1]),
                                Int32(x0_u4[2]),
                                Int32(x0_u4[3]),
                            )
                        mr = mr + 1
                elif split_rank == OWNER_RANK:
                    for m_step in cutlass.range_constexpr(self.cta_n // 4):
                        m_local = m_step * 4 + warp_in_epi
                        m_global = n_idx * self.cta_n + m_local
                        if m_global < rows:
                            d0_0 = gate_tile[g_local_lane * 4 + 0, m_local]
                            d0_1 = gate_tile[g_local_lane * 4 + 1, m_local]
                            has_prev = (
                                cutlass.Int32(1)
                                if (m_global & bsz_mask) != 0
                                else cutlass.Int32(0)
                            )
                            _ld_conv_st_v4_bf16(
                                mX.iterator + m_global * hs + vec_ch,
                                mX.iterator + (m_global - has_prev) * hs + vec_ch,
                                mOut.iterator + m_global * hs + vec_ch,
                                b0_u4,
                                b1_u4,
                                d0_0,
                                d0_1,
                                has_prev,
                            )
        elif split_rank == OWNER_RANK:
            if cutlass.const_expr(self.has_bias):
                rAcc.store(rAcc.load() + rBiasAcc.load())

            if cutlass.const_expr(self.epilogue_mode == "silu"):
                scaled = rAcc.load() * self.epilogue_scale
                rAcc.store(scaled * _sigmoid_f32(scaled))

            if cutlass.const_expr(self.epilogue_mode == "gate"):
                group = self.epilogue_group
                rSig = cute_ext.allocate(
                    self.acc_dtype,
                    cute.AddressSpace.rmem,
                    rmem_layout,
                    alignment=32,
                )
                rSig.store(_sigmoid_f32(rAcc.load()))
                sGate_epi = cute.flat_divide(gate_tile, epi_tile)
                cute_ext.partition_and_copy(thr_t2r, rSig, sGate_epi[None, None, 0, 0])
                cute.arch.barrier(
                    barrier_id=_GATE_BARRIER_ID,
                    number_of_threads=self.epilog_threads,
                )

                rows = cute.size(mOut, mode=[0])
                hs = cute.size(mOut, mode=[1])
                j_per_tile = self.cta_m // group
                total_out = j_per_tile * self.cta_n
                for it in cutlass.range_constexpr(total_out // self.epilog_threads):
                    elem = it * self.epilog_threads + epi_tid
                    j_local = elem % j_per_tile
                    m_local = elem // j_per_tile
                    m_global = n_idx * self.cta_n + m_local
                    j_global = bidx * j_per_tile + j_local
                    if m_global < rows:
                        gated = cutlass.Float32(0.0)
                        for g in cutlass.range_constexpr(group):
                            sig = gate_tile[j_local * group + g, m_local]
                            xv = mX[m_global, g * hs + j_global].to(cutlass.Float32)
                            gated = gated + sig * xv
                        mOut[m_global, j_global] = (gated * self.epilogue_scale).to(
                            c_dtype
                        )
            else:
                rD.store(rAcc.load().to(c_dtype))
                # Preserve TMEM coordinates; the copy predicates output tails.
                cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])

        # The reduction mbarrier covers remote stores; no cluster barrier needed.


import torch as _torch

_SUPPORTED_TORCH_DTYPES = (_torch.bfloat16, _torch.float16)


@cute.experimental.jit
def _bmm_no_bias(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    stream: _cuda.CUstream,
):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        c,
        c,
        stream,
    )


@cute.experimental.jit
def _bmm_bias(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    bias: cute.Tensor,
    stream: _cuda.CUstream,
):
    c_swapped = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c_swapped,
        cute.make_tensor(bias.iterator, cute.select(bias.layout, mode=[1, 2, 0])),
        c_swapped,
        c_swapped,
        stream,
    )


@cute.experimental.jit
def _bmm_gate(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    x: cute.Tensor,
    out: cute.Tensor,
    stream: _cuda.CUstream,
):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        x,
        out,
        stream,
    )


def _from_dlpack_dynamic(tensor, leading_dim: int, assumed_align: int = 32):
    return from_dlpack(tensor, assumed_align=assumed_align).mark_layout_dynamic(
        leading_dim=leading_dim
    )


def _detect_leading_dim(tensor: _torch.Tensor) -> int:
    # Ignore synthetic batch stride, including 1x1.
    for dim, stride in enumerate(tensor.stride()[1:], start=1):
        if stride == 1:
            return dim
    raise ValueError("tensor has no stride-1 dimension")


def _make_layout_tensor(
    shape: tuple[int, ...], dtype: _torch.dtype, leading_dim: int
) -> _torch.Tensor:
    permutation = [dim for dim in range(len(shape)) if dim != leading_dim] + [
        leading_dim
    ]
    return _torch.empty(
        tuple(shape[dim] for dim in permutation), dtype=dtype, device="cuda"
    ).permute([permutation.index(dim) for dim in range(len(shape))])


def _make_compile_repr_tensors(
    dtype: _torch.dtype,
    has_bias: bool,
    a_leading: int,
    b_leading: int,
    c_leading: int,
    epilogue_mode: str = "none",
):
    m, n, k, batch = 64, 8, _CTA_K, 1
    tensors = tuple(
        _from_dlpack_dynamic(
            _make_layout_tensor(shape, dtype, leading_dim), leading_dim
        )
        for shape, leading_dim in zip(
            ((batch, n, k), (batch, k, m), (batch, n, m)),
            (a_leading, b_leading, c_leading),
            strict=True,
        )
    )
    if epilogue_mode == "gate":
        return (
            *tensors,
            _from_dlpack_dynamic(_torch.empty((n, m), dtype=dtype, device="cuda"), 1),
            _from_dlpack_dynamic(_torch.empty((n, m), dtype=dtype, device="cuda"), 1),
        )
    if not has_bias:
        return (*tensors, None)
    return (
        *tensors,
        _from_dlpack_dynamic(
            _torch.empty((n,), dtype=dtype, device="cuda").as_strided(
                size=(batch, n, m), stride=(0, 1, 0)
            ),
            1,
            2,
        ),
    )


def _to_cute_swap(a, b, out, bias):
    a_swap = b.unsqueeze(0).transpose(-2, -1)
    b_swap = a.unsqueeze(0).transpose(-2, -1)
    c_swap = out.unsqueeze(0).transpose(-2, -1)
    leading_dims = tuple(
        _detect_leading_dim(tensor) for tensor in (a_swap, b_swap, c_swap)
    )
    cute_tensors = tuple(
        _from_dlpack_dynamic(tensor, leading_dim)
        for tensor, leading_dim in zip(
            (a_swap, b_swap, c_swap), leading_dims, strict=True
        )
    )
    if bias is None:
        return (*cute_tensors, None, leading_dims)
    return (
        *cute_tensors,
        _from_dlpack_dynamic(
            bias.as_strided(
                size=(1, c_swap.shape[1], c_swap.shape[2]), stride=(0, 1, 0)
            ),
            1,
            2,
        ),
        leading_dims,
    )


# Tactic hashes all compile-time tile, split, and stage fields.
_SPLITK_COMPILE_CACHE: dict = {}


def _get_compiled_splitk_kernel(
    dtype,
    tactic: SplitKTactic,
    use_pdl: bool,
    has_bias: bool,
    leading_dims: tuple[int, int, int],
    epilogue_mode: str = "none",
    epilogue_scale: float = 1.0,
    epilogue_group: int = 1,
):
    key = (
        dtype,
        tactic,
        use_pdl,
        has_bias,
        epilogue_mode,
        epilogue_scale,
        epilogue_group,
        *leading_dims,
    )
    cached = _SPLITK_COMPILE_CACHE.get(key)
    if cached is not None:
        return cached

    if dtype not in _SUPPORTED_TORCH_DTYPES:
        raise ValueError(
            f"split-K dense GEMM supports {_SUPPORTED_TORCH_DTYPES}; got {dtype}"
        )

    kernel = SplitKDenseGemmKernel(
        tactic=tactic,
        use_pdl=use_pdl,
        has_bias=has_bias,
        epilogue_mode=epilogue_mode,
        epilogue_scale=epilogue_scale,
        epilogue_group=epilogue_group,
    )
    compile_tensors = _make_compile_repr_tensors(
        dtype, has_bias, *leading_dims, epilogue_mode=epilogue_mode
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream().cuda_stream)
    if epilogue_mode == "gate":
        compiled = cute_ext.compile(_bmm_gate, kernel, *compile_tensors, stream)
    elif has_bias:
        compiled = cute_ext.compile(_bmm_bias, kernel, *compile_tensors, stream)
    else:
        compiled = cute_ext.compile(_bmm_no_bias, kernel, *compile_tensors[:3], stream)
    _SPLITK_COMPILE_CACHE[key] = compiled
    return compiled


def _validate_runtime_tensors(a, b, bias, out) -> tuple[int, int, int]:
    tensors = (a, b, out) + ((bias,) if bias is not None else ())
    if any(not isinstance(tensor, _torch.Tensor) for tensor in tensors):
        raise ValueError("a, b, out, and bias must be torch tensors")
    if a.ndim != 2 or b.ndim != 2 or out.ndim != 2:
        raise ValueError("split-K dense GEMM accepts only 2D tensors")
    if a.device.type != "cuda" or any(tensor.device != a.device for tensor in tensors):
        raise ValueError("all tensors must be on the same CUDA device")
    if a.dtype not in _SUPPORTED_TORCH_DTYPES or any(
        tensor.dtype != a.dtype for tensor in tensors
    ):
        raise ValueError("a, b, out, and bias must share BF16 or FP16 dtype")

    def _is_dense_2d(tensor: _torch.Tensor) -> bool:
        rows, cols = tensor.shape
        return (tensor.stride(1) == 1 and tensor.stride(0) >= cols) or (
            tensor.stride(0) == 1 and tensor.stride(1) >= rows
        )

    if any(not _is_dense_2d(tensor) for tensor in (a, b, out)):
        raise ValueError(
            "a, b, and out must be row-major or column-major matrices "
            "(padded leading strides allowed)"
        )
    if any(tensor.data_ptr() % 32 for tensor in (a, b, out)):
        raise ValueError("a, b, and out must be 32-byte aligned")

    m, k = a.shape
    if b.shape[0] != k:
        raise ValueError(
            f"incompatible shapes: a is {tuple(a.shape)}, b is {tuple(b.shape)}"
        )
    n = b.shape[1]
    if out.shape != (m, n):
        raise ValueError(f"out must have shape {(m, n)}, got {tuple(out.shape)}")
    if bias is not None and (
        bias.ndim != 1 or bias.shape[0] != n or not bias.is_contiguous()
    ):
        raise ValueError(
            f"bias must be contiguous with shape {(n,)}, "
            f"got shape {tuple(bias.shape)} and stride {bias.stride()}"
        )

    return m, n, k


def run_splitk_dense(
    a,
    b,
    bias,
    out,
    pdl: bool,
    tactic: SplitKTactic,
):
    """Run ``A[M,K] @ B[K,N]`` with the ``mm_bf16`` layouts."""
    validate_tactic(tactic, *_validate_runtime_tensors(a, b, bias, out))
    has_bias = bias is not None
    cute_tensors = _to_cute_swap(a, b, out, bias)
    compiled = _get_compiled_splitk_kernel(
        dtype=a.dtype,
        tactic=tactic,
        use_pdl=pdl,
        has_bias=has_bias,
        leading_dims=cute_tensors[4],
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
    if has_bias:
        compiled(*cute_tensors[:4], stream)
    else:
        compiled(*cute_tensors[:3], stream)
    return out


def run_splitk_dense_silu(
    a,
    b,
    out,
    pdl: bool,
    tactic: SplitKTactic,
    scale: float,
    *,
    max_m: int = _MAX_M,
):
    """Run ``bf16(silu(scale * (A[M,K] @ B[K,N])))``."""
    validate_tactic(tactic, *_validate_runtime_tensors(a, b, None, out), max_m=max_m)
    cute_tensors = _to_cute_swap(a, b, out, None)
    compiled = _get_compiled_splitk_kernel(
        dtype=a.dtype,
        tactic=tactic,
        use_pdl=pdl,
        has_bias=False,
        leading_dims=cute_tensors[4],
        epilogue_mode="silu",
        epilogue_scale=scale,
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
    compiled(*cute_tensors[:3], stream)
    return out


def run_splitk_dense_gate(
    a,
    b,
    x,
    out,
    pdl: bool,
    tactic: SplitKTactic,
    scale: float,
    group: int,
):
    """Fused ``logits = A @ B`` (B pre-permuted so ``n = j*group + g``) with
    ``out[m, j] = bf16(scale * sum_g sigmoid(logits[m, j*group+g]) *
    fp32(x[m, g*hs+j]))``; the logits matrix is never materialized and ``x``
    doubles as its shape anchor."""
    m, n, k = _validate_runtime_tensors(a, b, None, x)
    validate_tactic(tactic, m, n, k)
    if n % group:
        raise ValueError(f"N={n} must be divisible by group={group}")
    if n % tactic.mma_m:
        raise ValueError(
            f"gate epilogue requires N={n} divisible by mma_m={tactic.mma_m}"
        )
    hs = n // group
    if (
        out.ndim != 2
        or out.shape != (m, hs)
        or out.dtype != a.dtype
        or out.device != a.device
        or out.stride(1) != 1
        or out.stride(0) < hs
        or out.data_ptr() % 32
        or x.stride(1) != 1
    ):
        raise ValueError(
            f"gate out must be a 32-byte-aligned row-major {(m, hs)} tensor "
            f"matching a, and x must be row-major"
        )
    cute_tensors = _to_cute_swap(a, b, x, None)
    compiled = _get_compiled_splitk_kernel(
        dtype=a.dtype,
        tactic=tactic,
        use_pdl=pdl,
        has_bias=False,
        leading_dims=cute_tensors[4],
        epilogue_mode="gate",
        epilogue_scale=scale,
        epilogue_group=group,
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
    compiled(
        *cute_tensors[:3],
        _from_dlpack_dynamic(x, 1),
        _from_dlpack_dynamic(out, 1),
        stream,
    )
    return out


@cute.experimental.jit
def _bmm_dflash_conv_prepare(
    kernel: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    d1: cute.Tensor,
    x_raw: cute.Tensor,
    out: cute.Tensor,
    base: cute.Tensor,
    stream: _cuda.CUstream,
):
    kernel(a, b, c, d1, x_raw, out, stream, base)


_DFLASH_CONV_MAX_M = 64
# One-wave split-K tactics on SM103 (GB300/B300); M>64 falls back to cuBLAS.
_DFLASH_CONV_TACTICS = (
    (8, SplitKTactic(mma_m=64, mma_n=8, split_k=4, ab_stages=8)),
    (16, SplitKTactic(mma_m=64, mma_n=16, split_k=4, ab_stages=8)),
    (32, SplitKTactic(mma_m=64, mma_n=32, split_k=4, ab_stages=8)),
    (64, SplitKTactic(mma_m=64, mma_n=32, split_k=2, ab_stages=8)),
)


def _select_dflash_conv_tactic(m: int) -> SplitKTactic:
    for max_m, tactic in _DFLASH_CONV_TACTICS:
        if m <= max_m:
            return tactic
    return _DFLASH_CONV_TACTICS[-1][1]


def dflash_conv_prepare_applies(
    hidden_states: _torch.Tensor,
    weight: _torch.Tensor,
    base: _torch.Tensor,
    *,
    block_size: int,
    taps: int,
    num_groups: int,
) -> bool:
    """Whether the SM100 cluster split-K fused input-conv prepare kernel applies."""
    if (
        taps != 2
        or block_size <= 0
        or (block_size & (block_size - 1)) != 0
        or hidden_states.ndim != 2
        or not hidden_states.is_cuda
        or hidden_states.dtype != _torch.bfloat16
        or weight.dtype != _torch.bfloat16
        or base.dtype != _torch.bfloat16
        or not hidden_states.is_contiguous()
        or not base.is_contiguous()
    ):
        return False
    m, h = hidden_states.shape
    if not (0 < m <= _DFLASH_CONV_MAX_M):
        return False
    tactic = _select_dflash_conv_tactic(m)
    return (
        h > 0
        and h == 16 * num_groups
        and h % (_CTA_K * tactic.split_k) == 0
        and num_groups % 16 == 0
        and (4 * num_groups) % tactic.mma_m == 0
        and weight.shape == (4 * num_groups, h)
        and base.shape == (2, h)
        and hidden_states.data_ptr() % 32 == 0
        and base.data_ptr() % 32 == 0
    )


def run_dflash_conv_prepare(
    w_reordered: _torch.Tensor,
    x: _torch.Tensor,
    base: _torch.Tensor,
    *,
    block_size: int,
    num_groups: int,
    tactic: SplitKTactic | None = None,
    pdl: bool = False,
) -> tuple[_torch.Tensor, _torch.Tensor]:
    """Fused DFlash2 ``kernel_projection`` + side-0 2-tap grouped conv on SM100/SM103.

    ``w_reordered`` must have shape ``[4 * num_groups, hidden_size]`` ordered
    ``[group, side, tap, hidden_size]``. Returns ``(conv_hidden, d1)`` where
    ``d1`` is contiguous ``[M, 2, num_groups]`` BF16; side-0 coefficients are
    never materialized in global memory.
    """
    if (
        x.ndim != 2
        or w_reordered.ndim != 2
        or base.ndim != 2
        or not x.is_cuda
        or not w_reordered.is_cuda
        or not base.is_cuda
        or x.device != w_reordered.device
        or x.device != base.device
        or x.dtype != _torch.bfloat16
        or w_reordered.dtype != _torch.bfloat16
        or base.dtype != _torch.bfloat16
        or not x.is_contiguous()
        or not w_reordered.is_contiguous()
        or not base.is_contiguous()
    ):
        raise ValueError(
            "run_dflash_conv_prepare requires contiguous same-device CUDA BF16 2D tensors"
        )
    m, h = x.shape
    n = w_reordered.shape[0]
    if (
        block_size <= 0
        or (block_size & (block_size - 1)) != 0
        or num_groups <= 0
        or num_groups % 16 != 0
        or h != 16 * num_groups
        or w_reordered.shape != (4 * num_groups, h)
        or base.shape != (2, h)
        or x.data_ptr() % 32 != 0
        or w_reordered.data_ptr() % 32 != 0
        or base.data_ptr() % 32 != 0
    ):
        raise ValueError(
            f"Invalid dflash_conv_prepare shapes/alignment: x={tuple(x.shape)}, "
            f"w={tuple(w_reordered.shape)}, base={tuple(base.shape)}, "
            f"block_size={block_size}, num_groups={num_groups}"
        )
    if tactic is None:
        tactic = _select_dflash_conv_tactic(m)
    validate_tactic(tactic, m, n, h, max_m=_DFLASH_CONV_MAX_M)
    if n % tactic.mma_m:
        raise ValueError(
            f"dflash_conv_prepare epilogue requires N={n} divisible by "
            f"mma_m={tactic.mma_m}"
        )
    out = _torch.empty_like(x)
    d1 = _torch.empty((m, 2 * num_groups), dtype=x.dtype, device=x.device)

    def _wrap3(t, ld):
        # DLPack rejects tensors that require grad (e.g. nn.Parameter slices).
        return _from_dlpack_dynamic(
            t.detach().unsqueeze(-1), leading_dim=ld, assumed_align=32
        )

    def _wrap2(t, ld):
        return _from_dlpack_dynamic(t.detach(), leading_dim=ld, assumed_align=32)

    dk = ("dflash_c_dummy", x.device, x.dtype, m, n)
    c_dummy = _SPLITK_COMPILE_CACHE.get(dk)
    if c_dummy is None:
        c_dummy = _torch.empty((m, n), dtype=x.dtype, device=x.device).T
        _SPLITK_COMPILE_CACHE[dk] = c_dummy

    key = ("dflash_conv_prepare", x.dtype, tactic, pdl, block_size, h, n)
    compiled = _SPLITK_COMPILE_CACHE.get(key)
    stream = _cuda.CUstream(_torch.cuda.current_stream(x.device).cuda_stream)
    if compiled is None:
        kernel = SplitKDenseGemmKernel(
            tactic=tactic,
            use_pdl=pdl,
            has_bias=False,
            epilogue_mode="dflash_conv_prepare",
            epilogue_scale=1.0,
            epilogue_group=block_size,
        )
        compiled = cute_ext.compile(
            _bmm_dflash_conv_prepare,
            kernel,
            _wrap3(w_reordered, 1),
            _wrap3(x, 1),
            _wrap3(c_dummy, 0),
            _wrap2(d1, 1),
            _wrap2(x, 1),
            _wrap2(out, 1),
            _wrap2(base, 1),
            stream,
        )
        _SPLITK_COMPILE_CACHE[key] = compiled
    compiled(
        _wrap3(w_reordered, 1),
        _wrap3(x, 1),
        _wrap3(c_dummy, 0),
        _wrap2(d1, 1),
        _wrap2(x, 1),
        _wrap2(out, 1),
        _wrap2(base, 1),
        stream,
    )
    return out, d1.view(m, 2, num_groups)
