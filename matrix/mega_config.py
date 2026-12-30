"""Lower candidate TMEM prefetch schedules into a private JIT include tree."""

import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np
from mega_layout import layout
from mega_routes import combine, route_dispatch

from schedule import list_schedule, transformer

HEADER = Path("deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh")
DIGEST = "46a5f565196ed96016c970e3229b9dc7ada512606b8186142d6a463109e9935c"


def shape(source):
    text = source.with_suffix(".cu").read_text()
    args = text.split("sm100_fp8_fp4_mega_moe_impl<")[1].split(">)")[0].split(",")
    if [int(args[i]) for i in (1, 2, 3, 4, 5, 7, 8, 18, 19, 20, 22)] != [
        7168,
        3072,
        144,
        0,
        8,
        128,
        128,
        128,
        128,
        256,
        4,
    ] or args[13].strip() != "MmaKind::MXFP8FP4":
        raise ValueError("Expected the EP4 FP8 x FP4 specialization")
    return tuple(int(args[i]) for i in (6, 9, 10, 16))


def pipeline(blocks, ahead, model):
    # Nodes are TMEM load, wait, consume. A second buffer lets the next
    # load issue between the current wait and the current computation.
    graph = np.zeros((3 * blocks, 3 * blocks), dtype=int)
    for i in range(0, len(graph), 3):
        graph[i, i + 1] = 4
        graph[i + 1, i + 2] = 1
        if i:
            graph[i - 2, i] = 1
            graph[i - 1, i + 1] = 1
            if not ahead:
                graph[i - 1, i] = 1
        if i >= 6:
            graph[i - 4, i] = 1
    # With two buffers the next load competes with the current compute.
    # Decode the actual order and reject unsupported template schedules.
    ids = list(range(len(graph)))
    if ahead:
        for i in range(3, len(graph), 3):
            ids[i - 1], ids[i] = ids[i], ids[i - 1]
    order = (transformer if model else list_schedule)(graph)
    seq = [i for _, i in order]
    if seq != ids:
        raise ValueError("Cannot lower prefetch schedule")
    return int(blocks > 1 and seq[2] == 3)


def before_compile(header, model, activation=False, reverse=True):
    from plan_mega import order

    # Each operand and its scales occupy disjoint stage arrays. Both
    # transfers have to issue before the common arrival below.
    if activation:
        start = header.index(
            "if (is_split_k) {",
            header.index("L2KBlockDependency l2_k_block_dependency"),
        )
        scale = header.index("tma::copy<SF_BLOCK_M, 1, 0", start)
    else:
        start = header.index(
            "if constexpr (kPackedFP4Weights) {\n                            tma::copy_nd<BLOCK_K,"
        )
        scale = header.index("tma::copy<BLOCK_N, 1, 0", start)
    end = header.index("if (is_leader_cta)", scale)
    parts = (header[start:scale], header[scale:end])
    if any("full_barriers[stage_idx]" not in x for x in parts):
        raise ValueError("Missing stage barrier")
    sequence = order("tma", model, True, reverse)
    return header[:start] + "".join(parts[i] for i in sequence) + header[end:]


def transform(header, dims, config, model):
    m, l1, l2, stages = dims
    if sha256(header.encode()).hexdigest() != DIGEST:
        raise ValueError("Unrecognized MegaMoE header")
    header = route_dispatch(header, config)
    header = combine(header, config)
    if "g" in config:
        for name in ("acts", "acts_sf", "weights", "weights_sf"):
            key = f"task_info.block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_{name} :"
            start = header.index(key)
            end = header.index(";", start)
            header = header[:start] + f"&tensor_map_l2_{name}" + header[end:]
        header = header.replace(
            "else if (task_info.block_phase == sched::BlockPhase::SharedLinear2)",
            "else if (kHasShared and task_info.block_phase == sched::BlockPhase::SharedLinear2)",
        )
    if "h" in config:
        # The EP4 specialization has no shared experts. Keep routed
        # descriptors and remove the unused shared descriptor prefetch.
        header = header.replace(
            "task_info.is_shared()", "(kHasShared and task_info.is_shared())"
        )
        header = header.replace(
            "cute::prefetch_tma_descriptor(&tensor_map_shared_",
            "if constexpr (kHasShared) cute::prefetch_tma_descriptor(&tensor_map_shared_",
        )
    if "u" in config:
        header = header.replace(
            "#pragma unroll 2\n                for (uint32_t k_block_idx",
            "#pragma unroll 4\n                for (uint32_t k_block_idx",
        )
    if "v" in config:
        index = header.index(
            "for (uint32_t k_block_idx",
            header.index("L2KBlockDependency l2_k_block_dependency"),
        )
        header = header[:index] + "#pragma unroll 2\n            " + header[index:]
    if "t" in config or "e" in config:
        hint = "EVICT_LAST" if "t" in config else "EVICT_FIRST"
        header = header.replace(
            "tma::copy<SF_BLOCK_M, 1, 0>(",
            f"tma::copy<SF_BLOCK_M, 1, 0, uint32_t, false, static_cast<uint64_t>(cute::TMA::CacheHintSm100::{hint})>(",
        )
    if "z" in config:
        key = "tma::copy<BLOCK_N, 1, 0>("
        header = header.replace(
            key,
            "tma::copy<BLOCK_N, 1, 0, uint32_t, false, static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_FIRST)>(",
        )
    if "q" in config:
        index = header.index(
            "for (uint32_t k_block_idx",
            header.index("const uint32_t half_n_idx = n_idx"),
        )
        header = header[:index] + "#pragma unroll 2\n            " + header[index:]
    if "f" in config or "l" in config:
        hint = "EVICT_FIRST" if "f" in config else "EVICT_LAST"
        key = "kSwizzleK64Mode, cutlass::float_e2m1_t, 4"
        header = header.replace(
            key + ">(",
            key + f", static_cast<uint64_t>(cute::TMA::CacheHintSm100::{hint})>(",
        )
    if "a" in config:
        header = header.replace(
            "kActsCacheHint = static_cast<uint64_t>(BLOCK_M <= 128 ?",
            "kActsCacheHint = static_cast<uint64_t>(BLOCK_M > 128 ?",
        )
    if "r" in config or "b" in config:
        dispatch, epi = (80, 192) if "r" in config else (112, 176)
        header = header.replace(
            "kUseSimtPull) ? 48 : 96;", f"kUseSimtPull) ? 48 : {dispatch};"
        ).replace("kUseSimtPull ? 184 : 208", f"kUseSimtPull ? {epi} : 208")
    if "x" in config:
        header = layout(header, m, l2, model)
    if "p" in config:
        ahead = int(m != 240)
        issued = [pipeline(m // (2 * s), ahead, model) for s in (l1, l2)]
        header = header.replace(
            "kNumEpiPrefetchStages = BLOCK_M == 240 ? 1 : 0;",
            f"kNumEpiPrefetchStages = {max(issued)};",
        )
    if "s" in config:
        # Keep the mangled function name and the original dynamic SMEM
        # allocation. Only shrink the ring, including its barrier arrays.
        header = header.replace(
            "uint32_t kNumStages,", "uint32_t kOriginalStages,"
        ).replace(
            "const uint8_t* sm_locality_domains) {",
            "const uint8_t* sm_locality_domains) {\n    constexpr uint32_t kNumStages = kOriginalStages - 1;",
        )
    return header


def build(source, include, folder, config, schedule=None):
    dims = shape(source)
    original = (include / HEADER).read_text()
    header = transform(original, dims, config, True)
    if header != transform(original, dims, config, False) or header == original:
        raise ValueError("Invalid template transformation")
    if schedule is not None:
        header = before_compile(header, schedule, "d" in config, "o" not in config)
    dest = folder / HEADER
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(header)
    out = folder / "kernel.cubin"
    subprocess.run(
        [
            "nvcc",
            str(source.with_suffix(".cu")),
            "--cubin",
            "-o",
            str(out),
            "-arch=sm_107a",
            "-O3",
            "-Xcompiler=-O3",
            "-Xptxas=--register-usage-level=10",
            "-std=c++20",
            "-Xcompiler=-fPIC",
            "-Xcompiler=-fconcepts",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--diag-suppress=39,161,174,177,186,940",
            "-Xcompiler=-Wno-deprecated-declarations,-Wno-abi",
            "-I",
            str(folder),
            "-I",
            str(include),
        ],
        check=True,
    )
    return out
