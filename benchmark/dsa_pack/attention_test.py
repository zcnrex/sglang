"""Check the production DCP dispatch on CPU without importing CUDA libraries."""

import ast
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

SRT = Path(__file__).resolve().parents[2] / "python/sglang/srt"
ENVS = runpy.run_path(str(SRT / "environ.py"))["envs"]


def route(
    *,
    enabled=True,
    world=8,
    sm=(10, 7),
    mega=False,
    topk=2048,
    page_size=64,
    rows=512,
    capacity=512,
    contiguous=True,
    multicast=True,
    fused=False,
):
    # Keep the real constructor, capacity check, dispatch and merge wrapper.
    # Replace device allocations, collective setup and kernel calls only.
    path = SRT / "layers/attention/dsa/dsa_dcp_sharded.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if getattr(node, "name", None) in {"DcpTopKMerge", "dcp_local_topk"}
        or getattr(node, "module", None) == "__future__"
    ]
    torch = MagicMock()
    torch.empty.side_effect = lambda shape, **kw: SimpleNamespace(shape=shape)
    merge_kernel = MagicMock()
    ns = dict(
        torch=torch,
        envs=ENVS,
        get_parallel=lambda: SimpleNamespace(attn_dcp_size=world),
        current_arch=lambda: SimpleNamespace(is_sm=lambda *cc: cc == sm),
        megakernel_enabled=lambda: mega,
        dcp_topk_merge=merge_kernel,
        _local_candidates=MagicMock(),
        _FUSED_TOPK=MagicMock(return_value="fused") if fused else None,
        dcp_global_topk=MagicMock(),
        dcp_localize_compact=lambda slots, lengths: ("standard", lengths),
    )
    exec(compile(tree, str(path), "exec"), ns)
    group = SimpleNamespace(world_size=world, device="cuda", rank_in_group=0)
    handle = SimpleNamespace(multicast_ptr=1, buffer_ptrs=[])
    with ENVS.SGLANG_ENABLE_DSA_DCP_LOCAL_MERGE.override(enabled):
        merge = ns["DcpTopKMerge"](group, capacity, topk, None, handle, 384)
    ns["_TOPK_MERGE"] = merge if multicast else None
    lengths = SimpleNamespace(
        shape=(rows,), ndim=1, dtype=torch.int32, is_contiguous=lambda: contiguous
    )
    result = ns["dcp_local_topk"](
        MagicMock(), lengths, MagicMock(), None, topk, page_size, None, lengths
    )
    if merge_kernel.called:
        kwargs = merge_kernel.call_args.kwargs
        if kwargs["out_len"] is lengths and kwargs["out_slots"] is result:
            return "local"
        raise AssertionError("the merge must write the exact buffers read by attention")
    return result


class AttentionDispatch(unittest.TestCase):
    def test_opt_in(self):
        self.assertIs(ENVS.SGLANG_ENABLE_DSA_DCP_LOCAL_MERGE.default, False)

    def test_verify_buckets(self):
        for batch in (1, 8, 16, 32, 64):
            self.assertEqual(route(rows=batch * 8), "local")

    def test_existing_routes(self):
        self.assertEqual(route(fused=True), "fused")
        for kwargs in (
            dict(enabled=False),
            dict(sm=(10, 0)),
            dict(mega=True),
            dict(world=4),
            dict(world=16),
            dict(rows=0),
            dict(rows=513, capacity=1024),
            dict(capacity=511),
            dict(page_size=128),
            dict(topk=1024),
            dict(contiguous=False),
            dict(multicast=False),
        ):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(route(**kwargs), "standard")


class AttentionEpilogue(unittest.TestCase):
    """Run both production epilogues with a serial substitute for the CTA scan."""

    def test_local_slots(self):
        import shutil
        import subprocess
        import tempfile

        compiler = shutil.which("c++")
        if not compiler:
            self.skipTest("a C++17 compiler is required for the host epilogue check")
        path = SRT.parent / "kernels/jit/csrc/dsa/dcp_topk_merge.cuh"
        source = path.read_text()

        def fragment(start, end):
            begin = source.index(start)
            return source[begin : source.index(end, begin)]

        # Use the production selection, compaction, output strides and stores.
        # The first pass records thread counts. The second pass uses the same
        # offsets and total a block-wide exclusive scan would return.
        program = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <random>
#define SGL_DEVICE
constexpr int kNumRanks = 8, kThreads = 256, kTopK = 2048, kPerThread = 8;
struct { int x; } threadIdx;
struct Params { int dcp_rank; int* out_slots; int* out_len; };
struct Smem { int prefix[kThreads + 1] = {}; };
template<int warps>
int block_exclusive_sum(int mine, int& total, Smem& s) {
  static_assert(warps == 8);
  int tid = threadIdx.x;
  s.prefix[tid + 1] = s.prefix[tid] + mine;
  total = s.prefix[kThreads];
  return s.prefix[tid];
}
"""
        program += fragment("template <int kWidth, int kThreads", "// The rem-th")
        program += fragment(
            "template <int kN>\nSGL_DEVICE void select_at_least",
            "SGL_DEVICE uint64_t low_mask",
        )
        program += r"""
template<bool kLocal>
void run(Params p, const int* slots, const uint64_t* keys, uint64_t t) {
  constexpr int row = 1;
  Smem s;
  for (int pass = 0; pass < 2; ++pass) {
    std::fill_n(p.out_slots + kTopK, kTopK, -999);
    for (int tid = 0; tid < kThreads; ++tid) {
      threadIdx.x = tid;
      int slot[kPerThread];
      uint64_t own[kPerThread];
      bool sel[kPerThread];
      for (int i = 0; i < kPerThread; ++i) {
        slot[i] = slots[tid + i * kThreads];
        own[i] = keys[tid + i * kThreads];
      }
"""
        program += fragment("int32_t* const out = p.out_slots", "__syncthreads();")
        program += r"""
    }
  }
}
int main() {
  std::mt19937 rng(107);
  int slots[kTopK], wide[2 * kTopK] = {}, local[2 * kTopK] = {};
  uint64_t keys[kTopK];
  for (int rank = 0; rank < 8; ++rank) {
    for (int trial = 0; trial < 256; ++trial) {
      uint64_t t = trial == 0 ? 0 : 1;
      for (int i = 0; i < kTopK; ++i) {
        slots[i] = trial < 2 ? 8 * i + rank : int(rng() % 1000000) - 128;
        keys[i] = trial < 2 ? 1 : rng() % 3;
      }
      int lengths[] = {-1, -1};
      run<false>({rank, wide, nullptr}, slots, keys, t);
      run<true>({rank, local, lengths}, slots, keys, t);
      int n = 0;
      for (int j = kTopK; j < 2 * kTopK; ++j) {
        int x = wide[j];
        assert(x != -999);
        if (x >= 0 && x % 8 == rank) assert(local[kTopK + n++] == x / 8);
      }
      assert(lengths[0] == -1 && lengths[1] == n);
      if (trial < 2) assert(n == trial * kTopK);
      while (n < kTopK) assert(local[kTopK + n++] == -1);
    }
  }
}
"""
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "epilogue"
            subprocess.run(
                [compiler, "-std=c++17", "-x", "c++", "-", "-o", str(binary)],
                input=program,
                text=True,
                check=True,
            )
            subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    unittest.main()
