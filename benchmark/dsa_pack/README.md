# DSA attention experiments

The optional decode path writes rank-local KV slots and per-row lengths
during multicast top-k merge. Set `SGLANG_ENABLE_DSA_DCP_LOCAL_MERGE=1`
on all ranks to opt in. The default remains off. This experiment applies
to SM107, DCP8, top-k 2048, 64-token physical pages and up to 512 rows
within the allocated merge buffer. The existing fused indexer takes
precedence. Other shapes retain the existing localization path.

The independent single-GPU benchmark compares the stock V32 token pack
with two implementations on synthetic inputs. The shared-memory variant
coalesces the output stores. The direct table keeps one byte of query
tags per bucket and reconstructs the slot in stock scan order. It requires
the entire gathered KV extent to fit in 16,384 slots. A short query alone
does not establish that bound. Neither pack variant changes the server.

From this directory, run the host checks with Python and a C++20 compiler.

```bash
python3 -B -m unittest discover -p '*_test.py'
d=$(mktemp -d)
c++ -O2 -std=c++17 direct16_check.cpp -o "$d/check" && "$d/check"
c++ -O2 -std=c++20 -pthread direct16_group.cpp -o "$d/group" && "$d/group"
```

For the single-GPU check, install SGLang from this checkout with CUDA
and FlashMLA native head support. Run `python3 mlapack.py`. Each shape
must preserve packed queries, slot order, lengths and attention outputs
through CUDA graph replay before timing. JSON lines report separate
microsecond samples for packing and for attention including packing.
These times overlap and cannot be added.

For distributed correctness, run the existing multi-GPU entry point
`python3 test/registered/kernels/ops/attention/test_dsa_dcp_topk_merge.py`
from the repository root on a multicast-capable system. It compares
both output formats, including fallback decisions and graph replay.
Serving quality and throughput require independent evaluation.
