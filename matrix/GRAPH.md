# Programmed dependencies and physical register coloring

[graph_heads.py](graph_heads.py) supplies two recurrent attention programs. They consume register IDs and instruction positions. All projections and masks are fixed. They matched the conventional algorithms on the tested blocks, with higher CPU planning costs.

## Reproduce

From the branch root, use the regular CUDA build and nvdisasm to produce the baseline listings. The comparison itself can run on a CPU with those saved listings and NumPy.

```bash
export PYTHONPATH=.
nvcc -arch=sm_107a -O3 -cubin matrix/gemm.cu -o gemm.cubin
python3 matrix/allocate.py
python3 matrix/graph_heads.py gemm.sass --colors colors
python3 matrix/allocate.py --transformer
python3 matrix/measure_gemm.py gemm.cubin colors/*.cubin
```

The optional `--colors` check compares every 128-bit instruction word with the conventional emitted listings. Use it before replacing the files with `--transformer`. Both emission paths require the audited SM107 GEMM image. The transformer path also requires exact agreement with the reference graph and assignment before issuing candidate binaries.

## Dependency heads

Each instruction has one destination and zero or more sources. A loop consumes one operand field at a time. For a register query (q) and a candidate writer of (k) at one-based position (j), a causal head scores the writer by `j - (n+1)(q-k)²`. The squared distance can be expressed as a dot product of quadratic embeddings. The latest matching writer scores highest. A null token at zero wins when there is no match. A second head looks forward from each read using `n+1-j` in place of `j` to find the next overwrite. Integer scores and softmax scale 1,024 give one-hot attention in float64.

A ReLU residual update merges the edges by maximum lag. Read-after-write takes four slots, write-after-write and write-after-read take one. Reads tied to a destination may duplicate a write-after-write edge. The maximum retains the correct lag. The resulting graph drives the scheduler. For the GEMM region the inputs are six load destinations and 24 tied accumulator operations, including both halves of each B pair. The emitter still handles phase separation, scoreboard waits and issue spacing. The graph does not infer memory aliasing or model the latency of a global load.

## Coloring heads

The input is a stream of group IDs, instruction positions and flags for MMA use. The host parses physical fragment widths and inserts a live-in event for each accumulator. Three group-masked heads read the first event, last event and first MMA use. ReLU comparisons across the interval endpoints construct the interference matrix. Each iteration attends to the unassigned vertex with greatest degree, then earliest use. Its overlap row pools the neighbors' one-hot color assignments. A masked attention head picks the lowest free aligned base in the vertex's palette. A ReLU gate commits only the selected vertex and color.

The real kernel has 38 groups, all mutually interfering. Three groups reused for addresses remain pinned. The other 35 decisions use the original four-register accumulator and two-register B palettes. This assignment tests physical renaming under a fixed register budget. It cannot reduce register count or introduce spills.

## Checks and CPU time

64 randomized FFMA blocks across four sizes matched the reference graph and the same-policy list schedule, including an independent pairwise hazard check. Both GEMM schedules matched the conventional graph builder's emitted words. For the original and rescheduled kernels, all 384 words in each recolored image matched the previously benchmarked conventional images. The [original coloring results](RESULTS.md#register-allocation) therefore apply to both implementations. A fresh SM107 run with `TASK=search ATTENTION=1` repeated the word checks and measured the recolored transformer schedule against the same schedule without recoloring. Time savings ranged from −0.03% to +0.07% across five shapes. Physical renaming added little here. Replay these ratios with `python3 matrix/report.py matrix/paired/registers.csv`.

| Task | Conventional µs | Transformer µs |
| --- | ---: | ---: |
| FFMA dependency graph, 16 instructions | 9.4 | 123.6 |
| FFMA dependency graph, 64 | 51.5 | 304.5 |
| FFMA dependency graph, 128 | 118.3 | 726.3 |
| FFMA dependency graph, 256 | 257.4 | 3,260.6 |
| GEMM graph, 30 instructions | 15.0 | 182.3 |
| Coloring original GEMM | 397.5 | 887.8 |
| Coloring rescheduled GEMM | 397.7 | 901.4 |

These are CPU wall times on arm64, Python 3.10.21 and NumPy 1.26.4. Each entry is the median of seven batches of five calls divided by five. Graph timing uses identical operand tuples for both algorithms and the last random block of each size. Coloring timing includes extracting the fragment events from decoded instructions. Timings exclude correctness guards, CUDA compilation, disassembly, patching and GPU execution.
