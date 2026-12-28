# Programmed decisions for the shared-memory GEMM

[choices.py](choices.py) uses analytical weights and NumPy. The recurrent attention programs matched the conventional bank layout, software pipeline and tile selectors on the measured inputs. Both paths target the same [CUDA templates](tiled.cu). They selected identical kernel configurations, so they share the same GPU timings.

## Reproduce

From the branch root, replay the fresh shortlist with Python and NumPy. The [CSV files](paired/) contain ratios relative to each round’s reference kernel.

```bash
PYTHONPATH=. python3 matrix/choices.py --data matrix/paired
```

For the full grid, use the [single-GPU tile sweep](README.md#register-assignment-and-tiled-gemm-search) to produce `tiles-501.csv` and `tiles-502.csv`. Replaying the decisions requires only NumPy and those two files.

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1
python3 matrix/choices.py --data . --repeats 51
# Optional with the CUDA development tools
python3 matrix/choices.py --data . --build
```

The second command compiles each distinct winning configuration under `tiles/winners/` with the same spill and instruction checks as the full sweep.

For a smaller GPU experiment use a separate fresh checkout. The first step selects the mask and staging pattern without timing inputs. This leaves four warp tiles plus a reference kernel. The reference also supplies the first-launch output for the bitwise check.

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1
python3 matrix/choices.py --shortlist
export SHAPES=256x512x8192,512x2048x8192,1024x4096x4096,2048x2048x2048,4096x4096x4096
for seed in 501 502; do
    SEED="$seed" GEMM_CSV="tiles-$seed.csv" TRIALS=31 \
        python3 matrix/measure_gemm.py tiles/shortlist/*.cubin
done
python3 matrix/choices.py --data . --build
```

## What the model computes

- **Layout.** The inputs are the logical 16-byte vector addresses for the LDSM and asynchronous copy waves, with each of eight mask values encoded in bits. ReLU gates compute the AND and XOR in the swizzle. Each distinct aligned vector uses a quartet of adjacent banks. A uniform attention head sums one-hot quartet indicators across eight lanes. Recurrent eight-token attention pools the largest multiplicity, independently for reads and writes. The final head minimizes worst read multiplicity, then worst write multiplicity, then mask number. Masks 3 and 7 both achieve modeled peaks of (1, 1), compared with (4, 1) for mask 0. The model assumes distinct vectors per wave and does not estimate multicast behavior or measure hardware counters.
- **Pipeline.** The host encodes one DAG for each buffer budget. Each panel has a fetch/commit, a wait/publish and a compute/retire token. Waiting requires the current fetch and retirement of the preceding panel. A fetch must follow the previous wait and the last use of its cyclic buffer. The [looped scheduler](../schedule.py) and critical-path list scheduler compute the issue slots independently. A fetch-to-wait edge uses four abstract slots. Other edges use one. A decoder checks every edge and accepts only orders realizable by the CUDA templates. The model selects the lower makespan. Six representative panels take 36 modeled slots with one buffer and 31 with two. This chooses one tile of lookahead. Both templates are also timed on real hardware in the full sweep.
- **Tile.** Each tile receives the per-round paired time ratios from seed 501. A recurrent head selects and masks the minimum remaining trial until reaching the median, followed by an attention reduction across tiles. Scores use integer millionths of the reference time, and ties use the earlier input index. Inputs require an odd trial count and finite ratios in (0, 1024). The conventional version rounds the ordinary median to the same precision. The replay checks decisions before reporting agreement. This selector consumes measurements and makes no zero-shot latency prediction.

## Results

CPU values are median host microseconds over 51 repetitions on a local Apple Silicon machine, excluding file loading, compilation and GPU execution. Tile selection shows the median across five shapes. These compare implementations in Python and NumPy. A direct vectorized conventional bank counter removes much of the scalar Python overhead.

| Decision | Conventional | Transformer |
| --- | ---: | ---: |
| Eight layout masks | 3047.7 scalar, 102.5 vectorized | 328.2 |
| Two six-panel DAGs and stage choice | 59.3 | 2330.2 |
| 16 candidates × 31 paired trials | 29.5 | 156.3 |

All five shapes selected the 32×32 warp tile, 64×64 CTA, two stages and XOR mask 3. Limiting the original timing rows to four analytically shortlisted candidates produced the same winner on every shape. A separate SM107 run with `TASK=search ATTENTION=1` compiled and timed just those four candidates and the reference. It repeated the same five choices. Both runs used seed 501 for selection and seed 502 for validation, with 31 paired rounds per shape and seed.

| M × N × K | Full sweep, selected / reference | Fresh shortlist, selected / reference | Transformer / conventional |
| --- | ---: | ---: | ---: |
| 256 × 512 × 8192 | 0.66608 | 0.66579 | 1.00000 |
| 512 × 2048 × 8192 | 0.62272 | 0.62098 | 1.00000 |
| 1024 × 4096 × 4096 | 0.38503 | 0.38518 | 1.00000 |
| 2048 × 2048 × 2048 | 0.41520 | 0.42255 | 1.00000 |
| 4096 × 4096 × 4096 | 0.35887 | 0.35777 | 1.00000 |

The reference is the 64×64 CTA with one stage and mask 0. The transformer/conventional ratio follows from selecting the same binary. Layout and staging account for the measured improvement against the reference.
