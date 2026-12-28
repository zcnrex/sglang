# Looped attention across six optimization tasks

The [joint MegaMoE experiment](JOINT.md) extends all six decisions to the fused kernel. This page describes the earlier scheduling study.

At **1,024 tokens per GPU**, the transformer-selected schedule reduced DeepGEMM MegaMoE kernel time by **4.161% against ptxas** and **0.337% against an independently tuned critical-path list scheduler** on two new SM107 evaluation seeds. A separate run with the previously selected schedules reproduced the win. The advantage shrinks or disappears at other token counts.

## What the transformer does

All six programs use [the same saturated attention primitive](../schedule.py) and fixed projections. Repeated steps share parameters. Host code decodes operands, provides legal candidates and boundaries, checks outputs and emits binaries. These are hand-programmed task-specific heads, with no trained weights. In this earlier experiment the first two tasks apply to GEMM and MegaMoE. The other four apply to GEMM, while MegaMoE keeps the library's register allocation, layout, pipeline and tile.

| Task | Transformer decision | Conventional control | Observed outcome |
| --- | --- | --- | --- |
| [Dependencies](GRAPH.md) | Attend to the last matching writer and next overwrite | Traversal with last-writer and reader maps | Exact graph agreement on 64 randomized FFMA blocks and the GEMM region |
| [SASS scheduling](plan_mega.py) | Propagate critical heights, select ready instructions, prioritize independent scale transfers and choose yield locations | Critical-path list with original-position ties, greedy hint placement | 0.337% less kernel time vs tuned list at 1,024 tokens per GPU |
| [Physical register coloring](GRAPH.md) | Attend to first and last uses, then repeatedly select an interference vertex and aligned free color | First-fit coloring in degree and first-use order | Both 384-word outputs matched exactly |
| [Shared banks](CHOICES.md) | Count lane-to-bank collisions, reduce to peak multiplicity and select a permutation | Scalar and vectorized enumeration | Same mask 3, predicted worst read multiplicity falls from four to one |
| [Software pipeline](CHOICES.md) | Issue copies, waits and consumption under dependencies and buffer reuse constraints | List scheduling on the same DAG | Same two-stage plan, 31 modeled slots vs 36 with one stage |
| [GEMM tile](CHOICES.md) | Use repeated masked selection to find the trial median and select a feasible tile | Search by median time | Same five winners in the full sweep and a fresh four-candidate run |

The ordinary implementations generally have lower CPU overhead. On the 6,384-instruction MegaMoE image, planning the role schedule took about 4.1 ms in NumPy vs 2.1 ms for the Python list path (median of 21 calls including rewriting, excluding disassembly). Selecting one of three policies from 41 observations each took roughly 0.15 ms vs 0.01 ms. The policy decisions can be cached. None of these costs are included in GPU timings.

## Fresh four-GPU measurements

Both jobs ran the [same revision](https://github.com/zcnrex/sglang/commit/b704ae3bc730076110cfafe56ccc088358fe8e3c) on four expert-parallel ranks. The [measurement protocol](README.md#deepgemm-megamoe) uses synthetic inputs and routing with DeepGEMM's real fused FP8×FP4 kernel. Before timing, each variant had to reproduce the eager output bit for bit on every rank. All 25 combinations of shape and seed passed. Each seed varies inputs, routes and launch order.

Each round shuffles variants and times eight replays per variant after a lead-in. The comparison uses the maximum time across ranks for each variant. For each seed we take the median of 41 paired time ratios. Tables show 100 × (1 − the median of the two seed medians). Positive values mean less time. Net/list uses direct paired ratios, so it can differ from subtracting the ptxas columns. Wins count strictly faster rounds. Rounds reuse inputs within a seed.

### Six policies per scheduler

Each scheduler independently minimized median time relative to ptxas on seed 701. The choices below were recorded before analyzing seeds 702 and 703. The conventional and attention selectors agreed when given identical measurements. Each round included the two sets of six schedules, the original ptxas graph, an unchanged reload and an arithmetic-yield-only control.

| Tokens/GPU | List / net policy | List vs ptxas | Net vs ptxas | Net vs list | Net vs reload | Net wins vs ptxas | Net wins vs list |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | role / mid | +0.040% | +0.129% | +0.136% | +0.055% | 60/82 | 52/82 |
| 64 | role / role | +0.108% | +0.174% | +0.038% | +0.033% | 56/82 | 40/82 |
| 256 | mid / near | +0.030% | +0.204% | +0.136% | +0.274% | 67/82 | 65/82 |
| 1,024 | role / role | +3.878% | +4.161% | +0.337% | +4.275% | 82/82 | 58/82 |
| 4,096 | far / base | −0.221% | +0.057% | +0.291% | +0.094% | 42/82 | 50/82 |

At 1,024 the gains over list were 0.331% and 0.342% by seed. Both schedulers used the role policy, which encourages arithmetic warps to yield and favors continued issue on eligible uniform instructions. Changing arithmetic yield hints alone saved 3.81% vs ptxas. The additional difference between role schedules comes from reversing seven independent TMA load pairs and two TMEM scale copy pairs, with a corresponding descriptor delay adjustment. The tensor-core reduction order stays fixed. A conventional scheduler could implement the same priority. This experiment measures the policy's effect on GPU execution.

Spacing the transformer's arithmetic hints farther apart reduced savings at 1,024 to 3.848%, 3.232% and 2.609% vs ptxas for near, mid and far respectively. At 4,096 the selected schedule was essentially tied with ptxas.

### Previously selected schedules

A second job used seed 301's role schedules for both methods without recalibration. All five counts map to 1,024 by nearest calibration count. Only the selected schedules and the two compiler controls ran on seeds 611 and 612.

| Tokens/GPU | List vs ptxas | Net vs ptxas | Net vs list | Net vs reload | Net wins vs ptxas | Net wins vs list |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 768 | +0.959% | +1.050% | +0.121% | +0.898% | 80/82 | 47/82 |
| 896 | +0.089% | +0.016% | −0.058% | −0.416% | 42/82 | 33/82 |
| 1,024 | +3.817% | +4.242% | +0.434% | +4.125% | 82/82 | 80/82 |
| 1,152 | +2.447% | +2.455% | +0.025% | +2.409% | 82/82 | 44/82 |
| 1,280 | +2.578% | +2.630% | +0.042% | +2.589% | 82/82 | 47/82 |

The two 1,024-token gains over list were 0.479% and 0.389%. At 896 the schedule lost to list and reload. The small margins at 1,152 and 1,280 offer little evidence for a consistent advantage over list.

## Replay the paired measurements

The [MegaMoE TSV files](paired/) store one randomized round per row. Each integer represents a ratio in units of 10⁻⁸ relative to the same round's ptxas time. From the branch root with Python and NumPy, run the following commands.

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1
python3 matrix/compare_mega.py matrix/paired/{701,702,703}.tsv
python3 matrix/compare_mega.py --selected-only matrix/paired/{301,611,612}.tsv
python3 matrix/compare_mega.py matrix/paired/{301,302,303}.tsv
python3 matrix/compare_mega.py matrix/paired/{301,401}.tsv
```

## Earlier three-policy replay

The earlier comparison used seed 301 to select from base, ALU and role, with 41 observations each. The split was retrospective because the evaluation results had already been examined. Rewriting all five audited images with the new dependency and scheduling heads reproduced the original implementation's 30 candidate word sequences exactly. The table uses seeds 302 and 303.

| Tokens per GPU | List / net choice | List vs ptxas | Net vs ptxas | Net vs list | Net vs reload | Wins vs list |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | role / alu | +0.007% | +0.182% | +0.238% | +0.044% | 62/82 |
| 64 | alu / role | +0.051% | −0.043% | −0.076% | +0.070% | 30/82 |
| 256 | alu / role | +0.170% | +0.223% | +0.081% | +0.097% | 47/82 |
| 1,024 | role / role | +3.797% | +4.215% | +0.460% | +4.317% | 71/82 |
| 4,096 | base / base | −0.089% | +0.002% | +0.057% | −0.089% | 47/82 |

At 1,024, the two per-seed gains against list were 0.403% and 0.517%. Against the prior transformer's ALU schedule they were 0.309% and 0.172%. The 4,096-token result is effectively a tie with the compiler. The calibrated policy avoids the earlier ALU regression there.

For token counts absent from calibration, the closest count by absolute distance supplies the policy. Seed 401 tests transfer from 1,024 without recalibration. Each row has 41 pairs.

| Tokens per GPU | Net vs ptxas | Net vs list | Wins vs list |
| ---: | ---: | ---: | ---: |
| 768 | +1.328% | −0.118% | 19/41 |
| 896 | +0.226% | +0.533% | 39/41 |
| 1,152 | +2.337% | +0.231% | 26/41 |
| 1,280 | +2.944% | +0.107% | 24/41 |

## Run with new inputs

Use the [GPU environment](README.md#reproduction) and a fresh checkout for each run. The exact-image guards are unchanged. In the first command the transformer determines the GEMM dependencies, instruction order and physical colors. It then proposes a mask, staging plan and warp tiles before compilation and scores the measured candidates. The reference is included in the timing grid.

```bash
TASK=search ATTENTION=1 bash matrix/run.sh
```

For four-GPU MegaMoE use the following options separately. The first reuses the supplied calibration and emits the selected list and transformer schedules plus the original and reload controls. The second collects new calibration and validation samples for all candidates.

```bash
TASK=mega MEGA_STUDY=deploy MEGA_CALIBRATION=matrix/paired/301.tsv \
    TOKENS=768,896,1024,1152,1280 SEEDS="611 612" bash matrix/run.sh
PYTHONPATH=. python3 matrix/compare_mega.py --selected-only matrix/paired/301.tsv mega-{611,612}.csv

TASK=mega MEGA_STUDY=sweep SEEDS="701 702 703" bash matrix/run.sh
PYTHONPATH=. python3 matrix/compare_mega.py mega-{701,702,703}.csv
```

The sweep adds three experimental policies per scheduler. They space arithmetic yield hints more than 2, 4 or 8 instruction positions apart. Recurrent local attention selects nonconflicting priority maxima in parallel and removes their neighbors. The conventional baseline sorts by the same priority and greedily accepts feasible positions. Both skip protected stall modes and reuse words. Set `MEGA_STUDY=replay` for only the three original policies with attention-derived dependencies.
