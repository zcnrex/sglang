# Looped attention across six optimization tasks

At **1,024 tokens per GPU**, the transformer-selected MegaMoE schedule reduced kernel time **4.215% against ptxas** and **0.460% against the independently tuned critical-path list scheduler**. It won 82 of 82 pairs against ptxas and 71 of 82 against list. Those are results from replaying the earlier SM107 trials. The extension has not had a fresh cluster run.

## What the transformer does

All six programs use [the same saturated attention primitive](../schedule.py) and fixed projections. Repeated steps share parameters. Host code decodes operands, provides legal candidates and boundaries, checks outputs and emits binaries. These are hand-programmed task-specific heads, with no trained weights. The first two tasks apply to GEMM and MegaMoE. The other four apply to GEMM, while MegaMoE keeps the library's register allocation, layout, pipeline and tile.

| Task | Transformer decision | Conventional control | Observed outcome |
| --- | --- | --- | --- |
| [Dependencies](GRAPH.md) | Attend to the last matching writer and next overwrite | Traversal with last-writer and reader maps | Exact graph agreement on 64 randomized FFMA blocks and the GEMM region |
| [SASS scheduling](plan_mega.py) | Propagate critical heights, select ready instructions, prioritize independent scale transfers and choose yield locations | Critical-path list with original-position ties, greedy hint placement | 0.460% less kernel time at 1,024 tokens per GPU |
| [Physical register coloring](GRAPH.md) | Attend to first and last uses, then repeatedly select an interference vertex and aligned free color | First-fit coloring in degree and first-use order | Both 384-word outputs matched exactly |
| [Shared banks](CHOICES.md) | Count lane-to-bank collisions, reduce to peak multiplicity and select a permutation | Scalar and vectorized enumeration | Same mask 3, predicted worst read multiplicity falls from four to one |
| [Software pipeline](CHOICES.md) | Issue copies, waits and consumption under dependencies and buffer reuse constraints | List scheduling on the same DAG | Same two-stage plan, 31 modeled slots vs 36 with one stage |
| [GEMM tile](CHOICES.md) | Use repeated masked selection to find the trial median and select a feasible tile | Search by median time | Same five winners, even when restricting the original measurements to four proposed candidates |

The ordinary implementations generally have lower CPU overhead. On the 6,384-instruction MegaMoE image, planning the role schedule took about 4.1 ms in NumPy vs 2.1 ms for the Python list path (median of 21 calls including rewriting, excluding disassembly). Selecting one of three policies from 41 observations each took roughly 0.15 ms vs 0.01 ms. The policy decisions can be cached. None of these costs are included in GPU timings.

## Replay the paired measurements

From the branch root with Python and NumPy, no GPU required.

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1
python3 matrix/compare_mega.py matrix/paired/{301,302,303}.tsv
python3 matrix/compare_mega.py matrix/paired/{301,401}.tsv
```

The [paired files](paired/) preserve timings from the previous EP4 experiment as integer ratios in units of 10⁻⁸ of the same round's ptxas time. Each row contains one randomized round. Columns include the original cubin reloaded and each scheduler's base, ALU and role variants. The [measurement protocol](README.md#deepgemm-megamoe) uses the maximum across four ranks. Inputs, routing and launch order vary by seed. The original experiment required bitwise equality with the eager library result on all ranks. These are synthetic inputs to the real fused FP8×FP4 kernel.

The comparison selects the minimum median time separately for each scheduler and token count on seed 301. Each selector receives three candidates and 41 observations per candidate. The two algorithms agree on policy selection when given the same measurements. The primary shape selects role for both. The ALU policy encourages yields during arithmetic. Role also favors continued issue by uniform instructions. List and attention differ in their copy order and the delay required for descriptor readiness. These are the sources of any difference in GPU time when their control policy matches. Much of the gain over the compiler also appears in the [yield-only control](RESULTS.md#warp-policy-controls).

The table uses the median of each evaluation seed's median paired time ratio, converted to percent saved. Positive values mean faster. The selection code never reads 302 or 303 when picking a policy. These are retrospective splits of previously examined measurements, so they do not provide independent confirmation on a new allocation. Rewriting all five audited instruction images with the new dependency and scheduling heads reproduced the original implementation's 30 candidate word sequences exactly.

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
    SEEDS="611 612" bash matrix/run.sh
python3 matrix/report.py mega-{611,612}.csv

TASK=mega MEGA_STUDY=sweep SEEDS="701 702 703" bash matrix/run.sh
PYTHONPATH=. python3 matrix/compare_mega.py mega-{701,702,703}.csv
```

The sweep adds three experimental policies per scheduler. They space arithmetic yield hints more than 2, 4 or 8 instruction positions apart. Recurrent local attention selects nonconflicting priority maxima in parallel and removes their neighbors. The conventional baseline sorts by the same priority and greedily accepts feasible positions. Both skip protected stall modes and reuse words. These additional policies have CPU equivalence checks only and are excluded from the timing tables. Set `MEGA_STUDY=replay` for only the three original policies with attention-derived dependencies.
