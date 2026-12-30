# Further MegaMoE tuning against the published joint list

## Final comparison

On four SM107 GPUs, the [frozen transformer plan](next.json) reduced the median paired kernel time at **all nine measured counts** against each published baseline. Geometric mean time savings were **0.571% versus the joint list**, **2.128% versus the original tuned list** and **3.254% versus ptxas**. The joint list retained the template, register, cache and scheduling decisions from [the prior study](JOINT.md). Only the transformer received additional search time.

Each node's three-seed median improved at all nine counts. Across individual seeds, the transformer won 81 of 81 count and seed comparisons against both ptxas and the original tuned list. It won 80 of 81 against the joint list. At 256 tokens one seed lost by 0.015%. The median saving there was only 0.088%, so a win on a new routing distribution is uncertain.

The statistic is the median of nine seed medians of paired time ratios. Positive percentages mean less kernel time. Seeds run in groups of three on three nodes with four GPUs each. A seed supplies 41 randomized rounds, for 369 rounds per count. Each time is the maximum rank duration across the four GPUs, averaged over eight consecutive replays. The rounds within a seed reuse the same inputs. The new seeds are spaced by ten, so rank streams do not overlap across tuning or either evaluation. The last column gives the smallest and largest seed-level savings against the joint list.

| Tokens/GPU | vs ptxas | vs reload | vs tuned list | vs joint list | Seeds beating joint | Range vs joint |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | +2.036% | +1.914% | +2.005% | +0.490% | 9/9 | +0.264% to +0.594% |
| 64 | +2.272% | +2.394% | +2.418% | +1.793% | 9/9 | +1.499% to +1.897% |
| 256 | +4.280% | +4.120% | +4.223% | +0.088% | 8/9 | −0.015% to +0.269% |
| 768 | +1.773% | +1.748% | +0.462% | +0.263% | 9/9 | +0.060% to +0.769% |
| 896 | +1.351% | +1.265% | +1.167% | +0.357% | 9/9 | +0.226% to +1.096% |
| 1,024 | +10.111% | +10.121% | +6.625% | +0.629% | 9/9 | +0.406% to +0.790% |
| 1,152 | +2.822% | +2.928% | +0.693% | +0.348% | 9/9 | +0.183% to +0.410% |
| 1,280 | +3.150% | +3.175% | +0.345% | +0.365% | 9/9 | +0.279% to +0.443% |
| 4,096 | +1.169% | +1.069% | +1.038% | +0.796% | 9/9 | +0.648% to +1.181% |

The [final plan](next.json) changed just two schedules relative to the [first selection](locked.json). Both reuse the first dispatch atomic's return value. At 8 tokens it also uses the single-sender count shortcut and returns to two reduction chunks. At 256 tokens it prioritizes the activation data before the scale, requests four-way MMA loop unrolling and sets warp hints on uniform and integer address calculations.

All 330 count and seed cases passed across the two searches and evaluations. CPU replay reproduced both selected plans from 123,901 archived values. A separate calculation on the unnormalized durations also confirmed both plans and every final comparison.

The [first](first_images.json) and [final](images.json) per-image records include instruction hashes and static counts of selected opcodes. Each plan produced identical instruction images across its nine evaluation seeds. The runner checked every candidate against eager DeepGEMM bitwise on all ranks before timing, and checked the last output of each randomized round. The builds still emitted the earlier unresolved ptxas warning `Vector Type not specified properly`.

## Question and controls

Can the [programmed attention scheduler](JOINT.md#what-changes-in-the-fused-kernel) beat all three previously published baselines at all nine measured token counts? This follow-up freezes the [two list schedules](transfer.json) at commit 4b42c82. It reruns them and DeepGEMM's original ptxas kernel alongside each candidate. A fourth control reloads the unmodified compiler image in the same way as each replacement.

The transformer gets more search time and additional choices. A conventional median selector given these measurements makes the same choices. This tests the resulting schedules against the published implementations. It cannot identify an intrinsic advantage of attention or predict how a new list search with the additional choices would perform.

The workload is the same [four-GPU EP4 FP8 × FP4 DeepGEMM kernel](README.md#deepgemm-megamoe) on SM107. It uses 144 routed experts, top eight, no shared experts, hidden width 7,168 and intermediate width 3,072. Synthetic routes and weights vary with the seed. Timing includes only the fused kernel. It excludes pre-dispatch, selection, compilation, graph construction and host overhead. Each measured replay reuses its inputs. The packed weights exceed L2. Results do not establish performance for unmeasured counts or for a serving workload.

## Search

[Menus and seeds](rounds.json) record the order of experiments. I used the exploratory measurements to choose promising combinations and added some new combinations for [the final selection](search_finals.json). The first screens and selection use the original plan in transfer.json. The second search starts from locked.json. Each count keeps its incumbent as an option. The other two entries in the plan stay fixed.

For each eligible candidate, divide its duration by the joint-list duration in each randomized round. Use [recurrent masked attention](refinement.py) to compute the median over rounds within each seed, then the median of the seed medians (five at first, nine for the second selection). During selection only, quantize the ratios to millionths. Rank candidates by that value with ties going to the incumbent first, then lexical order. Check both median stages and the final choice against ordinary algorithms. Validation uses the paired ratios without selection quantization. The CSV ratio column stores a float32 duration divided by the ptxas duration. The archive rounds that column to units of 10⁻⁸.

The [template builder](mega_config.py) checks the input header digest and specialization. The configuration names inherit the [original choices](JOINT.md). An optional M and store height precede the flags. When present, a slash in the menu specifies a warp policy applied to the compiled image.

| Change | Scope |
| --- | --- |
| `h` | Fold shared-expert tests and omit prefetching unused shared tensor maps. |
| `g` | Select only the two routed phases in the activation and weight descriptor paths. |
| `v`, `q`, `u` | Request two-way activation or weight loop unrolling, or four-way MMA loop unrolling. |
| `t`, `e` | Give activation scale loads evict-last or evict-first priority. |
| `w` | Reuse the last warp ballot when checking the next slot. Pending lanes still poll with a system acquire. |
| `4`, `7`, `14`, `28` | Partition each BF16 output row into this many independent reduction chunks. Keep slot order within each vector. The default uses two chunks. |
| `i`, `j` | Try direct per-lane vector loads after the existing all-peers wait, optionally unrolling the eight slots. |
| `o` | Give the first copy priority on a tie. The model ordinarily prioritizes the second copy. |
| `alu`, `role`, `issue` | Adjust warp handoffs in arithmetic, arithmetic plus uniform instructions, or uniform and integer address calculations. This extra pass checks that only bit 109 can change and disassembles its output. |

The six original decisions remain optional. A candidate can change the compiler template without needing physical register renaming or a new shared layout. An early attempt to generate the 14-chunk variant also matched the 4-chunk suffix and stopped before collecting any timings. The corrected parser reads the whole numeric suffix. The [complete rerun](search_combine.json) is included.

## First evaluation

The [first selection](locked.json) beat ptxas and the original tuned list at every measured count. It beat the joint list at eight counts. Geometric mean time savings were 3.217%, 2.052% and 0.506% respectively. At 256 it lost to the joint list on six seeds. At 8 the 0.011% improvement was smaller than the variation across seeds. These two counts motivated further work. All rows report time saved, with positive values favoring the transformer.

| Tokens/GPU | vs ptxas | vs reload | vs tuned list | vs joint list | Seeds beating joint | Range vs joint |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | +1.707% | +1.678% | +1.604% | +0.011% | 5/9 | −0.053% to +0.080% |
| 64 | +2.300% | +2.385% | +2.408% | +1.783% | 9/9 | +1.575% to +1.843% |
| 256 | +4.186% | +4.122% | +4.205% | −0.012% | 3/9 | −0.163% to +0.132% |
| 768 | +1.820% | +1.769% | +0.365% | +0.279% | 9/9 | +0.116% to +0.433% |
| 896 | +1.413% | +1.111% | +1.078% | +0.455% | 9/9 | +0.214% to +0.781% |
| 1,024 | +9.924% | +10.046% | +6.437% | +0.585% | 9/9 | +0.480% to +0.823% |
| 1,152 | +2.879% | +3.006% | +0.711% | +0.302% | 9/9 | +0.221% to +0.417% |
| 1,280 | +3.270% | +3.284% | +0.390% | +0.325% | 9/9 | +0.251% to +0.490% |
| 4,096 | +1.136% | +1.067% | +1.094% | +0.814% | 9/9 | +0.642% to +1.046% |

### First frozen choices

All nine [selected variants](locked.json) specialize the zero-shared-expert case. The table lists changes relative to the original DeepGEMM implementation. An M tile of 240 at 1,024 is also used by the published joint list, so the large reduction versus ptxas at that count cannot all be credited to this follow-up.

| Tokens/GPU | M × store rows | Additional choices |
| ---: | ---: | --- |
| 8 | 16 × 8 | Four combine chunks, two-way activation and four-way MMA unrolling, evict-first weights and scales, normal activation priority |
| 64 | 32 × 8 | Evict-first weights and scales, normal activation priority |
| 256 | 96 × 24 | Two-way activation unrolling, evict-first weights and scales, dispatch and epilogue register budgets of 112 and 176, arithmetic handoffs |
| 768 | 192 × 32 | Two-way weight unrolling and role-based handoffs |
| 896 | 240 × 24 | No TMEM lookahead, two-way weight unrolling, evict-first activation scales |
| 1,024 | 240 × 24 | No TMEM lookahead, cached ready ballot, evict-last activation scales |
| 1,152 and 1,280 | 192 × 32 | Cached ready ballot, two-way weight unrolling and role-based handoffs |
| 4,096 | 240 × 24 and 8 | Keep different store sizes for the two GEMMs, disable TMEM lookahead and unroll the weight loop twice |

The direct-load and fully unrolled slot experiments did not enter the final menu. The observed timings drove the shortlist. These combined changes do not isolate the contribution of any one pass.

## Refinement at 8 and 256

At eight tokens, the whole rank sends from one CTA. In the [dispatch pass](mega_routes.py), `y` uses that CTA's expert counts as the grid totals, with zero prefix offsets. The runtime condition compares the token count against the number handled by one dispatch CTA. The block, grid and peer synchronization still run. For a single sweep of the grid, `c` retains the chosen expert, token index and ordinal returned by the first shared atomic. Each lane can then add its ordinal to the CTA prefix without rereading the route or taking another shared atomic. Both optimizations have a fallback for larger workloads.

The grouped reduction options `m` and `n` issue TMA reads for four or eight slot positions under one transaction barrier. They count the valid slots in each group to calculate the expected bytes. That experiment lost at 256. The installed DeepGEMM rejected an M tile of 80 before timing, so no 80-row plan was eligible. [Transfer priorities and warp policies](search_order.json) and [dispatch choices](search_dispatch.json) informed the [second selection menu](search_routes.json). That menu also tries a few new combinations. Both stages of selection keep the incumbent on an exact tie.

## Reproduction

Use the [same environment and matching DeepGEMM headers](JOINT.md#reproduce-on-sm107). Run each GPU command in its own fresh checkout with four peer-connected SM107 GPUs. The new verification mode requires exact [instruction hashes](controls.json) for every baseline, extracted from the previous validation binaries. It rejects a transformer image identical to any baseline. The legacy validation mode remains available for the earlier study.

```bash
export TASK=mega MEGA_STUDY=joint JOINT_PLAN=matrix/transfer.json
JOINT=search_small TOKENS=8,64,256 SEEDS="1000 1010 1020" TRIALS=19 bash matrix/run.sh
JOINT=search_large TOKENS=896,1024,768,1152,1280,4096 SEEDS="1030 1040 1050" TRIALS=15 bash matrix/run.sh
JOINT=search_combine TOKENS=8,64,256 SEEDS="1060 1070 1080" TRIALS=23 bash matrix/run.sh
JOINT=search_routed TOKENS=896,1024,4096 SEEDS="1090 1100 1110" TRIALS=23 bash matrix/run.sh
JOINT=search_yield TOKENS=768,1152,1280 SEEDS="1120 1130 1140" TRIALS=21 bash matrix/run.sh
JOINT=search_narrow TOKENS=8,256 SEEDS="1150 1160 1170" TRIALS=31 bash matrix/run.sh
JOINT=search_middle TOKENS=768,1152,1280 SEEDS="1180 1190 1200" TRIALS=23 bash matrix/run.sh
JOINT=search_direct TOKENS=8,64,256 SEEDS="1210 1220 1230" TRIALS=25 bash matrix/run.sh
JOINT=search_slots TOKENS=8,64,256 SEEDS="1240 1250 1260" TRIALS=25 bash matrix/run.sh
JOINT=search_finals SEEDS="1300 1310 1320 1330 1340" TRIALS=31 bash matrix/run.sh
```

To reproduce just the first evaluation, use the supplied plan. To repeat selection from scratch, collect the screen and selection CSVs in one folder. Generate a plan before running the first evaluation.

```bash
PYTHONPATH=. python3 matrix/refinement.py /path/to/csvs matrix/rounds.json --through finals > matrix/locked.json
```

Keep that same plan in each dependent checkout. Copy the first evaluation CSVs into the same folder before selecting a second time.

```bash
export TASK=mega MEGA_STUDY=joint JOINT=verify JOINT_PLAN=matrix/locked.json TRIALS=41
SEEDS="1400 1410 1420" bash matrix/run.sh
SEEDS="1430 1440 1450" bash matrix/run.sh
SEEDS="1460 1470 1480" bash matrix/run.sh
```

The second search and verification use fresh directories as above. The nine selection seeds and the nine evaluation seeds each run in three separate allocations. Each group of three seeds uses a different node within its cohort.

```bash
export TASK=mega MEGA_STUDY=joint JOINT_PLAN=matrix/locked.json TOKENS=8,256
JOINT=search_grouped SEEDS="1500 1510 1520" TRIALS=31 bash matrix/run.sh
JOINT=search_order SEEDS="1560 1570 1580" TRIALS=35 bash matrix/run.sh
JOINT=search_dispatch SEEDS="1590 1600 1610" TRIALS=31 bash matrix/run.sh
export JOINT=search_routes TRIALS=41
SEEDS="1650 1660 1670" bash matrix/run.sh
SEEDS="1680 1690 1700" bash matrix/run.sh
SEEDS="1710 1720 1730" bash matrix/run.sh
# For a new search copy all additional CSVs into the same folder, then run
# PYTHONPATH=. python3 matrix/refinement.py /path/to/csvs matrix/rounds.json --through routes > matrix/next.json
unset TOKENS
export JOINT=verify JOINT_PLAN=matrix/next.json
SEEDS="1800 1810 1820" bash matrix/run.sh
SEEDS="1830 1840 1850" bash matrix/run.sh
SEEDS="1860 1870 1880" bash matrix/run.sh
```

### NumPy replay

The [archived ratios](paired/refinement/) use the same [paired format](JOINT.md#replay-with-numpy) as the original study. Each value is relative to that round's ptxas time, rounded to units of 10⁻⁸. The first command checks the second selection against the frozen plan. The second reports both evaluations and fails if any of the 27 primary comparisons ties or loses.

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1
d=matrix/paired/refinement
python3 matrix/refinement.py "$d" matrix/rounds.json | diff - matrix/next.json
python3 matrix/refinement.py "$d" matrix/rounds.json --evaluate matrix/next.json
```
