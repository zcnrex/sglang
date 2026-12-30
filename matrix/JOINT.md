# Six optimization tasks on four-GPU DeepGEMM MegaMoE

See the [follow-up against the frozen joint list](REFINEMENT.md) for the expanded search on disjoint rank streams.

## Final five-seed comparison

On real DeepGEMM MegaMoE the [final transformer schedules](transfer.json) reduced median paired GPU time against **ptxas and the original tuned list scheduler at all nine tested counts**. The geometric mean of the nine per-count time ratios gives **2.846% less time vs ptxas** and **1.762% vs the original tuned list**. Against a stronger list scheduler that also searches templates, register budgets, layouts, pipeline depths and cache hints, the transformer won six counts and saved 0.124% by that measure.

The original tuned list uses the earlier six-policy menu on DeepGEMM's default image. It was tuned afresh for each count on seeds 805–807. The joint list and transformer can both change the kernel configuration. They share the template search, with different tiebreaks for independent copies. The transformer also searches transfer priorities in the refinement round. These results measure policy and configuration choices. They cannot isolate a benefit of attention as an implementation technique.

Each number below is 100 × (1 − median of five within-seed median paired time ratios). Positive means less time. Each of seeds 901–905 uses 41 randomized rounds per count. The five seeds vary inputs and routing on a single allocation. The 205 rounds reuse those inputs. The harness seeds each rank with the study seed plus 900 plus rank. Neighboring study seeds share three random streams at shifted ranks, so the seeds are correlated. The final evaluation streams are disjoint from the preceding tuning streams. Reload runs an unmodified copy of the same compiler image through the replacement path. See [measurement and controls](#selection-and-controls) and [CPU replay](#replay-with-numpy).

| Tokens/GPU | Net vs ptxas | Net vs reload | Net vs tuned list | Net vs joint list | Wins vs ptxas | Wins vs tuned | Wins vs joint |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | +1.351% | +1.349% | +1.400% | −0.156% | 205/205 | 205/205 | 60/205 |
| 64 | +0.588% | +0.784% | +0.805% | +0.095% | 202/205 | 203/205 | 130/205 |
| 256 | +3.973% | +3.863% | +3.990% | −0.036% | 204/205 | 204/205 | 92/205 |
| 768 | +1.440% | +1.222% | +0.165% | +0.110% | 189/205 | 113/205 | 113/205 |
| 896 | +0.441% | +0.231% | +0.122% | −0.014% | 141/205 | 111/205 | 105/205 |
| 1,024 | +10.881% | +10.830% | +7.282% | +0.048% | 205/205 | 203/205 | 104/205 |
| 1,152 | +2.698% | +2.642% | +0.683% | +0.308% | 201/205 | 178/205 | 145/205 |
| 1,280 | +3.162% | +3.145% | +0.514% | +0.479% | 204/205 | 170/205 | 168/205 |
| 4,096 | +0.622% | +0.702% | +0.659% | +0.279% | 158/205 | 165/205 | 132/205 |

All 45 seed-by-count medians improved against ptxas. The original tuned list lost in 42 of 45. The three exceptions were one seed at 768 and two at 896. Both counts had small, variable margins across allocations. The joint list won at 8 on every seed. Its margins at 256 and 896 were smaller and changed sign across seeds. At 1,024 both methods chose the same M = 240 template with 24-row stores and epilogue prefetch disabled. The large improvement against the compiler mostly comes from template selection.

The benchmark checked each candidate against eager DeepGEMM on all four ranks before timing and checked the last output of every randomized round. All 330 shape and seed combinations across the search and evaluation jobs passed. This tests equivalence for synthetic routing and weights on the audited images. It gives no guarantee for intermediate counts, other device or compiler versions, production routing distributions or end-to-end serving latency.

The following sections include all four earlier evaluations. Each informed later searches. The headline uses the entire fifth evaluation, without substituting earlier winners.

## First held-out comparison

The [frozen schedules](final.json) reduced time against both ptxas and the original six-policy list scheduler at all nine counts on seeds 821–823. The geometric mean of the nine per-count time ratios gives savings of 2.038% and 1.028%, respectively. The joint list scheduler also tuned tiles, layout, register assignment, pipelining and cache hints. Against this stronger comparison, the transformer won five counts and saved 0.146% by the same geometric mean.

| Tokens/GPU | Net vs ptxas | Net vs reload | Net vs tuned list | Net vs joint list | Wins vs ptxas | Wins vs tuned | Wins vs joint |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | +1.093% | +0.965% | +1.000% | −0.181% | 122/123 | 123/123 | 42/123 |
| 64 | +0.613% | +0.773% | +0.775% | +0.139% | 123/123 | 123/123 | 81/123 |
| 256 | +1.714% | +1.569% | +1.663% | −0.041% | 123/123 | 123/123 | 51/123 |
| 768 | +1.241% | +1.261% | +0.137% | +0.060% | 119/123 | 71/123 | 63/123 |
| 896 | +0.292% | +0.726% | +0.850% | +0.964% | 81/123 | 104/123 | 109/123 |
| 1,024 | +6.655% | +6.653% | +3.063% | −0.053% | 123/123 | 122/123 | 60/123 |
| 1,152 | +2.838% | +2.857% | +0.711% | +0.199% | 123/123 | 112/123 | 78/123 |
| 1,280 | +3.018% | +3.069% | +0.232% | +0.263% | 123/123 | 85/123 | 86/123 |
| 4,096 | +0.717% | +0.812% | +0.790% | −0.040% | 103/123 | 106/123 | 59/123 |

Net denotes the transformer. Each cell reports paired time saved. A positive number means faster. The summary uses the median across three within-seed medians. At 768, the three reductions against the original tuned list were +0.285%, −0.015% and +0.137%. The other eight counts improved against that baseline on all three seeds. The 123 rounds mix just three input seeds on one allocation.

## What survived calibration

On all nine counts the two selectors picked the same kernel configuration for the final round. Warp controls often differed. These are calibration choices. See [the selected candidates](finalists.json) for the exact controls.

| Tokens/GPU | Surviving change relative to the default DeepGEMM template |
| ---: | --- |
| 8 | Give packed weight loads evict-first priority |
| 64 | Reduce M from 64 to 32 and store eight rows per block |
| 256 | Give weights evict-first priority and switch activation loads to normal priority |
| 768 | Give activation loads evict-last priority |
| 896 | Shift registers from the epilogue to dispatch |
| 1,024 | Raise M from 128 to 240 and store 24 rows per block |
| 1,152 and 1,280 | Keep M at 192 and reduce store rows from 48 to 32 |
| 4,096 | Disable the one-block TMEM lookahead |

The transfer-order round selected physical FFMA recoloring at 768 and 1,280. The transposed layout did not survive calibration. An early 1,152-token trial with extra prefetch took 12% longer than ptxas. Each transformation is optional. No single variant needs to improve every count.

## What changes in the fused kernel

This experiment uses four SM107 GPUs with the [same FP8 × packed FP4 workload](README.md#deepgemm-megamoe), top eight of 144 experts, hidden size 7,168 and intermediate size 3,072. Inputs, expert weights and routing scores are synthetic. A token count means tokens on each rank. The nine counts span this benchmark's previous sweep and transfer tests. The measurements cover the fused kernel only. They exclude pre-dispatch, tuning, graph capture, JIT compilation and host planning.

The transformer uses fixed analytical projections and repeated masked attention. The host supplies legal choices. Each setting below can change the executable. An unchanged setting remains eligible when the original maps better to the hardware.

| Decision | Programmed attention | Conventional algorithm and check |
| --- | --- | --- |
| [Dependency analysis](graph_heads.py) | Find previous writers and subsequent overwrites for the independent transfer groups and ordered consumers. [Register access heads](mega_registers.py) also find the next scalar access in the activation. | Last-writer and reader maps, reverse traversal of scalar accesses. The host establishes disjoint memory effects from the audited kernel. |
| [SASS schedule](plan_mega.py) | Propagate critical heights, prioritize the second independent transfer and select ready instructions. Adjust predecessor delay for descriptor readiness. | Critical-path list scheduling breaks ties by original position. Both get the same warp control choices. The order of tensor-core reductions is fixed. |
| [Register allocation](mega_registers.py) | A recurrent head picks the first free physical register between its last scalar read and unconditional overwrite. | First-fit interval coloring. Both implementations agree on 70 renames across five original images. Re-read each emitted FFMA to check both fields and exclude branches into a borrowed interval. |
| [Shared-memory banks](mega_layout.py) | Count 16-byte vector accesses to each bank quartet. Recurrent maximum and minimum heads select the XOR mask of an alternate column-major layout. | Direct enumeration of all eight masks. Patch both STSM output and LDS input addresses in the BF16 L2 epilogue. Check that they describe the same bijection over 128 vectors per atom. |
| [Software pipeline](mega_config.py) | Schedule loads from TMEM, waits and consumption under register buffer reuse edges. Decode the order into an epilogue prefetch depth. | List scheduling on the same graph. A separate candidate shrinks the mainloop TMA ring by one stage, including its barriers. |
| [GEMM tile](joint_policy.py) | Repeatedly remove the smallest trial until reaching the median, then select the lowest-cost legal candidate. | Ordinary medians and a discrete minimum. The driver captures each tile separately with DeepGEMM's matching tensor maps and launch parameters. |

The scalar allocator borrows slots within unpredicated straight-line regions. An FFMA produces a temporary and the next FFMA accessing it reads and overwrites that name. Allocation changes the first destination and the second source. The second destination remains fixed. No extra registers or spills are needed for this edit. Separate recompiled candidates change the dispatch and epilogue warpgroup budgets.

The original shared layout already has modeled peak multiplicity one. For the alternate layout, mask zero gives an eight-way read conflict in the model. Mask seven gives peak one for both stores and loads. This is an address calculation for eight-lane waves. We did not measure conflict counters. Both schedulers use an abstract four-slot load-to-wait edge. The graph determines a feasible order and hardware timing determines which template to keep.

## Follow-up search

The four losses against joint list in the first comparison determined the scope of a second search. The original test seeds therefore informed its design. The second comparison uses fresh calibration and evaluation seeds. Counts outside these four keep their frozen schedules.

For each additional configuration, both schedulers choose the order of the two independent packed weight and scale loads [before compilation](mega_config.py). The conventional order keeps the packed weights first. The transformer raises the scale tile's priority. Both emit requests into disjoint arrays under the same stage barrier. The compiler can reorder them and reschedule surrounding instructions. We retain the original binary schedule as a candidate for each method.

| Tokens/GPU | Additional template combinations |
| ---: | --- |
| 8 | Weight evict-first alone and with each of x, s, r and b |
| 256 | M = 96, 16 or 24 store rows, with f or af |
| 1,024 | M = 240, 24 store rows, with each of b, p, a and x |
| 4,096 | Disable TMEM lookahead with f, af, b or b plus f |

Names ending in `-source` use the recompiled image directly. For each scheduler, select the smallest median paired ratio to that method's incumbent from 31 rounds on each of seeds 831–833. Evaluate the resulting fixed choices on all nine counts with 41 rounds on each of seeds 841–843.

The [second set of schedules](extended.json) won against ptxas at all counts, the original tuned list at eight and the joint list at seven. In all 17 paired source configurations, disassembly showed seven packed weight loads. The 2D scale loads issued before each corresponding 4D weight load in the transformer variants and after it in the list variants. Both methods chose M = 240, 24 store rows and prefetch disabled at 1,024. Their difference there was only 0.032%. The much larger gain against ptxas mainly reflects the template choice.

| Tokens/GPU | Net vs ptxas | Net vs reload | Net vs tuned list | Net vs joint list | Wins vs ptxas | Wins vs tuned | Wins vs joint |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | +1.222% | +1.113% | +1.138% | −0.159% | 123/123 | 123/123 | 37/123 |
| 64 | +0.676% | +0.828% | +0.819% | +0.120% | 123/123 | 123/123 | 78/123 |
| 256 | +3.047% | +2.943% | +3.095% | −0.130% | 123/123 | 123/123 | 45/123 |
| 768 | +1.092% | +1.086% | −0.048% | +0.096% | 112/123 | 58/123 | 75/123 |
| 896 | +0.518% | +0.460% | +0.142% | +0.482% | 88/123 | 72/123 | 86/123 |
| 1,024 | +11.474% | +11.433% | +7.868% | +0.032% | 123/123 | 123/123 | 63/123 |
| 1,152 | +2.691% | +2.653% | +0.489% | +0.175% | 122/123 | 105/123 | 78/123 |
| 1,280 | +3.130% | +3.117% | +0.453% | +0.289% | 123/123 | 94/123 | 98/123 |
| 4,096 | +0.623% | +0.680% | +0.462% | +0.116% | 93/123 | 85/123 | 73/123 |

## Activation transfers

The second round lost to the joint list at 8 and 256 and to the original tuned list at 768. A third search targets these counts. It uses the same selection rule as the second search. This time the transformer schedules the activation scale load before the activation load, leaving the weight order unchanged. Both methods retain their previous choice as a candidate. The d suffix denotes this activation experiment. The z option sets evict-first on the weight scale tile, and q requests two-way unrolling of the weight transfer loop.

| Tokens/GPU | Additional choices for both schedulers |
| ---: | --- |
| 8 | fd, fzd, afzd, fqd |
| 256 | M = 96 with 16 or 24 store rows and fd or fzd. Also test 24 rows with fqd. |
| 768 | M = 192 with 32 store rows and bd or ad, 24 or 16 store rows with ad, or the default store size with bad or aqd |

Each of the three calibration seeds 851–853 runs 31 paired rounds. Seeds 861–863 are fresh evaluation inputs with 41 rounds each. The selection process uses earlier rounds to guide exploration. Compare all three validation tables to see variation across allocations and inputs.

The [activation round](activation.json) won against the original list on eight counts. At 768, the effect changed sign across three allocations even though the schedules stayed fixed. At 8 and 256 both methods selected evict-first for weight scales. They still ran faster with the conventional load-order policy.

| Tokens/GPU | Net vs ptxas | Net vs reload | Net vs tuned list | Net vs joint list | Wins vs ptxas | Wins vs tuned | Wins vs joint |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | +1.502% | +1.351% | +1.447% | −0.149% | 123/123 | 123/123 | 34/123 |
| 64 | +0.632% | +0.804% | +0.756% | +0.069% | 121/123 | 122/123 | 70/123 |
| 256 | +3.918% | +3.903% | +3.947% | −0.066% | 123/123 | 123/123 | 53/123 |
| 768 | +1.386% | +1.278% | −0.031% | −0.091% | 120/123 | 57/123 | 64/123 |
| 896 | +0.264% | +0.720% | +0.158% | +0.517% | 84/123 | 77/123 | 103/123 |
| 1,024 | +12.442% | +12.308% | +8.933% | +0.000% | 123/123 | 123/123 | 62/123 |
| 1,152 | +2.794% | +2.735% | +0.669% | +0.249% | 123/123 | 104/123 | 84/123 |
| 1,280 | +3.388% | +3.320% | +0.480% | +0.485% | 121/123 | 104/123 | 99/123 |
| 4,096 | +0.548% | +0.826% | +0.810% | +0.168% | 94/123 | 103/123 | 80/123 |

## Apply SASS scheduling to the recompiled templates

The fourth search revisits the losses at 8, 256 and 768 and the tie at 1,024. Each method can retain its incumbent. Both can now apply the same warp policies to the same recompiled image, starting from the conventional source order. The transformer gives independent weight scale transfers and TMEM copies higher priority, as in the first calibration. Names with `post` identify this pass. It operates on nine additional exact instruction images. At 768 both methods can also select physical recoloring.

| Tokens/GPU | Templates | Warp policies |
| ---: | --- | --- |
| 8 | afzd and fzd | issue, pack, base, role |
| 256 | M = 96 with 16 or 24 store rows and fzd | issue, pack, base, mid |
| 768 | ad at M = 192 with 16, 24 or 32 store rows, or bad at the default store size | alu, role, color, broad, near |
| 1,024 | M = 240 with 24 store rows and p | issue, pack, base, far |

Each scheduler independently minimizes its median paired ratio against its own incumbent on seeds 871–873, 25 rounds per seed. The fourth evaluation runs the locked choices at every count on five fresh seeds, 881–885, with 41 rounds per seed.

The [post-pass](post.json) lowered time on eight counts against the compiler and the original list. At 896 the same schedule that won in the first three allocations now lost against both, including five losses in five seed medians against ptxas. This result motivated testing whether the 1,024-token choice also works at 896.

| Tokens/GPU | Net vs ptxas | Net vs reload | Net vs tuned list | Net vs joint list | Wins vs ptxas | Wins vs tuned | Wins vs joint |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | +1.497% | +1.415% | +1.496% | −0.168% | 205/205 | 205/205 | 59/205 |
| 64 | +0.603% | +0.749% | +0.724% | +0.082% | 204/205 | 204/205 | 132/205 |
| 256 | +3.931% | +3.847% | +3.880% | −0.051% | 205/205 | 205/205 | 93/205 |
| 768 | +1.405% | +1.442% | +0.046% | +0.121% | 204/205 | 101/205 | 126/205 |
| 896 | −0.177% | −0.477% | −0.178% | −0.267% | 75/205 | 88/205 | 64/205 |
| 1,024 | +10.852% | +11.131% | +7.518% | +0.188% | 205/205 | 174/205 | 126/205 |
| 1,152 | +2.914% | +2.862% | +0.681% | +0.182% | 202/205 | 179/205 | 133/205 |
| 1,280 | +3.016% | +3.003% | +0.415% | +0.420% | 204/205 | 155/205 | 152/205 |
| 4,096 | +0.612% | +0.663% | +0.571% | +0.347% | 159/205 | 153/205 | 134/205 |

## Transfer to 896 and reduce reordering at low counts

For 896, use the 1,024-token M = 240, store = 24 template with TMEM prefetch disabled. Try it alone, with a larger dispatch register budget, with weight evict-first or with both. Also try the post-pass with issue, base, pack and far on that tile with prefetch disabled.

At 8 and 256, revisit the two smaller cases where the transformer consistently trailed the joint list. The new priorities leave weight loads first, changing only activation or TMEM scale transfers. At 8, try base and near with priority 2, role with priority 4, and pack and alu with priority 6 on afzd. At 256, try mid, issue, pack, near and role with priority 4 on M = 96, store = 24 and fzd. For the list scheduler these suffixes identify the matched policy trial. Original-position tie breaking keeps the original transfer order.

The selection uses seeds 891–893, with 31 paired rounds each. The fifth evaluation uses five fresh seeds 901–905 and 41 paired rounds each. As in the previous rounds, the two algorithms may keep their existing schedules.

## Host decision costs

Ratio of attention to conventional CPU time on local Apple Silicon, using the median of 11 batches of two calls with one BLAS thread. Values above one mean the attention program took longer. The schedule and register rows use the original 1,024-token image with M = 128. These Python and NumPy measurements exclude compilation, disassembly, file access and GPU time. The ordinary algorithms usually cost less on the host. Cache the winning binaries for repeated use.

| Decision | Attention time / conventional time |
| --- | ---: |
| Dependencies for one four-node copy and reduction group | 40.61× |
| Role schedule and warp controls on 6,384 instructions | 1.90× |
| Extract scalar lifetimes and assign registers | 2.40× |
| Evaluate eight shared layouts | 0.99× |
| Compare two buffer depths for two store blocks | 40.63× |
| Select among 16 tiles with 15 measurements each | 2.39× |

## Selection and controls

1. Screen 16 M and store tile pairs in two grids (seeds 801 and 803). Screen recompiled variants on seed 802. For each count retain the default kernel and the two fastest alternatives by median ratio to the unmodified reload. Screen cache hints separately on seed 804 and keep two. Each screen has 15 randomized rounds per count.
2. Calibrate the first three configurations on seeds 805–807 and the two cache configurations on seeds 808–810. Use 13 rounds per seed, giving each candidate 39 observations. All candidates within a round share the input, routing, and compiler controls. The two calibration groups run in separate jobs. Their ratios use the original ptxas launch in each round.
3. Minimize the median of those 39 ratios independently for each scheduler and count. The **original tuned list** gets the six previous controls on the default image. The **joint list** and **transformer** get the same surviving configurations and controls, including the original six. Both selectors have to agree when given the same measurements. Freeze the original tuned list. Send the joint list and transformer finalists to another comparison.
4. On seeds 811–813, rerun the two finalist configurations with their warp policies. The list scheduler always issues equal-height transfers in original order. For each finalist the transformer tests each nonempty subset of three priorities, encoded in the name after an underscore. Bit 1 swaps the packed weight and scale TMA loads, bit 2 swaps the two independent TMEM scale copies, and bit 4 swaps the activation and scale TMA loads. Omit unavailable TMEM pairs. This gives the transformer up to seven distinct orders per finalist and list one. Both can select either finalist. Choose by the median of 93 ratios and freeze the three schedules before touching evaluation inputs.
5. On seeds 821–823 run the original captured ptxas graph, unmodified reload, original tuned list, joint list and transformer. For each count compare direct time ratios within each of 41 randomized rounds per seed. Report the median of the three seed medians as percent time saved. Positive means faster. Rounds within a seed share input data and should not be treated as independent workload samples.

| Configuration | Meaning |
| --- | --- |
| stock | DeepGEMM default image for this count |
| tile-M-S | Two-CTA block with M rows, 128 columns, K of 128, S rows per store and two epilogue warpgroups |
| x, s, xs | Transposed XOR layout, one fewer TMA stage, or both |
| p, xp | Toggle TMEM prefetch between zero and one block ahead, alone or with layout x. Omit when only one block fits. |
| r, b | Dispatch / non-epilogue / epilogue register budgets of 80 / 40 / 192 and 112 / 40 / 176. Default is 96 / 40 / 184. |
| f, l | Give the packed weight TMA load evict-first or evict-last priority |
| a, af, al | Switch activation eviction priority between normal and last. Optionally combine with the weight hint. |

The [six existing policies](ATTENTION.md#six-policies-per-scheduler) are base, alu, role, near, mid and far. **Issue** favors continued issue on uniform and integer address instructions. **Pack** adds yields on conversion and packing instructions. **Broad** extends role yields to conversions, comparisons and packing. **Color** applies register reassignment to role and is omitted for both schedulers when no safe slot exists. During calibration each method gets up to 50 candidates per count. The transformer and list algorithms can emit the same decisions. A timing advantage measures a scheduling policy on this workload and does not establish an inherent advantage of the attention implementation.

## Reproduce on SM107

To rerun the final schedules directly, use one clean checkout and run this from the branch root.

```bash
TASK=mega MEGA_STUDY=joint JOINT=validate JOINT_PLAN=matrix/transfer.json \
    SEEDS="901 902 903 904 905" TRIALS=41 bash matrix/run.sh
PYTHONPATH=. python3 matrix/joint_policy.py report mega-{901..905}.csv
```

Use the [GPU environment](README.md#reproduction). Each command below that calls `matrix/run.sh` needs its own fresh checkout and four peer-connected SM107 GPUs. The joint mode uses the default nine counts. The JIT must expose its generated CUDA instantiation and the exact matching DeepGEMM header. The variant builder writes a private include tree inside the run directory. It leaves the installed package and original JIT code intact. The SASS pass rejects unrecognized instruction images. The repository omits third-party headers, cubins and disassembly. During recompilation ptxas reported `Vector Type not specified properly` warnings. The builds completed and the harness checked output equivalence. The cause of the warnings remains unresolved.

```bash
export TASK=mega MEGA_STUDY=joint TRIALS=15
JOINT=tiles SEEDS=801 bash matrix/run.sh
JOINT=profiles SEEDS=802 bash matrix/run.sh
JOINT=tiles TILES=32:16,64:8,64:32,96:24,96:48,128:16,192:32,240:8,240:40 SEEDS=803 bash matrix/run.sh
JOINT=cache SEEDS=804 bash matrix/run.sh
```

For a new search, collect the resulting CSV files and substitute the raw `mega-SEED.csv` files for the corresponding JSON files in the selection commands below. Rebuild the plans before each dependent run.

```bash
export TASK=mega MEGA_STUDY=joint JOINT=calibrate TRIALS=13
JOINT_PLAN=matrix/initial.json SEEDS="805 806 807" bash matrix/run.sh
JOINT_PLAN=matrix/cache.json SEEDS="808 809 810" bash matrix/run.sh
```


For the combined refinement and validation run, place the six calibration files in a fresh checkout. Alternatively set `JOINT_PLAN=matrix/finalists.json` to reuse the supplied finalists. The following command sets the refinement and evaluation seeds and trial counts internally. The second command runs evaluation alone with the frozen plan.

```bash
TASK=mega MEGA_STUDY=joint JOINT=confirm bash matrix/run.sh
TASK=mega MEGA_STUDY=joint JOINT=validate JOINT_PLAN=matrix/final.json \
    SEEDS="821 822 823" TRIALS=41 bash matrix/run.sh
```

Run the follow-up from a fresh checkout with the frozen first-round plans. The command calibrates on the four selected counts, writes `extended.json`, then re-evaluates all nine counts.

```bash
TASK=mega MEGA_STUDY=joint JOINT=extend bash matrix/run.sh
# Run the activation search in a separate clean directory.
TASK=mega MEGA_STUDY=joint JOINT=activation bash matrix/run.sh
# Run the combined pass in a separate clean directory.
TASK=mega MEGA_STUDY=joint JOINT=finish bash matrix/run.sh
# Run the transfer search in a separate clean directory.
TASK=mega MEGA_STUDY=joint JOINT=repeat bash matrix/run.sh
```

## Replay with NumPy

Each [measurement file](paired/joint/) groups rows by token count and variant. The same array index identifies a paired round. Integers store fractions of that round's original ptxas time in units of 10⁻⁸. Both the raw GPU CSVs and these files work with the selection and reporting commands.

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1
d=matrix/paired/joint
python3 matrix/joint_policy.py shortlist "$d"/{801,802,803}.json | diff - matrix/initial.json
python3 matrix/joint_policy.py shortlist "$d"/804.json | diff - matrix/cache.json
python3 matrix/joint_policy.py lock "$d"/{805..810}.json | diff - matrix/finalists.json
python3 matrix/joint_policy.py refine --plan matrix/finalists.json "$d"/{811..813}.json | diff - matrix/final.json
python3 matrix/joint_policy.py report "$d"/{821..823}.json
python3 matrix/joint_policy.py compose --plan matrix/final.json "$d"/{831..833}.json | diff - matrix/extended.json
python3 matrix/joint_policy.py report "$d"/{841..843}.json
python3 matrix/joint_policy.py compose --plan matrix/extended.json "$d"/{851..853}.json | diff - matrix/activation.json
python3 matrix/joint_policy.py report "$d"/{861..863}.json
python3 matrix/joint_policy.py compose --plan matrix/activation.json "$d"/{871..873}.json | diff - matrix/post.json
python3 matrix/joint_policy.py report "$d"/{881..885}.json
python3 matrix/joint_policy.py compose --plan matrix/post.json "$d"/{891..893}.json | diff - matrix/transfer.json
python3 matrix/joint_policy.py report "$d"/{901..905}.json
```
