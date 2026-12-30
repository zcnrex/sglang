# A looped transformer for SM107 SASS scheduling

This experiment compares a hand-programmed graph transformer and a conventional critical-path list scheduler on the same post-register-allocation instructions. It uses [looped weight-space programming](https://arxiv.org/abs/2612.41432). The weights are built from NumPy expressions in [schedule.py](schedule.py). There is no training or checkpoint.

The reuse-aware priority improved large-grid GPU time by 2.08% on 30 fresh kernels against a critical-path list scheduler. An ordinary scheduler using the same priority reproduced the schedules exactly and was much cheaper to run. See [measured results](RESULTS.md) for the GPU comparison, the matched-policy control and a second set of dependency graphs.

## Matrix kernels

The [latest MegaMoE comparison](matrix/REFINEMENT.md) beat all three published baselines at all nine measured token counts on SM107. Geometric mean kernel time savings were **0.571% vs joint list**, **2.128% vs tuned list** and **3.254% vs ptxas**. Only the transformer received additional tuning. The [two selection stages and both evaluations](matrix/REFINEMENT.md#numpy-replay) replay with NumPy.

The [earlier joint six-task MegaMoE experiment](matrix/JOINT.md) reduced kernel time against **ptxas and the original tuned list scheduler at all nine tested counts** on four SM107 GPUs. Geometric mean time savings were **2.846% and 1.762%** respectively across the nine counts. At 1,024 tokens per GPU the reductions were 10.881% and 7.282%. A stronger list scheduler with the expanded kernel search won three counts. The transformer's geometric mean advantage against it was 0.124%.

The [paired measurements](matrix/paired/joint/) include every search and evaluation round. [Replay the decisions and comparisons](matrix/JOINT.md#replay-with-numpy) without a GPU. The [earlier scheduling study](matrix/ATTENTION.md) isolates local SASS changes on fixed DeepGEMM templates.

The [matrix experiment](matrix/README.md) extends the scheduler to two tensor-core GEMMs and a four-GPU DeepGEMM MegaMoE launch. See the [matrix comparisons and controls](matrix/RESULTS.md) for results against ptxas and list scheduling. The remaining sections describe the original FFMA study.

## FFMA scope

The workload is 12 synthetic loops with 128 register FFMA instructions per iteration. Balanced and skewed recurrences vary the available parallelism. Cross and dense cases also read other chains. Each kernel stores every accumulator. Only contiguous stretches of plain, unpredicated scalar FFMA instructions in these generated kernels are eligible. All variants share register allocation, loop control, loads, stores and launch dimensions.

This is a narrow experiment for the tested compiler and device. The binary edits depend on the target's encoding. Do not use this rewriter for other code or ship the resulting binaries. The experiment does not cover tensor cores, variable-latency instructions, alias analysis, barriers, software pipelining or whole-model performance.

## Scheduling algorithm

1. The host constructs a register-dependence DAG and static attention masks. The issue model allows one instruction per slot, four slots for read-after-write, and one for write-after-read or write-after-write.
2. Each instruction becomes a 13-channel token (the extra priority channel is zero for FFMA). A sentinel represents an idle slot. Masked attention propagates longest remaining latency from successors until the heights stabilize. Each iteration reuses the same projections and ReLU weights.
3. In each issue slot, predecessor heads read pending flags and cooldowns. A ReLU computes readiness. A global attention head broadcasts the highest-priority eligible instruction ID. An equality test built from three ReLUs updates the selected token. The host records that ID and repeats. All queries for the global head are identical, so only one is evaluated.
4. The conventional implementation computes heights in reverse topological order and selects from a heap. Changing the priority in either implementation provides an exact cross-check. The run fails if the two implementations disagree on any instruction or issue slot for a matching policy.

| Variant | Priority or control |
| --- | --- |
| ptxas | Original optimized cubin |
| list | Largest remaining latency, then earliest original index |
| net | Four times remaining latency plus twice the number of immediate RAW consumers plus up to eight slots of ready time |
| local | Same as net plus 12 per reusable source slot from the preceding cycle, computed by three masked attention heads |
| control | Original instruction order through the same wait and reuse rewrite as the schedulers |

All rewritten variants keep four instructions at each end of each eligible run in place, insert a four-slot gap at both cuts, and regenerate the same control fields. A source gets a reuse hint if the next instruction uses it in the same slot and the current instruction does not overwrite it. The no-reuse ablation clears these hints. The original compiler binary retains its own settings.

## Run

Use a fresh directory with these sources, a CUDA development environment supporting sm_107a, the driver API, Python 3.10+ and NumPy. The scripts generate and overwrite files in the working directory. One GPU is sufficient.

```bash
bash repeat.sh
HOLDOUT=1 bash repeat.sh
# Alternatively, with Slurm and Pyxis
IMAGE=/path/to/cuda-devel.sqsh sbatch slurm.sh
# After the first job finishes, or in a separate working directory
HOLDOUT=1 IMAGE=/path/to/cuda-devel.sqsh sbatch slurm.sh
```

For a CPU-only check, run this from the checkout with NumPy installed.

```python
from schedule import dependencies, list_schedule, transformer, validate

ops = [(1, 2, 3, 1), (4, 1, 2, 4), (5, 6, 7, 5), (8, 5, 6, 8)]
graph = dependencies(ops)
assert transformer(graph, bonus=False) == list_schedule(graph)
order = transformer(graph)
validate(ops, order)
print(order)
```

## Measurement

The harness checks the instruction permutation and pairwise register hazards, then re-disassembles the exact patched binary. It compares all output bits with the original kernel for three iteration counts on new random inputs per case and shape, rejecting non-finite values. The checks cover the generated kernels and sampled inputs. They cannot prove correctness for arbitrary inputs or binaries.

The one-warp run uses 1,024 loop iterations. The larger grid uses 1,024 blocks of 128 threads and 128 iterations. The input is read before the register recurrence and the output is written at the end. Repeated launches reuse buffers deliberately to isolate arithmetic scheduling with warm caches. Timings include the entire kernel. Five warm-up rounds precede 31 rounds of randomized variant order with five launches per CUDA event pair.

Seeds 901–903 vary inputs and timing order on the same kernels. Seed 904 disables reuse hints for the rewritten variants. The holdout job repeats the initial graph seed 179 as a control, then uses graph seeds 431, 659 and 883. The two balanced cases are independent of seed and are excluded from the fresh-graph summary. CSVs in `samples/<seed>/` record individual timings and modeled slots. The schedule cost is CPU wall time for the Python or NumPy implementation after graph construction, excluding compilation, patching and GPU time. It includes mask packing but excludes construction of optional register-match tables. Recompute the summary with the commands below.

```bash
python3 summarize.py samples/901 samples/902 samples/903
python3 summarize.py samples/904
python3 summarize.py --fresh-only samples/431 samples/659 samples/883
```

In the CSV files, variants 0 through 4 follow the table order. The `same_us` column times the conventional implementation using the local transformer's priority rule. Its order and issue times are required to match exactly, so one binary covers both implementations. The summary takes the median paired time ratio across the 31 rounds for each case and run, then the geometric mean over cases and runs.
