# SM107 GEMM and MegaMoE scheduling

The SASS scheduling comparisons keep CUDA source, compilation, arithmetic, launch geometry and register allocation fixed. Separate experiments vary physical register assignment and the CUDA implementation. The original optimized machine code is the baseline. A critical-path list scheduler and a programmed looped transformer choose legal instruction orders within selected windows. A host pass assigns controls. Both schedulers get the same control policies. [Results](RESULTS.md) separate the effects of those policies from the instruction order.

See [the follow-up against the joint list](REFINEMENT.md), [all six tasks on fused MegaMoE](JOINT.md), [the earlier four-GPU scheduling comparison](ATTENTION.md) or [replay the paired MegaMoE trials](ATTENTION.md#replay-the-paired-measurements) with NumPy.

## Coverage

| Task | Implementation | Limits |
| --- | --- | --- |
| Instruction dependencies | [Register graph](../schedule.py) plus [load-to-fragment edges](plan_gemm.py) and [ordered group edges](plan_mega.py) | Exact-image windows with known address and synchronization boundaries |
| SASS scheduling | Critical-path list and programmed recurrent attention on the same graph | Legal local permutations and explicit timing rules |
| Register allocation | [Live intervals and interference graph coloring](allocate.py) of physical SASS groups | Fixed register budget and selected groups in the register GEMM |
| Shared bank conflicts | [Address enumeration](tune.py) and an XOR permutation | Model for the actual 16-byte transactions in [tiled.cu](tiled.cu) |
| Software pipelining | [Single and double buffering](tiled.cu) and a [SASS pass](pipeline.py) on the double-buffered loop | One tile of lookahead, one CTA barrier per steady-state iteration in the two-stage variant |
| Tile selection | [Measured discrete search](select_tiles.py) with compilation and spill checks | Four CTA tiles × two stage counts × two layouts |

The [looped attention extension](ATTENTION.md) implements all six decisions. It compares [dependency and coloring heads](GRAPH.md) with graph algorithms and [layout, pipeline and tile heads](CHOICES.md) with conventional search. The original commands below retain their baseline implementations. With the original commands, physical coloring and layout search target GEMM. Use [joint mode](JOINT.md#reproduce-on-sm107) to vary the fused MegaMoE kernel as well.

## Reproduction

Use a clean checkout and a development environment with SM107 GPUs, nvcc and nvdisasm from CUDA 13.4, Python 3.12, NumPy and CUDA PyTorch. The GEMM needs one GPU. MegaMoE needs four peer-connected GPUs on one host and the compatible DeepGEMM build with the FP8×FP4 MegaMoE API. The measured build used the SGLang DeepGEMM 0.2.9 package and PyTorch 2.15. A matching package version alone does not guarantee identical code generation.

Run from the root of this branch. On a local installation make the package importable as `deep_gemm`. Set the NCCL and Gloo interface names if the machine does not use eth0.

```bash
TASK=gemm bash matrix/run.sh
TASK=mega bash matrix/run.sh
python3 matrix/report.py gemm-*.csv mega-*.csv

# Slurm with Pyxis, both workloads. DG_PACKAGE contains deep_gemm/.
IMAGE=/path/to/cuda-devel.sqsh DG_PACKAGE=/path/to/package-root sbatch matrix/job.sh
```

The defaults run three seeds (301, 302, 303) and 41 measured rounds per shape and seed. For a smoke run set `SEEDS=301 TRIALS=3`. Run each experiment in a fresh directory. The scripts write generated binaries, disassembly, private JIT cache, variants and CSVs there. The post-pass requires exact SHA-256 matches of the original instruction arrays and re-disassembles each emitted copy. Review the schedule constraints if a compiler or hardware change produces a new image. Never bypass the checks or install these binaries as library replacements.

## FP16 GEMM

The kernel computes FP32 C = A × Bᵀ with row-major half inputs A[M,K] and B[N,K]. Four warps compute a 256×64 block. Each warp owns 64×64 accumulators. The loop steps by K=16, issuing 32 global load instructions and 32 HMMA.16816.F32 instructions. This register-tiled example deliberately exposes global-load latency. It is a comparison with the same kernel compiled by ptxas, without a cuBLAS or CUTLASS throughput claim.

- Six late LDG instructions and the middle 24 HMMA instructions are movable. The DAG links each movable load to consumers of that B fragment. The emitter keeps loads and HMMA in their respective phases, retaining the compiler's address calculations, loop control, initial waits and final drain. Each HMMA writes a disjoint group of four registers. The K recurrence is unchanged.
- The list scheduler breaks equal heights by original position, which recovers compiler order here. The transformer also scores reuse of each operand, a preference for the upper half-load within a pair and a decreasing priority by original group. It moves six loads and 18 HMMA instructions.
- Both schedulers split the last ten loads off scoreboard 5 onto two released scoreboards, six on 0 and four on 1. The first HMMA consuming each new group waits for it. The previous consumers of scoreboard 5 keep their waits. The first nine tail loads get two issue slots each. The first 28 independent HMMA instructions get a one-slot lower bound. The device may issue more slowly. Reuse flags follow the new operand order.
- `scoreboards` changes only the grouping and waits. `order` keeps the compiler's scoreboards and spacing and applies the transformer's order and reuse flags. `list` and `net` include both the scoreboard and spacing changes.

An independent FP32 matmul checks small integer inputs exactly. Random normal inputs must produce the same output bits as the compiler kernel. Each timed launch follows a write across three times the reported L2 size, outside the event interval. Five warmup rounds precede randomized paired rounds.

## DeepGEMM MegaMoE

Four expert-parallel ranks each hold 36 experts. Each token routes to the top eight of 144 random scores. Hidden size is 7,168 and intermediate size is 3,072. Inputs are quantized by DeepGEMM's pre-dispatch routine. The packed FP4 weights use random nibbles and constant scale factors. The fused call performs routing communication, expert computation with clamped SwiGLU and combination. Preparation, pre-dispatch, graph capture and JIT compilation are outside timing.

After eager warmup, the harness captures the real call on each rank. It clones the graph for each variant and replaces only the fused kernel function. This preserves the graph's kernel arguments and launch attributes. The `ptxas` graph retains the original function. The `reload` graph loads an unedited copy through the same driver path as the candidates. Each graph must reproduce the finite, nonzero eager output bit-for-bit on each rank. This is an equivalence check against DeepGEMM on synthetic inputs, without an independent reference for the MoE math.

The local DAGs cover seven pairs of TMA loads before barrier arrival and two groups of TMEM scale copies feeding ordered UTCQMMA instructions. The list scheduler preserves copy order. The transformer prioritizes the second independent transfer in each pair. Before reversing a TMA pair, the emitter adds the original first transfer's delay to its predecessor so the second descriptor is ready. In groups of three the last scale copy stays fixed. All UTCQMMA reductions, synchronization operations, scoreboards and branch targets stay in order.

| Pair of schedules | Shared warp policy |
| --- | --- |
| list-base, net-base | Allow a yield after the second transfer of each pair |
| list-alu, net-alu | Also allow yields on eligible FFMA, FMUL, FADD, FSEL and MUFU instructions |
| list-role, net-role | Apply the ALU rule and favor continued issue on eligible uniform instructions, overriding the pair yield for TMA and TMEM copies |
| alu-only | Apply only the arithmetic yield rule to the compiler image |

The arithmetic rule skips words with reuse hints or unusual stalls. The warp-selection hypothesis comes from the [DarkSharpness scheduling guide](https://github.com/DarkSharpness/sglang-skill/blob/b5944a56366df0b0fd7542ede06f522af344d43d/performance/guide/scheduling.md). The guide describes competition between continuously ready arithmetic warps and latency-sensitive producers. Timing measures the effect of edits here. Identifying which warp benefits would require a separate profile.

All ranks follow the same shuffled order. Each variant gets a lead-in replay and eight measured replays per event pair. The sample is the maximum elapsed time across ranks divided by eight. No cache flush is inserted between graphs. The CSV contains local absolute times in microseconds and ratios to the same round's baseline. The report converts the median of per-run median ratios to percent time saved and counts all paired ratios below one.

For the additional shape check use a separate checkout with the following settings. This command requires the same four GPUs and DeepGEMM setup.

```bash
SEEDS=401 SHAPES=256x512x4096,512x1024x8192,1024x2048x8192 \
    TOKENS=768,896,1152,1280 bash matrix/run.sh
```

## Register assignment and tiled GEMM search

Run in another clean checkout with a single GPU. The local and Slurm commands below are alternatives.

```bash
TASK=search bash matrix/run.sh
TASK=search IMAGE=/path/to/cuda-devel.sqsh sbatch --gpus-per-node=1 matrix/job.sh
```

**Physical register allocation.** The post-pass assigns colors to 32 aligned four-register accumulator groups and six two-register B fragments. Accumulators are live across the loop backedge until their last store. B fragments are live from the first defining load through the last consumer. All 38 intervals overlap on this kernel. The graph has 703 interference edges. Groups in R120–R131 stay fixed because those registers become address pairs in the store epilogue. The allocator processes the others by decreasing degree and first use, choosing the first disjoint aligned color from the group's existing pool. This changes physical numbers in HMMA operands and their associated stores. All accumulator slots already contain zero at loop entry. Both the compiler and transformer schedules are evaluated with and without coloring. This pass has no spill insertion or register count reduction.

**Layout.** The tiled kernel copies K=32 panels of both inputs into shared memory. For each group of eight row addresses of a warp's LDSM operation, the model enumerates four 32-bit words per lane and counts distinct words in each of 32 banks. It also checks the eight-lane copy groups. The physical index in units of 16 bytes is `(4 * row + col / 8) ^ ((row >> 1) & mask)`. The model checks the permutation and ranks masks 0 through 7 by worst read multiplicity, worst write multiplicity and then mask number. Masks 3 and 7 both reach one for reads and writes. The sweep uses 3 alongside the unpermuted control. This predicts conflicts for these mappings. Hardware conflict counters were not collected.

**Pipeline.** A single-stage iteration issues cp.async, waits, synchronizes, consumes the tile and synchronizes before overwriting it. With two stages, an initial copy primes the first buffer. Each iteration waits for the current group and synchronizes the CTA before issuing the next tile into the other buffer. That barrier also retires the previous iteration's shared reads. There is no speculative copy after the last tile. Every configuration is checked at K=32, 64 and 96 to exercise startup, drain and reuse.

**Selection.** Four cooperating warps arranged 2×2 use warp tiles with each side in {32, 64}. The search checks static shared-memory size and accumulator count before compilation, requires zero spill traffic from ptxas, and checks the emitted copy, shared load, tensor and barrier instructions. The timing harness runs all 16 kernels with identical inputs and randomized order. Seed 501 selects the minimum median paired ratio per shape. Seed 502 evaluates that fixed choice. The first tile in the CSV is the plain, single-stage 64×64 CTA. These are comparisons across CUDA implementations, separate from the same-binary scheduling tests.

**Post-pass on the tuned kernel.** The last experiment fixes the selected two-stage 64×64 CTA and mask 3, then compares ptxas against the list scheduler and transformer on that same image. Two LDSM producer groups feed eight HMMA operations. The first two reductions stay in place. The last reduction writes R28, so the schedule must retain all prior reads of its A fragment. The pass regenerates the first-use scoreboard waits and reuse hints. The sweep varies the minimum issue spacing of the middle five independent reductions. The eight-slot list schedule is byte-identical to ptxas, providing a duplicate control.

The warp policy sweep retains the compiler's issue spacing and varies yield hints in the same audited loop. Address keeps address-generation and uniform instructions eligible for continued issue. Copy, load and tensor allow yields after LDGSTS, LDSM and HMMA respectively. Lead combines address and copy, and spread also yields after LDSM. All skip words with reuse flags. Seed 503 chooses among the three spacings and six policies separately for list and transformer, then seed 504 evaluates each choice against the compiler binary. Tile selection is independent of this step.

Use `python3 matrix/report.py registers.csv` for the coloring results. The script `matrix/select_tiles.py` reads the two tile and two pipeline CSVs. To reproduce the earlier six-candidate spacing comparison separately, run `TASK=search SPACING_ONLY=1 bash matrix/run.sh` in another fresh checkout. The pipeline CSVs use the original `tile-32-32-2-3` image as the denominator.
