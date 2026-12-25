# DFlash2 fused selector on B300

When startup reports `DFlash2 fused selection enabled.`, use this experiment.
Use a single B300 for the merged head test and an idle eight-GPU node
for the TP8 selector. Both tests generate synthetic weights and inputs.

```sh
PYTHONPATH=$PWD/python python3 -u benchmark/k31_b300/draft_lab/bench_fused.py \
    --cases 1x8 4x8 8x6 16x6
PYTHONPATH=$PWD/python torchrun --standalone --nproc-per-node 8 \
    benchmark/k31_b300/draft_lab/bench_fused.py --tp8 --rounds 8
```

Each case is the active batch times the verification width. Width includes
the bonus position. The default batch/width pairs produce 7, 14, 28, 56,
48, 40, 80 and 120 rows. The graph reads a strided slice of draft hiddens,
then projects against a BF16 weight of shape [20736, 7168]. The 20480-row
vocabulary shard differs by rank. The 256-row selector projection is shared.

* Single-device mode exercises SGLang's `lmhead_gemm` and tests shallower
  stage rings in the same MMA or UMMA family. UMMA also tests a neighboring
  weight tile size. Pass `--wide` for more JIT variants.
* TP8 captures `FusedSelect.__call__` with the production multicast push plane.
  Each variant uses the full GEMM, K1 local top-32 selection and K2 cross-rank
  merge, lattice and path sampling. The `k1_cta2` variant changes only the
  local top-k launch bounds via the kernel's test hook.
* Replays change hidden inputs, anchor IDs, uniforms, temperatures and
  greedy flags. One replay includes tied rows. Require exact merged outputs
  against stock for every variant. TP8 also requires exact ordered candidates,
  sampled tokens and probability rows on every rank. Replays use supplied
  uniforms. The test excludes RNG generation, model weights and verification.
  The synthetic unary multiplier defaults to 1.0 and can be changed with
  `--multiplier`.
* Each round rotates the first variant and reports CUDA event time per graph
  replay, using the maximum rank time in TP8. Fixtures use approximately
  300 MiB locally and 450 MiB per rank in TP8, excluding graphs, JIT and
  allocator overhead. First use may require compilation for each launch
  configuration. Check measured changes against the full draft graph,
  natural acceptance, accuracy and matched serving before promotion.
