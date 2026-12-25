# DFlash auxiliary projection

The synthetic Kimi DFlash2 BF16 context projection has 7,168 rows and 43,008
input features. A TP8 split computes 896 output features per rank. Run
from the repo root with a single assigned B300 for the local test and an
idle node for TP8.

```sh
python3 benchmark/k31_b300/draft_lab/bench_aux.py --cpu
python3 -u benchmark/k31_b300/draft_lab/bench_aux.py --rows 8 32 48 56 96 144
PYTHONPATH=$PWD/python torchrun --standalone --nproc-per-node 8 \
    benchmark/k31_b300/draft_lab/bench_aux.py --tp8 --rows 8 32 48 56 96 144 \
    --prefill-rows 512 1024 4096 8192 16384 --iters 4
```

CPU smoke uses reduced shapes. One GPU measures only BF16 linear layers
with static graph replays. It compares the replicated output to the
concatenation of all eight local projections outside the timing interval.
The TP8 benchmark uses the production DFlash methods
`_resolve_fc_tp_columns`, `project_target_hidden` and `_gather_fc_columns`
with synthetic BF16 weights, unit RMSNorm weights and configurable
`--eps`. Three rotating matrices occupy about 1.72 GiB per device before
inputs, outputs, graph pools, workspace and CUDA context. The rotation
reduces reuse of a single 73.5 MiB shard that might otherwise remain in L2.

* `--rows` counts all target verification rows, including the bonus. The
  replicated arm stages the wide hidden tensor then runs projection and
  RMSNorm inside a CUDA graph. The split arm projects eagerly, gathers and
  normalizes on the main stream then stages the narrower hidden tensor.
  This follows the decode staging in `_append_target_hidden_decode`.
* `--prefill-rows` tests eager projection and normalization on both arms
  without graph staging.
* Both arms receive identical synthetic inputs on all ranks. The sparse
  all-reduce fallback uses an NCCL process group. The multicast arm uses
  SGLang's actual symmetric gather through 512 rows. Supply `--nccl-only`
  when multicast is unavailable. Production all-reduce dispatch can differ.
* The transport must equal an independent NCCL concatenation on every rank.
  Rank zero reports the changed fraction, maximum absolute error and relative
  L2 distance for the full and sharded projections before and after RMSNorm.
  Timings rotate first position and report maximum rank times per round.
  No downstream KV append, scheduling, acceptance or accuracy is measured.

For serving, set `SGLANG_OPT_DFLASH_TP_AUX_FC=1` before model construction.
Check each rank's `DFLASH aux fc split across TP` message. The split requires
an unquantized FC, hidden size divisible by TP and no attention DP or
prefill CP. Decode context parallelism is a separate setting. Multicast
requires the TP workspace, its multicast mapping and sufficient push space.
Check real dispatch, natural acceptance and accuracy before qualification.
