# SM107 scheduling results

Each number is GPU launch time divided by the conventional critical-path list scheduler's launch time. **Lower is better.** The columns follow the [variant definitions](README.md#scheduling-algorithm). Take the median paired ratio over 31 rounds, then the geometric mean across kernels and runs. The two launch shapes are one warp and 131,072 threads. The kernels are generated arithmetic loops compiled with CUDA 13.4 at -O3.

## Interpretation

On the 30 fresh kernels, the reuse-aware transformer reduced geometric mean GPU time by 1.84% for one warp and 2.08% for the large grid relative to the critical-path list scheduler. It beat that baseline on 23 of 30 kernels in each launch shape. Relative to the untouched compiler binary, its time was 2.55% higher for one warp and 0.55% lower on the large grid. The latter difference is small and specific to this workload.

The conventional implementation with the same priorities produced identical orders and issue slots on every tested window. The useful change was prioritizing reuse. For these kernels I would use the conventional implementation. The arithmetic model predicted 3,221 issue slots for the baseline and 3,227 for the reuse-aware transformer across 2,796 instructions, so modeled slots alone would have ranked them in the opposite order.

| CPU scheduler | Median time per fresh window |
|---|---:|
| Python critical-path list | 0.101 ms |
| Python list with the local priority | 0.253 ms |
| NumPy transformer with age and fanout | 3.473 ms |
| NumPy transformer with reuse | 10.730 ms |

These are medians across 40 scheduled windows on the CPU of the allocated machine. Each window uses five timed calls after one warm-up. The ratio of medians for the two implementations of the same reuse policy is 42.4. This compares these Python and NumPy implementations only. See [measurement scope](README.md#measurement) for exclusions.

All tested rewrites passed the bitwise GPU checks. In the development set, balanced8 alone saw about a 26% drop in large-grid time. Removing both balanced cases reduces that set's average large-grid time saving from 3.76% to 1.61%. Fresh cases come from the same synthetic generator, so these results do not establish a benefit on production kernels or other devices.

## Fresh dependency graphs

The scheduler rules were fixed before these runs. Seeds 431, 659 and 883 each produce ten new kernels. Two balanced controls use identical source at every seed and are excluded here. The first table combines each kernel family across the three graph seeds.

| Kernel | One warp, net | One warp, local | Large grid, net | Large grid, local |
|---|---:|---:|---:|---:|
| skew5 | 1.00411 | 0.98739 | 1.00463 | 0.98694 |
| skew8 | 0.97840 | 0.97440 | 0.97788 | 0.97425 |
| cross4 | 0.99828 | 1.00719 | 0.99566 | 0.99741 |
| cross6 | 0.98821 | 0.96878 | 0.98248 | 0.96278 |
| cross8 | 0.99412 | 0.95633 | 0.99241 | 0.95643 |
| cross12 | 0.99974 | 0.95131 | 1.00101 | 0.94929 |
| dense4 | 0.99270 | 0.99409 | 0.99514 | 0.99570 |
| dense6 | 1.00002 | 1.00003 | 0.99631 | 0.99310 |
| dense8 | 0.99809 | 0.99225 | 1.00146 | 0.99293 |
| dense12 | 1.00589 | 0.98629 | 1.00394 | 0.98447 |
| Geometric mean | 0.99592 | 0.98165 | 0.99506 | 0.97919 |

| Run | Launch | ptxas | list | net | local | control |
|---|---|---:|---:|---:|---:|---:|
| 431 | One warp | 0.95806 | 1.00000 | 0.99932 | 0.98510 | 1.00565 |
| 431 | Large grid | 0.98678 | 1.00000 | 0.99746 | 0.98196 | 1.00453 |
| 659 | One warp | 0.95820 | 1.00000 | 0.99435 | 0.97767 | 0.99791 |
| 659 | Large grid | 0.98378 | 1.00000 | 0.99475 | 0.97647 | 1.00093 |
| 883 | One warp | 0.95547 | 1.00000 | 0.99412 | 0.98218 | 0.99876 |
| 883 | Large grid | 0.98325 | 1.00000 | 0.99296 | 0.97913 | 0.99879 |
| All | One warp | 0.95724 | 1.00000 | 0.99592 | 0.98165 | 1.00077 |
| All | Large grid | 0.98460 | 1.00000 | 0.99506 | 0.97919 | 1.00142 |

## Development suite

The same 12 kernels ran with three input and timing seeds. Treat these as repeated measurements of one set of schedules. Each run rescheduled 1,117 of the 1,536 FFMA instructions across 16 windows. The model predicted 1,276 issue slots for list, 1,277 for net and 1,279 for local, excluding boundary gaps. Issue slots alone miss the effect of operand reuse.

| Kernel | One warp, net | One warp, local | Large grid, net | Large grid, local |
|---|---:|---:|---:|---:|
| balanced4 | 1.00005 | 1.00012 | 0.99984 | 0.99996 |
| balanced8 | 0.99998 | 0.74951 | 0.99980 | 0.74262 |
| skew5 | 1.01285 | 1.00010 | 1.01662 | 1.00245 |
| skew8 | 1.00576 | 0.95897 | 1.00253 | 0.95812 |
| cross4 | 0.99980 | 1.00560 | 0.99995 | 0.98975 |
| cross6 | 1.00634 | 0.98138 | 1.00503 | 0.97927 |
| cross8 | 1.01233 | 0.96286 | 1.01139 | 0.96209 |
| cross12 | 1.01156 | 0.95939 | 1.00722 | 0.95421 |
| dense4 | 0.99997 | 0.99273 | 0.99725 | 0.99653 |
| dense6 | 1.01521 | 1.01531 | 1.01665 | 1.01665 |
| dense8 | 0.99994 | 1.00003 | 0.99838 | 1.00096 |
| dense12 | 1.01222 | 0.98184 | 1.01246 | 0.98146 |
| Geometric mean | 1.00632 | 0.96457 | 1.00557 | 0.96244 |

| Run | Launch | ptxas | list | net | local | control |
|---|---|---:|---:|---:|---:|---:|
| 901 | One warp | 0.96096 | 1.00000 | 1.00633 | 0.96459 | 1.00139 |
| 901 | Large grid | 0.98196 | 1.00000 | 1.00564 | 0.96235 | 1.00072 |
| 902 | One warp | 0.96087 | 1.00000 | 1.00631 | 0.96456 | 1.00150 |
| 902 | Large grid | 0.98213 | 1.00000 | 1.00560 | 0.96251 | 1.00075 |
| 903 | One warp | 0.96098 | 1.00000 | 1.00631 | 0.96455 | 1.00144 |
| 903 | Large grid | 0.98200 | 1.00000 | 1.00548 | 0.96245 | 1.00094 |
| All | One warp | 0.96094 | 1.00000 | 1.00632 | 0.96457 | 1.00144 |
| All | Large grid | 0.98203 | 1.00000 | 1.00557 | 0.96244 | 1.00080 |

## Reuse hints disabled

Seed 904 keeps the same schedules but omits the regenerated hints in all four rewritten binaries. The original compiler binary is untouched. This single run also changes the input and launch-order seed.

| Run | Launch | ptxas | list | net | local | control |
|---|---|---:|---:|---:|---:|---:|
| 904 | One warp | 0.74678 | 1.00000 | 0.99893 | 1.00202 | 0.99981 |
| 904 | Large grid | 0.74676 | 1.00000 | 0.99859 | 1.00130 | 0.99969 |
| All | One warp | 0.74678 | 1.00000 | 0.99893 | 1.00202 | 0.99981 |
| All | Large grid | 0.74676 | 1.00000 | 0.99859 | 1.00130 | 0.99969 |
