# SM107 validation

Positive percentages mean lower GPU time. For each seed and workload we took the median of 41 paired time ratios. Each cell is 100 × (1 − median of the three seed medians). Win counts pool all 123 within-round comparisons for the transformer against the original ptxas launch. Direct comparisons with the list scheduler and the unchanged reload use paired ratios too.

All variants passed the [correctness checks](README.md). The three validation seeds change inputs and trial order on the same single GPU or four-GPU group and instruction images. They do not measure variation across devices. Tuning included different load issue intervals, scoreboard splits, interleaving address increments with HMMA, operand priorities, and warp-yield choices. The fixed GEMM and MegaMoE ALU policies were selected before these validation runs. Shape-specific results include regressions.

## GEMM

| M × N × K | Scoreboards only | Order and reuse | List | Transformer | Transformer vs list | Transformer wins vs ptxas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 × 512 × 8192 | +4.78% | +0.06% | +4.77% | +4.82% | +0.01% | 123/123 |
| 512 × 2048 × 8192 | +5.05% | -0.01% | +5.04% | +5.00% | -0.03% | 123/123 |
| 1024 × 4096 × 4096 | -0.24% | -0.04% | -0.20% | -0.25% | -0.01% | 14/123 |
| 2048 × 2048 × 2048 | -0.30% | +0.03% | -0.30% | -0.32% | -0.03% | 21/123 |
| 4096 × 4096 × 4096 | +0.40% | +0.06% | +0.40% | +0.41% | 0.00% | 100/123 |

Both long-K cases improve by about 5%. Assigning the last ten loads to two available scoreboards lets the first HMMA group proceed without waiting for the entire load tail on scoreboard 5. The scoreboard-only control reproduces nearly all the improvement. Changing order and reuse alone has little effect. The two middle shapes run slightly slower. At 4096³ the paired median improves by about 0.4%, with much wider variation in individual rounds.

## DeepGEMM MegaMoE

The primary comparison uses the ALU yield policy on both schedulers. The reload control uses the original cubin through the replacement path.

| Tokens per GPU | Reload | List | Transformer | Transformer vs reload | Transformer vs list | Transformer wins vs ptxas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | +0.10% | -0.03% | +0.20% | +0.08% | +0.19% | 94/123 |
| 64 | -0.11% | +0.03% | -0.16% | -0.04% | -0.15% | 37/123 |
| 256 | +0.12% | +0.18% | +0.15% | +0.07% | -0.02% | 85/123 |
| 1024 | +0.03% | +3.77% | +4.08% | +4.02% | +0.39% | 123/123 |
| 4096 | -0.02% | -0.86% | -0.84% | -0.82% | +0.04% | 20/123 |

### Warp policy controls

All columns below use the original graph as baseline. Base uses the local copy schedule and the yield after each pair. ALU only leaves the copy groups untouched. Role adds the uniform issue preference to the ALU policy, overriding the yield on eligible copies.

| Tokens per GPU | List base | Transformer base | ALU only | List role | Transformer role | Transformer role wins vs ptxas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | -0.04% | +0.16% | +0.01% | +0.02% | +0.04% | 68/123 |
| 64 | 0.00% | -0.07% | -0.08% | -0.10% | -0.06% | 57/123 |
| 256 | -0.01% | +0.16% | 0.00% | +0.02% | +0.19% | 96/123 |
| 1024 | +0.05% | +0.34% | +3.72% | +3.77% | +4.38% | 123/123 |
| 4096 | -0.08% | +0.01% | -0.99% | -0.97% | -0.93% | 21/123 |

At 1,024 tokens per GPU the transformer with ALU yields wins all 123 pairs and saves 4.08% against ptxas. The arithmetic yield change alone saves 3.72%. The direct advantage over list with the same yield rule is 0.39% and includes the extra descriptor delay needed to reverse TMA pairs. Role saves 4.38% on this shape. Both policies cost time at 4,096 tokens. At smaller token counts, differences against the reload control are around a tenth of a percent or less.

The graph transformer is hand programmed. The main gains here are available to a conventional scheduler with the same control rules. A production dispatcher would need to select by shape and verify the exact compiler output.

## Transformer reductions by seed

| GEMM dimensions | 301 | 302 | 303 |
| --- | ---: | ---: | ---: |
| 256 × 512 × 8192 | +4.85% | +4.77% | +4.82% |
| 512 × 2048 × 8192 | +4.93% | +5.00% | +5.04% |
| 1024 × 4096 × 4096 | -0.20% | -0.31% | -0.25% |
| 2048 × 2048 × 2048 | -0.24% | -0.35% | -0.32% |
| 4096 × 4096 × 4096 | +0.45% | +0.41% | +0.39% |

| MegaMoE tokens per GPU | 301 | 302 | 303 |
| --- | ---: | ---: | ---: |
| 8 | +0.20% | +0.22% | +0.15% |
| 64 | -0.16% | -0.08% | -0.19% |
| 256 | +0.15% | +0.17% | +0.07% |
| 1024 | +4.08% | +4.16% | +3.98% |
| 4096 | -0.81% | -1.02% | -0.84% |

## Additional shapes

These shapes were kept out of policy selection. Each uses one new seed (401) and 41 paired rounds. The same GEMM and MegaMoE ALU policies are used unchanged.

| Workload | List vs ptxas | Transformer vs ptxas | Transformer vs list | Transformer wins vs ptxas |
| --- | ---: | ---: | ---: | ---: |
| 256 × 512 × 4096 | +5.42% | +5.43% | +0.02% | 41/41 |
| 512 × 1024 × 8192 | +4.85% | +4.78% | -0.01% | 41/41 |
| 1024 × 2048 × 8192 | +3.89% | +3.89% | 0.00% | 41/41 |
| 768 tokens per GPU | +1.54% | +1.52% | -0.03% | 40/41 |
| 896 tokens per GPU | -0.46% | -0.14% | +0.38% | 15/41 |
| 1152 tokens per GPU | +2.19% | +2.36% | +0.15% | 38/41 |
| 1280 tokens per GPU | +2.90% | +2.95% | +0.05% | 41/41 |

## Register allocation

Physical coloring changed 112 register assignments while keeping 214 allocated registers and zero spills. Each comparison uses 31 rounds on seed 107.

| M × N × K | Coloring vs ptxas | Coloring after scheduling vs scheduling alone |
| --- | ---: | ---: |
| 256 × 512 × 8192 | +0.03% | -0.01% |
| 512 × 2048 × 8192 | +0.05% | -0.01% |
| 1024 × 4096 × 4096 | -0.01% | -0.01% |
| 2048 × 2048 × 2048 | -0.16% | +0.03% |
| 4096 × 4096 × 4096 | 0.00% | +0.06% |

## Shared-memory layout, software pipeline and tile search

All 16 configurations passed the output checks, including K=32, 64 and 96. Each of the five shapes used 31 tuning rounds (seed 501) and 31 rounds on fresh inputs (seed 502). The table gives time saved on the second seed. The reference implementation uses a 64×64 CTA, one stage and no swizzle. Layout and stage comparisons hold the other settings at their selected values. The percentages do not add.

| M × N × K | Selected CTA | Stages | Mask | vs reference | Swizzled vs plain | Double vs single buffer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 × 512 × 8192 | 64 × 64 | 2 | 3 | +33.39% | +10.66% | +20.78% |
| 512 × 2048 × 8192 | 64 × 64 | 2 | 3 | +37.73% | +14.84% | +21.15% |
| 1024 × 4096 × 4096 | 64 × 64 | 2 | 3 | +61.50% | +59.09% | +22.13% |
| 2048 × 2048 × 2048 | 64 × 64 | 2 | 3 | +58.48% | +56.11% | +18.28% |
| 4096 × 4096 × 4096 | 64 × 64 | 2 | 3 | +64.11% | +62.61% | +12.56% |

## Scheduling the two-stage kernel

These percentages use the tuned 64×64 CTA kernel compiled by ptxas as baseline, with 31 paired trials on seed 503. This first run includes only six candidates. The column numbers are encoded issue intervals. The list-8 column reloads identical code. Its difference from zero indicates measurement variation.

| M × N × K | List 8 | Net 8 | List 4 | Net 4 | List 1 | Net 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 × 512 × 8192 | +0.32% | -0.03% | -0.11% | -0.08% | -0.05% | 0.00% |
| 512 × 2048 × 8192 | +0.08% | +0.08% | -0.03% | +0.11% | 0.00% | +0.28% |
| 1024 × 4096 × 4096 | +0.05% | 0.00% | +0.15% | 0.00% | -0.05% | +0.05% |
| 2048 × 2048 × 2048 | 0.00% | -0.17% | +0.09% | 0.00% | +0.09% | +0.09% |
| 4096 × 4096 × 4096 | +0.10% | 0.00% | 0.00% | -0.01% | +0.11% | -0.18% |

The tuned CTA shape stayed at 64×64 throughout. Its gains came from the swizzle and overlap. Register coloring alone had no consistent effect. The SASS spacing sweep on this two-stage kernel produced changes of comparable size to the identical-code control.

### Additional warp policies on the tuned kernel

This separate run compares three spacing choices and six warp-yield policies at the original spacing. The table reports the best median policy by shape on seed 503, then evaluates that fixed choice on seed 504 (31 rounds per seed). The identical-code control is List 8.

| M × N × K | List choice | List vs ptxas | Net choice | Net vs ptxas | Net vs selected list | Control vs ptxas |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| 256 × 512 × 8192 | 4 | -0.21% | load | -0.29% | +0.08% | -0.29% |
| 512 × 2048 × 8192 | spread | -0.03% | tensor | -0.25% | 0.00% | -0.25% |
| 1024 × 4096 × 4096 | address | +0.53% | lead | +0.29% | -0.10% | -0.05% |
| 2048 × 2048 × 2048 | lead | +1.83% | lead | +1.23% | 0.00% | -0.88% |
| 4096 × 4096 × 4096 | address | +1.72% | lead | +1.72% | -0.10% | +0.28% |

The transformer with the lead policy won 28/31 pairs at 2048³ and 27/31 at 4096³. The list scheduler was competitive on both. Gains at these shapes merit retesting on other devices. On the first two shapes the chosen transformer policy and the duplicate control have the same rounded time change against ptxas. These figures isolate scheduling after the layout and pipeline changes and use a different baseline from the tile sweep.
