# Result tables

Generated from the unchanged per-arm reports by build_results.py.

## Fixed final checkpoint: step 500

| Arm | K / writer / reader | Step-500 test accuracy | Mean backbone calls | Mean tokens | Unfinished |
| --- | --- | --- | --- | --- | --- |
| A | 1 / standard / expanded | 85.90% | 145.41 | 144.42 | 0.61% |
| B | 2 / independent / compressed | 53.83% | 92.59 | 183.75 | 1.29% |
| C | 2 / serial / expanded | 68.23% | 82.41 | 163.38 | 0.30% |
| D | 2 / serial / compressed | 49.43% | 71.06 | 140.68 | 0.99% |
| E | 4 / serial / expanded | 12.59% | 41.61 | 164.23 | 10.84% |
| F | 4 / serial / compressed | 7.88% | 94.07 | 374.75 | 19.11% |
| G | 4 / independent / compressed | 7.73% | 64.80 | 257.59 | 17.74% |
| B-SCR | 2 / independent / compressed | 36.62% | 70.22 | 138.86 | 0.83% |
| G-SCR | 4 / independent / compressed | 2.88% | 3.94 | 13.69 | 0.00% |

## Checkpoint selected on the 200-question dev set

Highest dev accuracy; ties keep the earliest checkpoint. Test accuracy is never used for selection. G-SCR step 0 is the SFT initialization.

| Arm | Selected step | Dev accuracy | Test accuracy | Mean backbone calls | Mean tokens |
| --- | --- | --- | --- | --- | --- |
| A | 300 | 93.00% | 84.38% | 137.79 | 136.79 |
| B | 350 | 58.50% | 51.86% | 72.59 | 143.79 |
| C | 500 | 75.50% | 68.23% | 82.41 | 163.38 |
| D | 250 | 59.00% | 49.81% | 61.77 | 122.11 |
| E | 450 | 17.50% | 13.87% | 56.50 | 224.06 |
| F | 450 | 16.50% | 11.37% | 6.37 | 23.26 |
| G | 350 | 11.00% | 9.55% | 3.07 | 10.03 |
| B-SCR | 250 | 42.00% | 33.28% | 54.57 | 107.62 |
| G-SCR | 0 | 5.50% | 2.43% | 59.26 | 234.84 |

## Recombination signal across the complete run

| Arm | Sampling steps | Optimizer updates | Pair attempts | Both parents correct | All three correct | Triples / attempts | Triples / correct parent pairs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B-SCR | 500 | 500 | 64000 | 13688 | 11967 | 18.698% | 87.43% |
| G-SCR | 500 | 143 | 64000 | 546 | 410 | 0.641% | 75.09% |

Conditional child success is measured on on-policy successful-parent pairs, not an independent held-out crossover benchmark. No successful-parent pair means an undefined conditional rate, not zero failure.
