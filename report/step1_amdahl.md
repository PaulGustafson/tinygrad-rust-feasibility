# codexv3 Milestone 0 — Step 1: cold-compile Amdahl profile

Pinned tinygrad `9433790` (2026-07-21). Device=CPU, gcc via shim, CACHELEVEL=0, fresh process per run.
Phase numbers are medians of 3 reps. No kernel execution — schedule + compile only.

## A. Cold-compile wall-clock decomposition (clean run, median of 3)

| workload | total | kernel-compile (gcc) | rewrite engine (all rules+traversal) | remaining | #kernels | uops(unique/calls) |
|---|--:|--:|--:|--:|--:|--:|
| synth | 590 ms | 223 ms (38%) | 366 ms (62%) | 2 ms (0.3%) | 5 | 20501/30049 |
| resnet | 12725 ms | 4143 ms (33%) | 8572 ms (67%) | 13 ms (0.1%) | 19 | 358169/622734 |
| transformer | 4936 ms | 3196 ms (65%) | 1759 ms (36%) | 6 ms (0.1%) | 37 | 81771/117784 |
| llama | 3951 ms | 1816 ms (46%) | 2126 ms (54%) | 10 ms (0.2%) | 52 | 99622/147202 |

Note: gcc is slower than tinygrad's default clang; the kernel-compile share is an *upper* bound.
With a faster compiler the rewrite-engine share rises correspondingly.

## B. Symbolic-simplification attribution (symbolic.py + divandmod.py rules)

From `TRACK_MATCH_STATS`, per-rule, attributed by rule source file. `fire_s` = time
executing successful symbolic rewrites (clean floor). `fire+nonfire` = fire plus all
failed-attempt / early-reject cost, i.e. the Python matcher cost a native matcher could attack.

| workload | sym fire_s | sym fire+nonfire | sym attempts | sym fires | floor % of total | ceiling % of total |
|---|--:|--:|--:|--:|--:|--:|
| synth | 25 ms | 166 ms | 24,459 | 652 | 4.2% | 28.1% |
| resnet | 550 ms | 2298 ms | 1,030,315 | 43,083 | 4.3% | 18.1% |
| transformer | 143 ms | 525 ms | 203,156 | 7,261 | 2.9% | 10.6% |
| llama | 110 ms | 450 ms | 205,304 | 6,894 | 2.8% | 11.4% |

(Ceiling %% uses an instrumented numerator over a clean denominator, so it over-states; treat as a loose upper bound.)

## C. Amdahl 'maximum possible total gain' table (the codexv3 deliverable)

Shares of clean cold-compile latency. 'Symbolic rewrite' = symbolic.py+divandmod.py (ceiling est).
'Other rewrites' = rewrite engine minus symbolic. 'Scheduling' folded into rewrites (all scheduling
is graph_rewrite here). Max gain = share (a perfect native port of that component drives it to ~0).

| workload | Symbolic rewrite | Other rewrites | Kernel compilation | Remaining | → max gain from *symbolic* |
|---|--:|--:|--:|--:|--:|
| synth | 28% | 34% | 38% | 0% | **≤28%** |
| resnet | 18% | 49% | 33% | 0% | **≤18%** |
| transformer | 11% | 25% | 65% | 0% | **≤11%** |
| llama | 11% | 42% | 46% | 0% | **≤11%** |

## D. Rule-surface size (step 2 headline)

| workload | rules present | rules fired | total attempts | total fires | attempts/fire | attempts/unique-uop |
|---|--:|--:|--:|--:|--:|--:|
| synth | 370 | 160 | 41,247 | 5,870 | 7.0 | 2.0 |
| resnet | 360 | 158 | 1,459,937 | 166,083 | 8.8 | 4.1 |
| transformer | 378 | 166 | 300,968 | 37,434 | 8.0 | 3.7 |
| llama | 382 | 176 | 323,203 | 41,973 | 7.7 | 3.2 |
