# Supplementary material for the author response (ICASSP 2027, paper 15851)

All experiments below were run during the response period to answer the reviewers' questions.
Training protocol for every model: 1000 epochs × 1000 batches × 128 words, all-zero-codeword training,
test with ≥100 frame errors and ≥10⁵ words per SNR point. Metric: −ln BER (higher is better);
the best value per code and SNR is in **bold**. Every number is also in
[`rebuttal_results_all.csv`](rebuttal_results_all.csv) together with the run it comes from.

| Reviewer point | Section |
|---|---|
| Comparison with the original ECCT and EfficientMPT-style decoders (9F30, 8977) | [1](#1-baselines) |
| Early exit: what is guaranteed and what changes (9F30, 8977) | [2](#2-paired-evaluation-of-early-exit) |
| Wall-clock latency, FLOPs, cost of the syndrome check (9F30, 8977) | [3](#3-measured-speed-and-flops) |
| Ablations: weight tying, re-injection, gate, deep supervision (9F30) | [4](#4-ablations) |
| Eq. (4), dimensions, parameter counts, initial state (8977) | [5](#5-clarifications) |

## 1. Baselines

The original ECCT was trained with the authors' code ([yoniLc/ECCT](https://github.com/yoniLc/ECCT), `Main.py`, no changes)
under our protocol. The EEC N=6, T=1 decoder is an EfficientMPT-style decoder built from the same
EEC block as R-EEC, with six untied blocks and no recurrence, so it isolates the effect of recurrence.
Published CrossMPT/EfficientMPT results use d=128 (about 1.09M parameters, ~30× our models) and are
therefore not comparable at our size.

**Polar(64,32)**

| Decoder | Params | 4 dB | 5 dB | 6 dB |
|---|---|---|---|---|
| ECCT N=2 (original code) | 34.8k | 4.05 | 5.15 | 6.62 |
| ECCT N=6 (original code) | 85.7k | 5.20 | 6.92 | 9.12 |
| EEC N=6, T=1 (non-recurrent, untied) | 150.1k | **5.61** | **7.60** | **10.26** |
| R-ECCT N=2, T=5 (ours) | 38.0k | 5.43 | 7.25 | 9.70 |
| R-EEC N=1, T=6 (ours, seed 42) | 33.0k | 5.47 | 7.35 | 9.63 |
| R-EEC N=1, T=6 (ours, mean of 3 further seeds) | 33.0k | 5.46 | 7.32 | 9.77 |

**BCH(63,51)**

| Decoder | Params | 4 dB | 5 dB | 6 dB |
|---|---|---|---|---|
| ECCT N=2 (original code) | 32.8k | 4.52 | 5.93 | 7.90 |
| ECCT N=6 (original code) | 83.6k | 5.12 | 7.02 | 9.81 |
| EEC N=6, T=1 (non-recurrent, untied) | 149.4k | 5.15 | 7.09 | 9.78 |
| R-ECCT N=2, T=5 (ours) | 35.9k | **5.20** | **7.13** | **10.00** |
| R-EEC N=1, T=6 (ours) | 32.3k | 5.17 | 7.07 | 9.83 |

**Polar(128,64)**

| Decoder | Params | 4 dB | 5 dB | 6 dB |
|---|---|---|---|---|
| ECCT N=2 (original code) | 56.4k | 3.55 | 4.63 | 6.11 |
| ECCT N=6 (original code) | 107.2k | 4.65 | 6.54 | 8.92 |
| EEC N=6, T=1 (non-recurrent, untied) | 153.2k | 4.99 | 7.16 | 9.93 |
| R-ECCT N=2, T=5 (ours, 1000-epoch run) | 59.6k | **5.03** | **7.21** | **10.02** |
| R-EEC N=1, T=6 (ours) | 36.1k | 4.83 | 6.82 | 9.40 |

Our recurrent ECCT outperforms the original six-layer ECCT on all three codes with fewer parameters.
R-EEC matches the non-recurrent EEC stack on BCH(63,51) with 22% of its parameters, and R-ECCT exceeds
it on Polar(128,64) with 39% of its parameters.

## 2. Paired evaluation of early exit

Same trained weights, same received words; both the full-budget decision (all T iterations) and the
early-exit decision (stop at the first iteration whose hard decision has a zero syndrome) are recorded
for every word. *Undetected*: exit on a valid but wrong codeword. *Lost by exit*: early exit is wrong
while the full budget is right. *Rescued*: early exit is right while the full budget is wrong.
*FLOP reduction*: full-budget FLOPs / expected early-exit FLOPs per word. Hardware: one A100-40GB.
These runs use a fresh test set, independent of the training-time test in Section 1.

Over 30 operating points, early exit increased the frame error rate at 0 of them; undetected
errors are at most 2.8% of the full-budget frame errors; a correctly decoded word is lost
at 4 of 30 points, at a rate of 1e-5 per word; and early exit rescues more words than it loses at every point.

| Code | Decoder | Seed | dB | −ln BER full | −ln BER exit | FER full | FER exit | Avg. iters | Disagree % | Undetected / word | Lost by exit / word | Rescued by exit / word | FLOP reduction |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BCH(63,51) | R-ECCT N=2,T=5 | 42 | 4.0 | 5.2 | 5.2 | 1.067e-01 | 1.062e-01 | 1.71 | 0.061 | 2.75e-03 | 0.00e+00 | 5.28e-04 | 2.92× |
| BCH(63,51) | R-ECCT N=2,T=5 | 42 | 5.0 | 7.16 | 7.16 | 1.690e-02 | 1.670e-02 | 1.16 | 0.023 | 3.19e-04 | 9.96e-06 | 2.09e-04 | 4.3× |
| BCH(63,51) | R-ECCT N=2,T=5 | 42 | 6.0 | 10.0 | 10.0 | 1.196e-03 | 1.176e-03 | 1.02 | 0.002 | 0.00e+00 | 0.00e+00 | 1.99e-05 | 4.9× |
| BCH(63,51) | R-EEC N=1,T=6 | 42 | 4.0 | 5.16 | 5.16 | 1.124e-01 | 1.116e-01 | 1.93 | 0.098 | 3.15e-03 | 9.96e-06 | 7.77e-04 | 3.1× |
| BCH(63,51) | R-EEC N=1,T=6 | 42 | 5.0 | 7.07 | 7.08 | 1.840e-02 | 1.821e-02 | 1.23 | 0.021 | 4.38e-04 | 0.00e+00 | 1.89e-04 | 4.87× |
| BCH(63,51) | R-EEC N=1,T=6 | 42 | 6.0 | 9.73 | 9.74 | 1.415e-03 | 1.385e-03 | 1.03 | 0.003 | 3.99e-05 | 0.00e+00 | 2.99e-05 | 5.81× |
| BCH(63,51) | R-EEC + soft feedback | 42 | 4.0 | 5.0 | 5.01 | 1.351e-01 | 1.329e-01 | 2.05 | 0.266 | 2.91e-03 | 9.96e-06 | 2.24e-03 | 2.92× |
| BCH(63,51) | R-EEC + soft feedback | 42 | 5.0 | 6.79 | 6.8 | 2.524e-02 | 2.465e-02 | 1.29 | 0.076 | 5.68e-04 | 0.00e+00 | 5.88e-04 | 4.64× |
| BCH(63,51) | R-EEC + soft feedback | 42 | 6.0 | 9.33 | 9.36 | 2.172e-03 | 2.053e-03 | 1.05 | 0.013 | 5.98e-05 | 0.00e+00 | 1.20e-04 | 5.71× |
| Polar(128,64) | R-EEC N=1,T=6 | 42 | 4.0 | 4.81 | 4.82 | 2.819e-01 | 2.651e-01 | 4.01 | 1.686 | 4.98e-05 | 0.00e+00 | 1.68e-02 | 1.5× |
| Polar(128,64) | R-EEC N=1,T=6 | 42 | 5.0 | 6.76 | 6.83 | 6.807e-02 | 5.909e-02 | 2.56 | 0.9 | 9.96e-06 | 0.00e+00 | 8.98e-03 | 2.34× |
| Polar(128,64) | R-EEC N=1,T=6 | 42 | 6.0 | 9.2 | 9.41 | 8.650e-03 | 6.457e-03 | 1.58 | 0.219 | 0.00e+00 | 0.00e+00 | 2.19e-03 | 3.79× |
| Polar(128,64) | R-EEC + soft feedback | 42 | 4.0 | 4.35 | 4.36 | 3.026e-01 | 2.967e-01 | 4.31 | 0.587 | 6.98e-05 | 0.00e+00 | 5.86e-03 | 1.39× |
| Polar(128,64) | R-EEC + soft feedback | 42 | 5.0 | 6.08 | 6.1 | 7.663e-02 | 7.341e-02 | 2.93 | 0.322 | 9.96e-06 | 0.00e+00 | 3.22e-03 | 2.05× |
| Polar(128,64) | R-EEC + soft feedback | 42 | 6.0 | 8.26 | 8.33 | 1.188e-02 | 1.033e-02 | 1.85 | 0.154 | 0.00e+00 | 0.00e+00 | 1.54e-03 | 3.25× |
| Polar(64,32) | R-EEC N=1,T=6 | 1 | 4.0 | 5.47 | 5.49 | 8.203e-02 | 7.840e-02 | 2.4 | 0.375 | 7.87e-04 | 0.00e+00 | 3.63e-03 | 2.5× |
| Polar(64,32) | R-EEC N=1,T=6 | 1 | 5.0 | 7.31 | 7.33 | 1.460e-02 | 1.361e-02 | 1.56 | 0.102 | 1.79e-04 | 0.00e+00 | 9.87e-04 | 3.85× |
| Polar(64,32) | R-EEC N=1,T=6 | 1 | 6.0 | 9.6 | 9.66 | 1.445e-03 | 1.285e-03 | 1.16 | 0.016 | 1.99e-05 | 0.00e+00 | 1.59e-04 | 5.17× |
| Polar(64,32) | R-EEC N=1,T=6 | 2 | 4.0 | 5.45 | 5.46 | 8.631e-02 | 8.261e-02 | 2.42 | 0.384 | 7.57e-04 | 0.00e+00 | 3.70e-03 | 2.48× |
| Polar(64,32) | R-EEC N=1,T=6 | 2 | 5.0 | 7.29 | 7.32 | 1.601e-02 | 1.477e-02 | 1.57 | 0.128 | 1.59e-04 | 0.00e+00 | 1.25e-03 | 3.83× |
| Polar(64,32) | R-EEC N=1,T=6 | 2 | 6.0 | 9.61 | 9.65 | 1.704e-03 | 1.555e-03 | 1.16 | 0.015 | 9.96e-06 | 0.00e+00 | 1.49e-04 | 5.16× |
| Polar(64,32) | R-EEC N=1,T=6 | 3 | 4.0 | 5.42 | 5.44 | 8.865e-02 | 8.479e-02 | 2.42 | 0.397 | 5.78e-04 | 0.00e+00 | 3.86e-03 | 2.48× |
| Polar(64,32) | R-EEC N=1,T=6 | 3 | 5.0 | 7.24 | 7.27 | 1.604e-02 | 1.493e-02 | 1.56 | 0.113 | 1.30e-04 | 0.00e+00 | 1.12e-03 | 3.85× |
| Polar(64,32) | R-EEC N=1,T=6 | 3 | 6.0 | 9.54 | 9.59 | 1.764e-03 | 1.495e-03 | 1.16 | 0.029 | 1.99e-05 | 9.96e-06 | 2.79e-04 | 5.17× |
| Polar(64,32) | R-EEC + soft feedback | 3 | 4.0 | 4.98 | 5.0 | 1.249e-01 | 1.194e-01 | 2.81 | 0.563 | 5.48e-04 | 0.00e+00 | 5.55e-03 | 2.13× |
| Polar(64,32) | R-EEC + soft feedback | 3 | 5.0 | 6.59 | 6.62 | 3.013e-02 | 2.797e-02 | 1.85 | 0.221 | 1.89e-04 | 0.00e+00 | 2.16e-03 | 3.24× |
| Polar(64,32) | R-EEC + soft feedback | 3 | 6.0 | 8.64 | 8.71 | 4.604e-03 | 3.996e-03 | 1.31 | 0.062 | 3.99e-05 | 0.00e+00 | 6.08e-04 | 4.59× |
| Polar(64,32) | R-EEC + soft feedback | 1 | 4.0 | 4.76 | 4.77 | 1.535e-01 | 1.481e-01 | 2.96 | 0.557 | 6.08e-04 | 0.00e+00 | 5.40e-03 | 2.03× |
| Polar(64,32) | R-EEC + soft feedback | 1 | 5.0 | 6.26 | 6.29 | 4.180e-02 | 3.913e-02 | 1.94 | 0.269 | 1.89e-04 | 0.00e+00 | 2.67e-03 | 3.09× |
| Polar(64,32) | R-EEC + soft feedback | 1 | 6.0 | 8.13 | 8.18 | 7.484e-03 | 6.756e-03 | 1.33 | 0.073 | 9.96e-06 | 0.00e+00 | 7.27e-04 | 4.5× |

## 3. Measured speed and FLOPs

Wall-clock time per batch (median of 20 timed runs after 3 warm-ups, one A100-40GB), as speedup over
the full budget, *without compaction / with compaction*. With batch compaction, words that pass the
syndrome check leave the active batch at every iteration. Without it, a batch runs until its slowest word
exits, so the speedup stays near 1×.

| Code | Decoder | Seed | dB | Avg. iters | batch 256 | batch 1024 | batch 8192 | batch 32768 | ms/batch @32768: full → exit |
|---|---|---|---|---|---|---|---|---|---|
| BCH(63,51) | R-ECCT N=2,T=5 | 42 | 4.0 | 1.73 | 0.86× / 1.14× | 0.96× / 2.28× | 0.99× / 2.83× | 1.0× / 2.89× | 1424.176 → 492.683 |
| BCH(63,51) | R-ECCT N=2,T=5 | 42 | 5.0 | 1.18 | 0.86× / 1.15× | 0.96× / 2.59× | 1.0× / 4.1× | 1.0× / 4.24× | 1424.106 → 336.1 |
| BCH(63,51) | R-ECCT N=2,T=5 | 42 | 6.0 | 1.01 | 1.43× / 1.87× | 0.96× / 2.62× | 0.99× / 4.47× | 1.0× / 4.81× | 1424.454 → 296.439 |
| BCH(63,51) | R-EEC N=1,T=6 | 42 | 4.0 | 1.96 | 0.8× / 0.68× | 0.83× / 1.07× | 0.98× / 2.73× | 0.99× / 2.99× | 409.332 → 137.037 |
| BCH(63,51) | R-EEC N=1,T=6 | 42 | 5.0 | 1.26 | 0.8× / 0.69× | 0.83× / 1.07× | 0.98× / 3.6× | 0.99× / 4.57× | 409.223 → 89.494 |
| BCH(63,51) | R-EEC N=1,T=6 | 42 | 6.0 | 1.03 | 1.59× / 1.46× | 0.83× / 1.1× | 0.98× / 3.68× | 0.99× / 5.14× | 409.225 → 79.68 |
| BCH(63,51) | R-EEC + soft feedback | 42 | 4.0 | 2.07 | 0.82× / 0.7× | 0.81× / 1.02× | 0.98× / 2.56× | 0.99× / 2.81× | 411.118 → 146.08 |
| BCH(63,51) | R-EEC + soft feedback | 42 | 5.0 | 1.3 | 0.82× / 0.71× | 0.81× / 1.02× | 0.98× / 3.48× | 0.99× / 4.37× | 411.078 → 94.145 |
| BCH(63,51) | R-EEC + soft feedback | 42 | 6.0 | 1.05 | 1.24× / 1.12× | 0.97× / 1.28× | 0.98× / 3.63× | 0.99× / 5.07× | 410.961 → 81.11 |
| Polar(128,64) | R-EEC N=1,T=6 | 42 | 4.0 | 3.93 | 0.75× / 0.76× | 0.94× / 1.28× | 0.99× / 1.44× | 1.0× / 1.48× | 1050.901 → 708.694 |
| Polar(128,64) | R-EEC N=1,T=6 | 42 | 5.0 | 2.49 | 0.75× / 0.77× | 0.94× / 1.66× | 0.99× / 2.24× | 1.0× / 2.32× | 1050.749 → 453.296 |
| Polar(128,64) | R-EEC N=1,T=6 | 42 | 6.0 | 1.51 | 0.75× / 0.77× | 0.94× / 1.95× | 0.99× / 3.48× | 1.0× / 3.72× | 1050.812 → 282.101 |
| Polar(128,64) | R-EEC + soft feedback | 42 | 4.0 | 4.29 | 0.74× / 0.73× | 0.93× / 1.19× | 0.99× / 1.35× | 1.0× / 1.38× | 1062.35 → 767.622 |
| Polar(128,64) | R-EEC + soft feedback | 42 | 5.0 | 2.82 | 0.75× / 0.76× | 0.94× / 1.52× | 0.99× / 1.96× | 1.0× / 2.03× | 1062.11 → 522.318 |
| Polar(128,64) | R-EEC + soft feedback | 42 | 6.0 | 1.76 | 0.74× / 0.76× | 0.93× / 1.85× | 0.99× / 3.04× | 1.0× / 3.22× | 1061.818 → 329.869 |
| Polar(64,32) | R-EEC N=1,T=6 | 1 | 4.0 | 2.43 | 0.81× / 0.7× | 0.87× / 1.19× | 0.98× / 2.34× | 0.99× / 2.43× | 522.411 → 215.314 |
| Polar(64,32) | R-EEC N=1,T=6 | 1 | 5.0 | 1.48 | 0.8× / 0.69× | 0.87× / 1.22× | 0.98× / 3.29× | 0.99× / 3.71× | 522.386 → 140.814 |
| Polar(64,32) | R-EEC N=1,T=6 | 1 | 6.0 | 1.14 | 0.8× / 0.71× | 0.86× / 1.22× | 0.98× / 3.92× | 0.99× / 4.83× | 522.291 → 108.125 |
| Polar(64,32) | R-EEC N=1,T=6 | 2 | 4.0 | 2.48 | 0.81× / 0.68× | 0.87× / 1.19× | 0.98× / 2.32× | 0.99× / 2.41× | 522.516 → 216.397 |
| Polar(64,32) | R-EEC N=1,T=6 | 2 | 5.0 | 1.5 | 0.8× / 0.69× | 0.87× / 1.22× | 0.98× / 3.3× | 0.99× / 3.68× | 522.486 → 141.883 |
| Polar(64,32) | R-EEC N=1,T=6 | 2 | 6.0 | 1.16 | 0.8× / 0.7× | 0.87× / 1.23× | 0.98× / 3.88× | 0.99× / 4.82× | 522.442 → 108.331 |
| Polar(64,32) | R-EEC N=1,T=6 | 3 | 4.0 | 2.5 | 0.81× / 0.7× | 0.87× / 1.2× | 0.98× / 2.32× | 0.99× / 2.41× | 522.454 → 216.666 |
| Polar(64,32) | R-EEC N=1,T=6 | 3 | 5.0 | 1.5 | 0.8× / 0.69× | 0.87× / 1.24× | 0.98× / 3.3× | 0.99× / 3.71× | 522.43 → 140.91 |
| Polar(64,32) | R-EEC N=1,T=6 | 3 | 6.0 | 1.15 | 0.8× / 0.7× | 0.87× / 1.25× | 0.98× / 3.94× | 0.99× / 4.84× | 522.419 → 108.003 |
| Polar(64,32) | R-EEC + soft feedback | 3 | 4.0 | 2.85 | 0.86× / 0.69× | 0.9× / 1.17× | 0.98× / 2.01× | 0.99× / 2.09× | 526.197 → 252.209 |
| Polar(64,32) | R-EEC + soft feedback | 3 | 5.0 | 1.8 | 0.82× / 0.71× | 0.9× / 1.22× | 0.98× / 2.88× | 0.99× / 3.14× | 526.061 → 167.546 |
| Polar(64,32) | R-EEC + soft feedback | 3 | 6.0 | 1.33 | 0.82× / 0.71× | 0.9× / 1.24× | 0.98× / 3.61× | 0.99× / 4.36× | 526.083 → 120.732 |
| Polar(64,32) | R-EEC + soft feedback | 1 | 4.0 | 2.98 | 0.78× / 0.7× | 0.9× / 1.15× | 0.98× / 1.91× | 0.99× / 1.99× | 526.15 → 265.045 |
| Polar(64,32) | R-EEC + soft feedback | 1 | 5.0 | 1.89 | 0.81× / 0.71× | 0.9× / 1.22× | 0.98× / 2.79× | 0.99× / 3.0× | 526.053 → 175.061 |
| Polar(64,32) | R-EEC + soft feedback | 1 | 6.0 | 1.32 | 0.82× / 0.71× | 0.9× / 1.24× | 0.98× / 3.59× | 0.99× / 4.29× | 526.245 → 122.661 |

The gain is a throughput gain: it approaches the iteration-count bound (T / avg. iters) for large
batches, while for batches of a few hundred words the per-iteration bookkeeping outweighs the saving.

Per-iteration multiply–accumulate breakdown for R-EEC on Polar(64,32), d=32:

| Module (per iteration, per word) | Share of MACs |
|---|---|
| Tied EEC pair-block | 77.84% |
| Gated merge | 20.09% |
| Readout | 1.81% |
| Syndrome check (H x̂) | 0.04% |

The syndrome check costs nnz(H) XORs per iteration, against O(n·d²) for the block; it is 0.015% of the
per-iteration MACs for BCH(63,51).

## 4. Ablations

R-EEC N=1, T=6 on Polar(64,32).

| R-EEC N=1, T=6 variant | Params | 4 dB | 5 dB | 6 dB |
|---|---|---|---|---|
| Proposed: gated re-injection + deep supervision (mean of 3 seeds) | 33.0k | 5.46 | 7.32 | **9.77** |
| Plain weight tying (evidence injected only at t=1) | 33.0k | **5.48** | **7.33** | 9.75 |
| Ungated re-injection | 33.0k | 5.40 | 7.24 | 9.53 |
| No deep supervision (loss on final iterate only) | 33.0k | 5.47 | 7.32 | 9.75 |

Plain weight tying matches the proposed model, so the improvement comes from iterating one weight-tied
transformer block. Re-injecting the evidence without the gate costs 0.24 at 6 dB. Deep supervision does
not change the final-iterate BER; its purpose is to train the intermediate iterates as decisions, which
is what early exit relies on (the paired early-exit evaluation of this variant will be added here).

## 5. Clarifications

* **Eq. (4).** The implementation computes D_v⁻¹Hᵀ (each node averages over its neighbours), with
  D_c ∈ ℝ^((n−k)×(n−k)) and D_v ∈ ℝ^(n×n); the order of factors in the equation will be corrected.
* **Eq. (2) dimensions.** K^i ∈ ℝ^(L_src×d/h); P = H̃ᵀ ∈ ℝ^(n×(n−k)) for the syndrome→magnitude update
  (L_src = n−k) and P = H̃ ∈ ℝ^((n−k)×n) for magnitude→syndrome (L_src = n), so K_P always has the
  length of the target stream.
* **Parameter counts.** The "ECCT N, T=1" rows of the paper are our architecture run once and include the
  merge and the learned initial state (3.2k parameters at d=32). The original gate-free ECCT counts are in Section 1.
* **Initial state.** s* is zero-initialized and trained; at T=1 it acts as a learned, evidence-gated offset.
* **Prior work.** The recurrent neural BP decoders of Nachmani et al. (Allerton 2016; IEEE JSTSP 2018)
  share weights across iterations and use a multi-iteration loss; they will be credited explicitly.

## Reproducing

See the [main README](../README.md). `slurm/gen_rebuttal_jobs.sh` writes the Slurm scripts for every
run above; `X_Eval.py` produces the paired, timing and FLOP results; `tools/aggregate_eval.py` collects
them into tables.
