# Supplementary material for the author response

**Paper 15851, ICASSP 2027.** *Recurrent Error Correction Code Transformers with Efficient Message-Passing Attention and Syndrome-Gated Early Exit.*
Elaheh Bassak and Elvino S. Sousa, University of Toronto.

This document answers every point raised by Reviewers 9F30 and 8977 with measurements. All experiments were run
during the response period. The author response is limited to 400 words; the complete results are here.

**The same material in IEEE format: [`supplementary_material.pdf`](supplementary_material.pdf)** (LaTeX source in [`latex/`](latex/)).

**Protocol.** Every model is trained for 1000 epochs × 1000 batches × 128 words on the all-zero codeword (2–7 dB) and tested with
at least 100 frame errors and 10⁵ words per SNR point. The metric is −ln BER (higher is better). In every table the best value per
column is in **bold** (lowest for times and iteration counts). Evaluation and timing use one NVIDIA A100-SXM4-40GB.
Every number below is in [`rebuttal_results_all.csv`](rebuttal_results_all.csv) with the run it comes from, and the code that
produced it is in this repository.

## Summary of the new results

| | Result | Section |
|---|---|---|
| **Accuracy** | Our recurrent ECCT beats the original 6-layer ECCT (authors' code) on all three codes with 43–56% of its parameters: 9.70 vs 9.12, 10.00 vs 9.81, 10.02 vs 8.92 at 6 dB. | [4](#4-baselines-original-ecct-and-a-non-recurrent-efficientmpt-style-decoder) |
| **Early exit is safe** | Over 51 paired operating points, early exit never increased the frame error rate; it lowered it by up to 28%. | [1](#1-early-exit-what-is-guaranteed-and-what-it-changes) |
| **Early exit is fast** | With batch compaction, measured throughput rises 3.9–4.8× at 6 dB for R-EEC on Polar(64,32), close to the 5.2× iteration bound. | [2](#2-latency-flops-and-the-cost-of-the-syndrome-check) |
| **Faster than the baselines** | At 6 dB, R-EEC with early exit decodes 2.8–3.9× faster than a non-recurrent EEC stack with 4.5× its parameters; R-ECCT is 2.0–2.5× faster than the 6-layer ECCT and more accurate. | [4.2](#42-decoding-time-against-single-pass-decoders) |
| **Where the gain comes from** | Iterating one weight-tied transformer block gives the accuracy; deep supervision gives the early exit (1.16 instead of 2.02 iterations at 6 dB). | [5](#5-ablations-weight-tying-re-injection-gate-deep-supervision) |

## Reviewer points and where they are answered

| Reviewer point (paraphrased) | Answer |
|---|---|
| **9F30-1.** A zero syndrome certifies a codeword, not the transmitted one; report paired BER and FER for early-exit and full-budget decoding. | [Section 1](#1-early-exit-what-is-guaranteed-and-what-it-changes) |
| **9F30-2.** The 5× saving counts iterations; report end-to-end latency and complete FLOP accounting, including the syndrome check and its scaling with code length. | [Section 2](#2-latency-flops-and-the-cost-of-the-syndrome-check) |
| **9F30-3.** Dimensions in the key update; why recurrent and non-recurrent ECCT rows have identical parameter counts. | [Section 3](#3-dimensions-parameter-counts-and-the-initial-state) |
| **9F30-4.** Ablations (plain weight tying, no deep supervision), non-recurrent baselines, and the recurrent neural decoders of Nachmani et al. | [Sections 4](#4-baselines-original-ecct-and-a-non-recurrent-efficientmpt-style-decoder), [5](#5-ablations-weight-tying-re-injection-gate-deep-supervision), [6](#6-relation-to-recurrent-neural-belief-propagation-decoders) |
| **8977-1.** Clarify the early-exit claim of Section 3.3; compare BER with and without early exit on the same trained model. | [Section 1](#1-early-exit-what-is-guaranteed-and-what-it-changes) |
| **8977-2.** Actual runtime, since per-word stopping may add overhead under GPU batching. | [Section 2](#2-latency-flops-and-the-cost-of-the-syndrome-check) |
| **8977-3.** Compare with CrossMPT/EfficientMPT, in particular the non-recurrent version of R-EEC; ablate gated re-injection and deep supervision. | [Sections 4](#4-baselines-original-ecct-and-a-non-recurrent-efficientmpt-style-decoder), [5](#5-ablations-weight-tying-re-injection-gate-deep-supervision) |
| **8977-4.** Dimensions of the degree normalization in Eq. (4); the learned initial state at T = 1. | [Section 3](#3-dimensions-parameter-counts-and-the-initial-state) |

---

## 1. Early exit: what is guaranteed and what it changes

*Answers 9F30-1 and 8977-1.*

**What is guaranteed.** Two properties hold exactly. (i) A word that exits at iteration t returns precisely the decision that the
full-budget decoder holds at iteration t, because both run the same weights on the same input up to that point. (ii) A zero syndrome
certifies that this decision is a valid codeword. As the reviewers note, a valid codeword is not necessarily the transmitted one, and a
decoder that keeps iterating may still change its decision. The camera-ready will state the guarantee in exactly these terms and report
the measured effect below.

**What we measured.** The paired evaluation both reviewers asked for: the same trained weights decode the same received words twice, once
with the full budget of T iterations and once with early exit, and both decisions are recorded for every word. This gives BER and FER for
both decoders and three per-word rates:

* *Undetected*: early exit stops on a valid but wrong codeword.
* *Lost by exit*: early exit is wrong while the full budget is right.
* *Rescued by exit*: early exit is right while the full budget is wrong (the decoder had the correct codeword and later moved away from it).

![Paired evaluation of early exit](figs/fig2_early_exit_paired.png)

*Fig. 1. Paired evaluation of early exit against full-budget decoding with the same weights and the same received words. (a) FER of the two decoders; every point lies on or below the diagonal. (b) Relative change in FER caused by early exit.*

**Result over 51 operating points (17 trained decoders, 3 codes, 4–6 dB, ≥10⁵ words each):**

* Early exit increased the frame error rate at **0 of 51** points. It lowered it by up to **28%**.
* −ln BER with early exit is equal to or higher than with the full budget at every point.
* The two decoders disagree on 0.002–1.686% of words (median 0.154%).
* Undetected errors are at most **2.8%** of the full-budget frame errors.
* A word that the full budget decodes correctly is lost by early exit at only **4 of 51** points, each time at a rate of 1e-5 per word (one word in 10⁵).
* Early exit rescues more words than it loses at every point.

The main decoders of the paper:

| Code | Decoder | dB | −ln BER full | −ln BER exit | FER full | FER exit | Avg. iters | Disagree % | Undetected / word | Lost by exit / word | Rescued by exit / word |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Polar(64,32) | R-ECCT N=2,T=5 | 4.0 | 5.39 | 5.41 | 1.016e-01 | 9.611e-02 | 2.17 | 0.548 | 4.48e-04 | 0.00e+00 | 5.44e-03 |
| Polar(64,32) | R-ECCT N=2,T=5 | 5.0 | 7.17 | 7.22 | 2.021e-02 | 1.822e-02 | 1.46 | 0.199 | 8.97e-05 | 0.00e+00 | 1.99e-03 |
| Polar(64,32) | R-ECCT N=2,T=5 | 6.0 | 9.5 | 9.58 | 2.392e-03 | 2.043e-03 | 1.13 | 0.035 | 1.99e-05 | 0.00e+00 | 3.49e-04 |
| Polar(64,32) | R-EEC N=1,T=6 | 4.0 | 5.47 | 5.49 | 8.203e-02 | 7.840e-02 | 2.4 | 0.375 | 7.87e-04 | 0.00e+00 | 3.63e-03 |
| Polar(64,32) | R-EEC N=1,T=6 | 5.0 | 7.31 | 7.33 | 1.460e-02 | 1.361e-02 | 1.56 | 0.102 | 1.79e-04 | 0.00e+00 | 9.87e-04 |
| Polar(64,32) | R-EEC N=1,T=6 | 6.0 | 9.6 | 9.66 | 1.445e-03 | 1.285e-03 | 1.16 | 0.016 | 1.99e-05 | 0.00e+00 | 1.59e-04 |
| BCH(63,51) | R-ECCT N=2,T=5 | 4.0 | 5.2 | 5.2 | 1.067e-01 | 1.062e-01 | 1.71 | 0.061 | 2.75e-03 | 0.00e+00 | 5.28e-04 |
| BCH(63,51) | R-ECCT N=2,T=5 | 5.0 | 7.16 | 7.16 | 1.690e-02 | 1.670e-02 | 1.16 | 0.023 | 3.19e-04 | 9.96e-06 | 2.09e-04 |
| BCH(63,51) | R-ECCT N=2,T=5 | 6.0 | 10.0 | 10.0 | 1.196e-03 | 1.176e-03 | 1.02 | 0.002 | 0.00e+00 | 0.00e+00 | 1.99e-05 |
| BCH(63,51) | R-EEC N=1,T=6 | 4.0 | 5.16 | 5.16 | 1.124e-01 | 1.116e-01 | 1.93 | 0.098 | 3.15e-03 | 9.96e-06 | 7.77e-04 |
| BCH(63,51) | R-EEC N=1,T=6 | 5.0 | 7.07 | 7.08 | 1.840e-02 | 1.821e-02 | 1.23 | 0.021 | 4.38e-04 | 0.00e+00 | 1.89e-04 |
| BCH(63,51) | R-EEC N=1,T=6 | 6.0 | 9.73 | 9.74 | 1.415e-03 | 1.385e-03 | 1.03 | 0.003 | 3.99e-05 | 0.00e+00 | 2.99e-05 |
| Polar(128,64) | R-ECCT N=2,T=5 | 4.0 | 5.02 | 5.03 | 2.364e-01 | 2.241e-01 | 3.23 | 1.228 | 9.96e-06 | 0.00e+00 | 1.23e-02 |
| Polar(128,64) | R-ECCT N=2,T=5 | 5.0 | 7.13 | 7.19 | 4.850e-02 | 4.275e-02 | 2.06 | 0.575 | 9.96e-06 | 0.00e+00 | 5.75e-03 |
| Polar(128,64) | R-ECCT N=2,T=5 | 6.0 | 9.82 | 10.04 | 5.032e-03 | 3.737e-03 | 1.35 | 0.13 | 0.00e+00 | 0.00e+00 | 1.30e-03 |
| Polar(128,64) | R-EEC N=1,T=6 | 4.0 | 4.81 | 4.82 | 2.819e-01 | 2.651e-01 | 4.01 | 1.686 | 4.98e-05 | 0.00e+00 | 1.68e-02 |
| Polar(128,64) | R-EEC N=1,T=6 | 5.0 | 6.76 | 6.83 | 6.807e-02 | 5.909e-02 | 2.56 | 0.9 | 9.96e-06 | 0.00e+00 | 8.98e-03 |
| Polar(128,64) | R-EEC N=1,T=6 | 6.0 | 9.2 | 9.41 | 8.650e-03 | 6.457e-03 | 1.58 | 0.219 | 0.00e+00 | 0.00e+00 | 2.19e-03 |

Early exit therefore does not trade accuracy for speed in these decoders. It helps slightly, because a decoder that has reached a
valid codeword and keeps iterating occasionally leaves it.

<details>
<summary><b>All 51 operating points</b> (click to expand)</summary>

| Code | Decoder | Seed | dB | −ln BER full | −ln BER exit | FER full | FER exit | Avg. iters | Disagree % | Undetected / word | Lost by exit / word | Rescued by exit / word | FLOP reduction |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Polar(64,32) | R-ECCT N=2,T=5 | 1 | 4.0 | 5.39 | 5.41 | 1.016e-01 | 9.611e-02 | 2.17 | 0.548 | 4.48e-04 | 0.00e+00 | 5.44e-03 | 2.31× |
| Polar(64,32) | R-ECCT N=2,T=5 | 1 | 5.0 | 7.17 | 7.22 | 2.021e-02 | 1.822e-02 | 1.46 | 0.199 | 8.97e-05 | 0.00e+00 | 1.99e-03 | 3.43× |
| Polar(64,32) | R-ECCT N=2,T=5 | 1 | 6.0 | 9.5 | 9.58 | 2.392e-03 | 2.043e-03 | 1.13 | 0.035 | 1.99e-05 | 0.00e+00 | 3.49e-04 | 4.42× |
| Polar(64,32) | R-ECCT N=2,T=5 | 3 | 4.0 | 5.46 | 5.48 | 9.215e-02 | 8.640e-02 | 2.11 | 0.581 | 4.88e-04 | 0.00e+00 | 5.75e-03 | 2.37× |
| Polar(64,32) | R-ECCT N=2,T=5 | 3 | 5.0 | 7.29 | 7.34 | 1.779e-02 | 1.566e-02 | 1.43 | 0.212 | 8.97e-05 | 0.00e+00 | 2.12e-03 | 3.49× |
| Polar(64,32) | R-ECCT N=2,T=5 | 3 | 6.0 | 9.64 | 9.77 | 1.973e-03 | 1.535e-03 | 1.12 | 0.044 | 1.99e-05 | 0.00e+00 | 4.38e-04 | 4.46× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 1 | 4.0 | 5.47 | 5.49 | 8.203e-02 | 7.840e-02 | 2.4 | 0.375 | 7.87e-04 | 0.00e+00 | 3.63e-03 | 2.5× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 1 | 5.0 | 7.31 | 7.33 | 1.460e-02 | 1.361e-02 | 1.56 | 0.102 | 1.79e-04 | 0.00e+00 | 9.87e-04 | 3.85× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 1 | 6.0 | 9.6 | 9.66 | 1.445e-03 | 1.285e-03 | 1.16 | 0.016 | 1.99e-05 | 0.00e+00 | 1.59e-04 | 5.17× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 2 | 4.0 | 5.45 | 5.46 | 8.631e-02 | 8.261e-02 | 2.42 | 0.384 | 7.57e-04 | 0.00e+00 | 3.70e-03 | 2.48× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 2 | 5.0 | 7.29 | 7.32 | 1.601e-02 | 1.477e-02 | 1.57 | 0.128 | 1.59e-04 | 0.00e+00 | 1.25e-03 | 3.83× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 2 | 6.0 | 9.61 | 9.65 | 1.704e-03 | 1.555e-03 | 1.16 | 0.015 | 9.96e-06 | 0.00e+00 | 1.49e-04 | 5.16× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 3 | 4.0 | 5.42 | 5.44 | 8.865e-02 | 8.479e-02 | 2.42 | 0.397 | 5.78e-04 | 0.00e+00 | 3.86e-03 | 2.48× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 3 | 5.0 | 7.24 | 7.27 | 1.604e-02 | 1.493e-02 | 1.56 | 0.113 | 1.30e-04 | 0.00e+00 | 1.12e-03 | 3.85× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 3 | 6.0 | 9.54 | 9.59 | 1.764e-03 | 1.495e-03 | 1.16 | 0.029 | 1.99e-05 | 9.96e-06 | 2.79e-04 | 5.17× |
| Polar(64,32) | R-EEC N=1,T=6 + soft feedback | 1 | 4.0 | 4.76 | 4.77 | 1.535e-01 | 1.481e-01 | 2.96 | 0.557 | 6.08e-04 | 0.00e+00 | 5.40e-03 | 2.03× |
| Polar(64,32) | R-EEC N=1,T=6 + soft feedback | 1 | 5.0 | 6.26 | 6.29 | 4.180e-02 | 3.913e-02 | 1.94 | 0.269 | 1.89e-04 | 0.00e+00 | 2.67e-03 | 3.09× |
| Polar(64,32) | R-EEC N=1,T=6 + soft feedback | 1 | 6.0 | 8.13 | 8.18 | 7.484e-03 | 6.756e-03 | 1.33 | 0.073 | 9.96e-06 | 0.00e+00 | 7.27e-04 | 4.5× |
| Polar(64,32) | R-EEC N=1,T=6 + soft feedback | 3 | 4.0 | 4.98 | 5.0 | 1.249e-01 | 1.194e-01 | 2.81 | 0.563 | 5.48e-04 | 0.00e+00 | 5.55e-03 | 2.13× |
| Polar(64,32) | R-EEC N=1,T=6 + soft feedback | 3 | 5.0 | 6.59 | 6.62 | 3.013e-02 | 2.797e-02 | 1.85 | 0.221 | 1.89e-04 | 0.00e+00 | 2.16e-03 | 3.24× |
| Polar(64,32) | R-EEC N=1,T=6 + soft feedback | 3 | 6.0 | 8.64 | 8.71 | 4.604e-03 | 3.996e-03 | 1.31 | 0.062 | 3.99e-05 | 0.00e+00 | 6.08e-04 | 4.59× |
| Polar(64,32) | R-EEC, no deep supervision | 42 | 4.0 | 5.43 | 5.44 | 8.999e-02 | 8.717e-02 | 3.48 | 0.284 | 3.29e-04 | 0.00e+00 | 2.82e-03 | 1.73× |
| Polar(64,32) | R-EEC, no deep supervision | 42 | 5.0 | 7.23 | 7.25 | 1.742e-02 | 1.652e-02 | 2.64 | 0.091 | 6.98e-05 | 0.00e+00 | 8.97e-04 | 2.28× |
| Polar(64,32) | R-EEC, no deep supervision | 42 | 6.0 | 9.55 | 9.61 | 2.013e-03 | 1.784e-03 | 2.02 | 0.023 | 9.96e-06 | 0.00e+00 | 2.29e-04 | 2.97× |
| Polar(64,32) | R-EEC, plain weight tying | 42 | 4.0 | 5.43 | 5.44 | 8.264e-02 | 7.910e-02 | 2.36 | 0.358 | 6.38e-04 | 0.00e+00 | 3.54e-03 | 2.54× |
| Polar(64,32) | R-EEC, plain weight tying | 42 | 5.0 | 7.25 | 7.28 | 1.546e-02 | 1.437e-02 | 1.52 | 0.11 | 1.49e-04 | 0.00e+00 | 1.09e-03 | 3.95× |
| Polar(64,32) | R-EEC, plain weight tying | 42 | 6.0 | 9.49 | 9.57 | 1.853e-03 | 1.505e-03 | 1.14 | 0.036 | 1.99e-05 | 0.00e+00 | 3.49e-04 | 5.24× |
| Polar(64,32) | R-EEC, ungated re-injection | 42 | 4.0 | 5.35 | 5.37 | 9.838e-02 | 9.367e-02 | 2.51 | 0.478 | 5.58e-04 | 0.00e+00 | 4.71e-03 | 2.39× |
| Polar(64,32) | R-EEC, ungated re-injection | 42 | 5.0 | 7.17 | 7.2 | 1.869e-02 | 1.728e-02 | 1.62 | 0.142 | 1.40e-04 | 0.00e+00 | 1.42e-03 | 3.69× |
| Polar(64,32) | R-EEC, ungated re-injection | 42 | 6.0 | 9.41 | 9.46 | 2.123e-03 | 1.883e-03 | 1.19 | 0.025 | 1.99e-05 | 0.00e+00 | 2.39e-04 | 5.06× |
| BCH(63,51) | R-ECCT N=2,T=5 | 42 | 4.0 | 5.2 | 5.2 | 1.067e-01 | 1.062e-01 | 1.71 | 0.061 | 2.75e-03 | 0.00e+00 | 5.28e-04 | 2.92× |
| BCH(63,51) | R-ECCT N=2,T=5 | 42 | 5.0 | 7.16 | 7.16 | 1.690e-02 | 1.670e-02 | 1.16 | 0.023 | 3.19e-04 | 9.96e-06 | 2.09e-04 | 4.3× |
| BCH(63,51) | R-ECCT N=2,T=5 | 42 | 6.0 | 10.0 | 10.0 | 1.196e-03 | 1.176e-03 | 1.02 | 0.002 | 0.00e+00 | 0.00e+00 | 1.99e-05 | 4.9× |
| BCH(63,51) | R-EEC N=1,T=6 (proposed) | 42 | 4.0 | 5.16 | 5.16 | 1.124e-01 | 1.116e-01 | 1.93 | 0.098 | 3.15e-03 | 9.96e-06 | 7.77e-04 | 3.1× |
| BCH(63,51) | R-EEC N=1,T=6 (proposed) | 42 | 5.0 | 7.07 | 7.08 | 1.840e-02 | 1.821e-02 | 1.23 | 0.021 | 4.38e-04 | 0.00e+00 | 1.89e-04 | 4.87× |
| BCH(63,51) | R-EEC N=1,T=6 (proposed) | 42 | 6.0 | 9.73 | 9.74 | 1.415e-03 | 1.385e-03 | 1.03 | 0.003 | 3.99e-05 | 0.00e+00 | 2.99e-05 | 5.81× |
| BCH(63,51) | R-EEC N=1,T=6 + soft feedback | 42 | 4.0 | 5.0 | 5.01 | 1.351e-01 | 1.329e-01 | 2.05 | 0.266 | 2.91e-03 | 9.96e-06 | 2.24e-03 | 2.92× |
| BCH(63,51) | R-EEC N=1,T=6 + soft feedback | 42 | 5.0 | 6.79 | 6.8 | 2.524e-02 | 2.465e-02 | 1.29 | 0.076 | 5.68e-04 | 0.00e+00 | 5.88e-04 | 4.64× |
| BCH(63,51) | R-EEC N=1,T=6 + soft feedback | 42 | 6.0 | 9.33 | 9.36 | 2.172e-03 | 2.053e-03 | 1.05 | 0.013 | 5.98e-05 | 0.00e+00 | 1.20e-04 | 5.71× |
| Polar(128,64) | R-ECCT N=2,T=5 | 42 | 4.0 | 5.02 | 5.03 | 2.364e-01 | 2.241e-01 | 3.23 | 1.228 | 9.96e-06 | 0.00e+00 | 1.23e-02 | 1.55× |
| Polar(128,64) | R-ECCT N=2,T=5 (epoch-600 run) | 42 | 4.0 | 4.98 | 5.0 | 2.476e-01 | 2.332e-01 | 3.24 | 1.439 | 9.96e-06 | 0.00e+00 | 1.44e-02 | 1.54× |
| Polar(128,64) | R-ECCT N=2,T=5 | 42 | 5.0 | 7.13 | 7.19 | 4.850e-02 | 4.275e-02 | 2.06 | 0.575 | 9.96e-06 | 0.00e+00 | 5.75e-03 | 2.42× |
| Polar(128,64) | R-ECCT N=2,T=5 (epoch-600 run) | 42 | 5.0 | 7.05 | 7.12 | 5.306e-02 | 4.585e-02 | 2.08 | 0.722 | 9.96e-06 | 0.00e+00 | 7.21e-03 | 2.41× |
| Polar(128,64) | R-ECCT N=2,T=5 | 42 | 6.0 | 9.82 | 10.04 | 5.032e-03 | 3.737e-03 | 1.35 | 0.13 | 0.00e+00 | 0.00e+00 | 1.30e-03 | 3.71× |
| Polar(128,64) | R-ECCT N=2,T=5 (epoch-600 run) | 42 | 6.0 | 9.68 | 9.92 | 5.929e-03 | 4.255e-03 | 1.35 | 0.167 | 0.00e+00 | 0.00e+00 | 1.67e-03 | 3.69× |
| Polar(128,64) | R-EEC N=1,T=6 (proposed) | 42 | 4.0 | 4.81 | 4.82 | 2.819e-01 | 2.651e-01 | 4.01 | 1.686 | 4.98e-05 | 0.00e+00 | 1.68e-02 | 1.5× |
| Polar(128,64) | R-EEC N=1,T=6 (proposed) | 42 | 5.0 | 6.76 | 6.83 | 6.807e-02 | 5.909e-02 | 2.56 | 0.9 | 9.96e-06 | 0.00e+00 | 8.98e-03 | 2.34× |
| Polar(128,64) | R-EEC N=1,T=6 (proposed) | 42 | 6.0 | 9.2 | 9.41 | 8.650e-03 | 6.457e-03 | 1.58 | 0.219 | 0.00e+00 | 0.00e+00 | 2.19e-03 | 3.79× |
| Polar(128,64) | R-EEC N=1,T=6 + soft feedback | 42 | 4.0 | 4.35 | 4.36 | 3.026e-01 | 2.967e-01 | 4.31 | 0.587 | 6.98e-05 | 0.00e+00 | 5.86e-03 | 1.39× |
| Polar(128,64) | R-EEC N=1,T=6 + soft feedback | 42 | 5.0 | 6.08 | 6.1 | 7.663e-02 | 7.341e-02 | 2.93 | 0.322 | 9.96e-06 | 0.00e+00 | 3.22e-03 | 2.05× |
| Polar(128,64) | R-EEC N=1,T=6 + soft feedback | 42 | 6.0 | 8.26 | 8.33 | 1.188e-02 | 1.033e-02 | 1.85 | 0.154 | 0.00e+00 | 0.00e+00 | 1.54e-03 | 3.25× |

</details>

*This paired test uses a fresh test set, independent of the training-time test used for Section 4, so values can differ from the
paper's tables by about ±0.15 (the statistical precision at 100–200 frame errors).*

---

## 2. Latency, FLOPs and the cost of the syndrome check

*Answers 9F30-2 and 8977-2.*

### 2.1 Measured wall-clock time

Reviewer 8977 anticipated that stopping individual words inside a GPU batch may not save time, and the measurement confirms it: if the
batch keeps running until its slowest word exits, the speedup is 1.0×. We therefore added **batch compaction** to the early-exit loop.
After every iteration, the words that pass the syndrome check are removed from the active batch, so later iterations run on fewer words.
This is now part of the algorithm.

![Measured speedup of early exit](figs/fig3_speedup_vs_batch.png)

*Fig. 2. Measured speedup of early exit over the full budget for R-EEC on one A100, with and without batch compaction. The dotted line is the iteration bound T / average iterations.*

Speedup over the full budget, *without compaction / with compaction* (median of 20 timed runs after 3 warm-ups).
OOM: the batch did not fit in 40 GB (the ECCT attention map grows with batch × (2n−k)²).

| Code | Decoder | dB | Avg. iters | batch 256 | batch 1024 | batch 8192 | batch 32768 |
|---|---|---|---|---|---|---|---|
| Polar(64,32) | R-ECCT N=2,T=5 | 4.0 | 2.16 | 0.89× / 1.32× | 0.97× / 2.01× | 0.99× / 2.27× | OOM |
| Polar(64,32) | R-ECCT N=2,T=5 | 5.0 | 1.46 | 0.89× / 1.39× | 0.97× / 2.62× | 0.99× / 3.33× | OOM |
| Polar(64,32) | R-ECCT N=2,T=5 | 6.0 | 1.11 | 0.89× / 1.39× | 0.97× / 2.93× | 0.99× / 4.22× | OOM |
| Polar(64,32) | R-EEC N=1,T=6 | 4.0 | 2.43 | 0.81× / 0.7× | 0.87× / 1.19× | 0.98× / 2.34× | 0.99× / 2.43× |
| Polar(64,32) | R-EEC N=1,T=6 | 5.0 | 1.48 | 0.8× / 0.69× | 0.87× / 1.22× | 0.98× / 3.29× | 0.99× / 3.71× |
| Polar(64,32) | R-EEC N=1,T=6 | 6.0 | 1.14 | 0.8× / 0.71× | 0.86× / 1.22× | 0.98× / 3.92× | 0.99× / 4.83× |
| BCH(63,51) | R-ECCT N=2,T=5 | 4.0 | 1.73 | 0.86× / 1.14× | 0.96× / 2.28× | 0.99× / 2.83× | 1.0× / 2.89× |
| BCH(63,51) | R-ECCT N=2,T=5 | 5.0 | 1.18 | 0.86× / 1.15× | 0.96× / 2.59× | 1.0× / 4.1× | 1.0× / 4.24× |
| BCH(63,51) | R-ECCT N=2,T=5 | 6.0 | 1.01 | 1.43× / 1.87× | 0.96× / 2.62× | 0.99× / 4.47× | 1.0× / 4.81× |
| BCH(63,51) | R-EEC N=1,T=6 | 4.0 | 1.96 | 0.8× / 0.68× | 0.83× / 1.07× | 0.98× / 2.73× | 0.99× / 2.99× |
| BCH(63,51) | R-EEC N=1,T=6 | 5.0 | 1.26 | 0.8× / 0.69× | 0.83× / 1.07× | 0.98× / 3.6× | 0.99× / 4.57× |
| BCH(63,51) | R-EEC N=1,T=6 | 6.0 | 1.03 | 1.59× / 1.46× | 0.83× / 1.1× | 0.98× / 3.68× | 0.99× / 5.14× |
| Polar(128,64) | R-ECCT N=2,T=5 | 4.0 | 3.21 | 0.96× / 1.4× | 0.99× / 1.52× | 1.0× / 1.54× | OOM |
| Polar(128,64) | R-ECCT N=2,T=5 | 5.0 | 1.98 | 0.97× / 2.06× | 0.99× / 2.28× | 1.0× / 2.4× | OOM |
| Polar(128,64) | R-ECCT N=2,T=5 | 6.0 | 1.28 | 0.97× / 2.58× | 0.99× / 3.38× | 1.0× / 3.65× | OOM |
| Polar(128,64) | R-EEC N=1,T=6 | 4.0 | 3.93 | 0.75× / 0.76× | 0.94× / 1.28× | 0.99× / 1.44× | 1.0× / 1.48× |
| Polar(128,64) | R-EEC N=1,T=6 | 5.0 | 2.49 | 0.75× / 0.77× | 0.94× / 1.66× | 0.99× / 2.24× | 1.0× / 2.32× |
| Polar(128,64) | R-EEC N=1,T=6 | 6.0 | 1.51 | 0.75× / 0.77× | 0.94× / 1.95× | 0.99× / 3.48× | 1.0× / 3.72× |

<details>
<summary><b>Speedups for all trained decoders</b> (click to expand)</summary>

| Code | Decoder | Seed | dB | Avg. iters | batch 256 | batch 1024 | batch 8192 | batch 32768 |
|---|---|---|---|---|---|---|---|---|
| Polar(64,32) | R-ECCT N=2,T=5 | 1 | 4.0 | 2.16 | 0.89× / 1.32× | 0.97× / 2.01× | 0.99× / 2.27× | OOM |
| Polar(64,32) | R-ECCT N=2,T=5 | 1 | 5.0 | 1.46 | 0.89× / 1.39× | 0.97× / 2.62× | 0.99× / 3.33× | OOM |
| Polar(64,32) | R-ECCT N=2,T=5 | 1 | 6.0 | 1.11 | 0.89× / 1.39× | 0.97× / 2.93× | 0.99× / 4.22× | OOM |
| Polar(64,32) | R-ECCT N=2,T=5 | 3 | 4.0 | 2.13 | 0.89× / 1.34× | 0.97× / 2.04× | 0.99× / 2.33× | OOM |
| Polar(64,32) | R-ECCT N=2,T=5 | 3 | 5.0 | 1.43 | 0.89× / 1.39× | 0.97× / 2.64× | 0.99× / 3.39× | OOM |
| Polar(64,32) | R-ECCT N=2,T=5 | 3 | 6.0 | 1.11 | 0.89× / 1.41× | 0.97× / 2.95× | 0.99× / 4.26× | OOM |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 1 | 4.0 | 2.43 | 0.81× / 0.7× | 0.87× / 1.19× | 0.98× / 2.34× | 0.99× / 2.43× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 1 | 5.0 | 1.48 | 0.8× / 0.69× | 0.87× / 1.22× | 0.98× / 3.29× | 0.99× / 3.71× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 1 | 6.0 | 1.14 | 0.8× / 0.71× | 0.86× / 1.22× | 0.98× / 3.92× | 0.99× / 4.83× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 2 | 4.0 | 2.48 | 0.81× / 0.68× | 0.87× / 1.19× | 0.98× / 2.32× | 0.99× / 2.41× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 2 | 5.0 | 1.5 | 0.8× / 0.69× | 0.87× / 1.22× | 0.98× / 3.3× | 0.99× / 3.68× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 2 | 6.0 | 1.16 | 0.8× / 0.7× | 0.87× / 1.23× | 0.98× / 3.88× | 0.99× / 4.82× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 3 | 4.0 | 2.5 | 0.81× / 0.7× | 0.87× / 1.2× | 0.98× / 2.32× | 0.99× / 2.41× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 3 | 5.0 | 1.5 | 0.8× / 0.69× | 0.87× / 1.24× | 0.98× / 3.3× | 0.99× / 3.71× |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 3 | 6.0 | 1.15 | 0.8× / 0.7× | 0.87× / 1.25× | 0.98× / 3.94× | 0.99× / 4.84× |
| Polar(64,32) | R-EEC N=1,T=6 + soft feedback | 1 | 4.0 | 2.98 | 0.78× / 0.7× | 0.9× / 1.15× | 0.98× / 1.91× | 0.99× / 1.99× |
| Polar(64,32) | R-EEC N=1,T=6 + soft feedback | 1 | 5.0 | 1.89 | 0.81× / 0.71× | 0.9× / 1.22× | 0.98× / 2.79× | 0.99× / 3.0× |
| Polar(64,32) | R-EEC N=1,T=6 + soft feedback | 1 | 6.0 | 1.32 | 0.82× / 0.71× | 0.9× / 1.24× | 0.98× / 3.59× | 0.99× / 4.29× |
| Polar(64,32) | R-EEC N=1,T=6 + soft feedback | 3 | 4.0 | 2.85 | 0.86× / 0.69× | 0.9× / 1.17× | 0.98× / 2.01× | 0.99× / 2.09× |
| Polar(64,32) | R-EEC N=1,T=6 + soft feedback | 3 | 5.0 | 1.8 | 0.82× / 0.71× | 0.9× / 1.22× | 0.98× / 2.88× | 0.99× / 3.14× |
| Polar(64,32) | R-EEC N=1,T=6 + soft feedback | 3 | 6.0 | 1.33 | 0.82× / 0.71× | 0.9× / 1.24× | 0.98× / 3.61× | 0.99× / 4.36× |
| Polar(64,32) | R-EEC, no deep supervision | 42 | 4.0 | 3.52 | 0.81× / 0.68× | 0.87× / 1.06× | 0.98× / 1.65× | 0.99× / 1.68× |
| Polar(64,32) | R-EEC, no deep supervision | 42 | 5.0 | 2.61 | 0.8× / 0.68× | 0.87× / 1.12× | 0.98× / 2.1× | 0.99× / 2.22× |
| Polar(64,32) | R-EEC, no deep supervision | 42 | 6.0 | 1.98 | 0.8× / 0.69× | 0.87× / 1.18× | 0.98× / 2.58× | 0.99× / 2.86× |
| Polar(64,32) | R-EEC, plain weight tying | 42 | 4.0 | 2.38 | 0.75× / 0.61× | 0.85× / 1.22× | 0.98× / 2.35× | 0.99× / 2.47× |
| Polar(64,32) | R-EEC, plain weight tying | 42 | 5.0 | 1.5 | 0.74× / 0.61× | 0.85× / 1.25× | 0.98× / 3.37× | 0.99× / 3.79× |
| Polar(64,32) | R-EEC, plain weight tying | 42 | 6.0 | 1.16 | 0.74× / 0.62× | 0.85× / 1.26× | 0.98× / 3.94× | 0.99× / 4.9× |
| Polar(64,32) | R-EEC, ungated re-injection | 42 | 4.0 | 2.6 | 0.79× / 0.67× | 0.84× / 1.14× | 0.98× / 2.22× | 0.99× / 2.31× |
| Polar(64,32) | R-EEC, ungated re-injection | 42 | 5.0 | 1.57 | 0.78× / 0.66× | 0.84× / 1.19× | 0.98× / 3.17× | 0.99× / 3.55× |
| Polar(64,32) | R-EEC, ungated re-injection | 42 | 6.0 | 1.18 | 0.78× / 0.67× | 0.84× / 1.19× | 0.98× / 3.81× | 0.99× / 4.72× |
| BCH(63,51) | R-ECCT N=2,T=5 | 42 | 4.0 | 1.73 | 0.86× / 1.14× | 0.96× / 2.28× | 0.99× / 2.83× | 1.0× / 2.89× |
| BCH(63,51) | R-ECCT N=2,T=5 | 42 | 5.0 | 1.18 | 0.86× / 1.15× | 0.96× / 2.59× | 1.0× / 4.1× | 1.0× / 4.24× |
| BCH(63,51) | R-ECCT N=2,T=5 | 42 | 6.0 | 1.01 | 1.43× / 1.87× | 0.96× / 2.62× | 0.99× / 4.47× | 1.0× / 4.81× |
| BCH(63,51) | R-EEC N=1,T=6 (proposed) | 42 | 4.0 | 1.96 | 0.8× / 0.68× | 0.83× / 1.07× | 0.98× / 2.73× | 0.99× / 2.99× |
| BCH(63,51) | R-EEC N=1,T=6 (proposed) | 42 | 5.0 | 1.26 | 0.8× / 0.69× | 0.83× / 1.07× | 0.98× / 3.6× | 0.99× / 4.57× |
| BCH(63,51) | R-EEC N=1,T=6 (proposed) | 42 | 6.0 | 1.03 | 1.59× / 1.46× | 0.83× / 1.1× | 0.98× / 3.68× | 0.99× / 5.14× |
| BCH(63,51) | R-EEC N=1,T=6 + soft feedback | 42 | 4.0 | 2.07 | 0.82× / 0.7× | 0.81× / 1.02× | 0.98× / 2.56× | 0.99× / 2.81× |
| BCH(63,51) | R-EEC N=1,T=6 + soft feedback | 42 | 5.0 | 1.3 | 0.82× / 0.71× | 0.81× / 1.02× | 0.98× / 3.48× | 0.99× / 4.37× |
| BCH(63,51) | R-EEC N=1,T=6 + soft feedback | 42 | 6.0 | 1.05 | 1.24× / 1.12× | 0.97× / 1.28× | 0.98× / 3.63× | 0.99× / 5.07× |
| Polar(128,64) | R-ECCT N=2,T=5 | 42 | 4.0 | 3.21 | 0.96× / 1.4× | 0.99× / 1.52× | 1.0× / 1.54× | OOM |
| Polar(128,64) | R-ECCT N=2,T=5 | 42 | 5.0 | 1.98 | 0.97× / 2.06× | 0.99× / 2.28× | 1.0× / 2.4× | OOM |
| Polar(128,64) | R-ECCT N=2,T=5 | 42 | 6.0 | 1.28 | 0.97× / 2.58× | 0.99× / 3.38× | 1.0× / 3.65× | OOM |
| Polar(128,64) | R-EEC N=1,T=6 (proposed) | 42 | 4.0 | 3.93 | 0.75× / 0.76× | 0.94× / 1.28× | 0.99× / 1.44× | 1.0× / 1.48× |
| Polar(128,64) | R-EEC N=1,T=6 (proposed) | 42 | 5.0 | 2.49 | 0.75× / 0.77× | 0.94× / 1.66× | 0.99× / 2.24× | 1.0× / 2.32× |
| Polar(128,64) | R-EEC N=1,T=6 (proposed) | 42 | 6.0 | 1.51 | 0.75× / 0.77× | 0.94× / 1.95× | 0.99× / 3.48× | 1.0× / 3.72× |
| Polar(128,64) | R-EEC N=1,T=6 + soft feedback | 42 | 4.0 | 4.29 | 0.74× / 0.73× | 0.93× / 1.19× | 0.99× / 1.35× | 1.0× / 1.38× |
| Polar(128,64) | R-EEC N=1,T=6 + soft feedback | 42 | 5.0 | 2.82 | 0.75× / 0.76× | 0.94× / 1.52× | 0.99× / 1.96× | 1.0× / 2.03× |
| Polar(128,64) | R-EEC N=1,T=6 + soft feedback | 42 | 6.0 | 1.76 | 0.74× / 0.76× | 0.93× / 1.85× | 0.99× / 3.04× | 1.0× / 3.22× |

</details>

* With compaction, the measured speedup approaches the iteration-count bound (T / average iterations) at large batches:
  4.8× of 5.2× for R-EEC on Polar(64,32) at 6 dB, 5.1× of 5.8× on BCH(63,51), 3.7× of 3.8× on Polar(128,64).
* Without compaction it stays at 0.98–1.00× for batches of 8,192 words or more.
* The gain is a throughput gain. For batches of a few hundred words, per-iteration bookkeeping outweighs the saving, and the
  camera-ready will say so.

### 2.2 Complete FLOP accounting

Per-iteration multiply–accumulate operations (MACs) per word for every module:

| Module (R-EEC, Polar(64,32), d=32) | MACs per iteration per word | Share |
|---|---|---|
| Tied EEC pair-block | 1,142,784 | 77.84% |
| Gated merge (both streams) | 294,912 | 20.09% |
| Readout | 26,624 | 1.81% |
| Embedding | 3,072 | 0.21% |
| Syndrome check and hard decision | 640 | 0.04% |
| **Total** | **1,468,032** | **100%** |

FLOPs per decoded word for every decoder (FLOPs = 2 × MACs; early-exit FLOPs = FLOPs per iteration × measured average iterations):

![FLOPs per decoded word](figs/fig4_flops_per_word.png)

*Fig. 3. FLOPs per decoded word. For the recurrent decoders, the open marker is the full budget, the light marker is early exit at 4 dB, and the filled marker is early exit at 6 dB. Circles: R-ECCT. Squares: R-EEC. Triangles and diamonds: single-pass six-layer ECCT and non-recurrent EEC decoders.*

| Code | Decoder | MACs / iteration / word | Syndrome check share | FLOPs / word, full budget | Avg. iters @4 dB | FLOPs / word @4 dB (exit) | Avg. iters @6 dB | FLOPs / word @6 dB (exit) |
|---|---|---|---|---|---|---|---|---|
| Polar(64,32) | EEC N=6,T=1 (non-recurrent, untied) | 7.18M | 0.009% | 14.4M | 1.0 | 14.4M | 1.0 | 14.4M |
| Polar(64,32) | R-ECCT N=2,T=5 | 3.37M | 0.019% | 33.7M | 2.17 | 14.6M | 1.13 | 7.6M |
| Polar(64,32) | R-EEC N=1,T=6 (proposed) | 1.47M | 0.044% | 17.6M | 2.4 | 7.1M | 1.16 | 3.4M |
| BCH(63,51) | ECCT N=6,T=1 (our arch., run once) | 7.42M | 0.005% | 14.8M | 1.0 | 14.8M | 1.0 | 14.8M |
| BCH(63,51) | EEC N=6,T=1 (non-recurrent, untied) | 5.56M | 0.007% | 11.1M | 1.0 | 11.1M | 1.0 | 11.1M |
| BCH(63,51) | R-ECCT N=2,T=5 | 2.63M | 0.015% | 26.3M | 1.71 | 9.0M | 1.02 | 5.4M |
| BCH(63,51) | R-EEC N=1,T=6 (proposed) | 1.14M | 0.035% | 13.6M | 1.93 | 4.4M | 1.03 | 2.3M |
| Polar(128,64) | ECCT N=6,T=1 (our arch., run once) | 22.62M | 0.008% | 45.2M | 1.0 | 45.2M | 1.0 | 45.2M |
| Polar(128,64) | EEC N=6,T=1 (non-recurrent, untied) | 14.63M | 0.013% | 29.3M | 1.0 | 29.3M | 1.0 | 29.3M |
| Polar(128,64) | R-ECCT N=2,T=5 | 7.96M | 0.024% | 79.6M | 3.23 | 51.3M | 1.35 | 21.4M |
| Polar(128,64) | R-EEC N=1,T=6 (proposed) | 3.00M | 0.064% | 36.0M | 4.01 | 24.1M | 1.58 | 9.5M |

### 2.3 Scaling of the syndrome check

The check computes H·x̂ over GF(2), which costs nnz(H) operations per iteration, plus n for the hard decision.

| Code | n | n−k | nnz(H) | Check cost per iteration (ops) | R-ECCT iteration (MACs) | Check share | R-EEC iteration (MACs) | Check share |
|---|---|---|---|---|---|---|---|---|
| Polar(64,32) | 64 | 32 | 576 | 640 | 3,367,552 | 0.019% | 1,468,032 | 0.044% |
| BCH(63,51) | 63 | 12 | 336 | 399 | 2,633,028 | 0.015% | 1,136,271 | 0.035% |
| Polar(128,64) | 128 | 64 | 1,792 | 1,920 | 7,960,448 | 0.024% | 2,998,144 | 0.064% |

The check is below 0.07% of one iteration for all three codes, and its share stays bounded when the code gets longer or denser.
The reason is that the decoder block already applies H to d-dimensional features in every update: one EEC pair-block spends
2·nnz(H)·d MACs on its two parity-check projections, and the ECCT block spends more on its masked attention map. The check, at nnz(H) + n
operations, is therefore always below about 1/(2d) = 1.6% of the block for d = 32, whatever the density of H or the code length,
and far below that in practice because the linear layers dominate.

---

## 3. Dimensions, parameter counts and the initial state

*Answers 9F30-3 and 8977-4.*

**Eq. (4), degree normalization.** The implementation divides each row of H by the check-node degree and each row of H<sup>T</sup> by the
variable-node degree, so every node averages over its neighbours:

* magnitude→syndrome projector: D<sub>c</sub><sup>−1</sup>H ∈ ℝ<sup>(n−k)×n</sup>, with D<sub>c</sub> ∈ ℝ<sup>(n−k)×(n−k)</sup> the diagonal matrix of check-node degrees;
* syndrome→magnitude projector: D<sub>v</sub><sup>−1</sup>H<sup>T</sup> ∈ ℝ<sup>n×(n−k)</sup>, with D<sub>v</sub> ∈ ℝ<sup>n×n</sup> the diagonal matrix of variable-node degrees.

The printed equation has the two factors of the second expression in the wrong order (a typo); the code is
[`X_Model.py`](../X_Model.py), buffers `H_proj` and `Ht_proj`. The camera-ready will print the expression above.

**Eq. (2), key update.** K<sup>i</sup> ∈ ℝ<sup>L<sub>src</sub>×d/h</sup>, where L<sub>src</sub> is the length of the source stream. The projector P depends on the direction:
P = D<sub>v</sub><sup>−1</sup>H<sup>T</sup> ∈ ℝ<sup>n×(n−k)</sup> for the syndrome→magnitude update (L<sub>src</sub> = n−k), and P = D<sub>c</sub><sup>−1</sup>H ∈ ℝ<sup>(n−k)×n</sup> for the magnitude→syndrome
update (L<sub>src</sub> = n). The projected key K<sub>P</sub> = P·K therefore always has the length of the target stream. The camera-ready will state P
per direction.

**Parameter counts.** The rows labelled "ECCT N, T=1" in the paper are our architecture run for one iteration, so they include the merge
and the learned initial state, exactly like the recurrent rows. That is why the counts coincide. The difference to the original
gate-free ECCT is 3,168 parameters at d = 32:

| Code | Original ECCT N=2 | Our architecture N=2 (T=1 and T=5) | Original ECCT N=6 | Our architecture N=6, T=1 | Difference |
|---|---|---|---|---|---|
| Polar(64,32) | 34,849 | 38,017 | 85,665 | 88,833 | 3,168 |
| BCH(63,51) | 32,757 | 35,925 | 83,573 | 86,741 | 3,168 |
| Polar(128,64) | 56,417 | 59,585 | 107,233 | 110,401 | 3,168 |

The original gate-free ECCT is now reported as its own baseline in Section 4.

**Initial state.** The initial state s* is a learned parameter, initialized to zero and trained with the rest of the model. At T = 1 it
enters the merge once and acts as a learned, evidence-gated offset. Section 3.2 of the camera-ready will define it once in these terms.

---

## 4. Baselines: original ECCT and a non-recurrent EfficientMPT-style decoder

*Answers 9F30-4 and 8977-3.*

Two baselines were added, both trained under our protocol:

* **Original ECCT** (N = 2 and N = 6), trained with the authors' code ([yoniLc/ECCT](https://github.com/yoniLc/ECCT), `Main.py`, unchanged).
* **Non-recurrent EEC decoder** (N = 6, T = 1): the EfficientMPT-style decoder that Reviewer 8977 asks for. It uses the same EEC block
  as R-EEC with six untied blocks and no recurrence, so the only difference to R-EEC is the recurrence itself.

On CrossMPT and EfficientMPT as published: their reported results use d = 128 and N = 6 (about 1.09M parameters, roughly 30× our
models), so the published numbers are not comparable at our model size. The same-block decoder above is the controlled comparison.

### 4.1 Accuracy

![Accuracy against model size](figs/fig1_accuracy_vs_size.png)

*Fig. 4. Accuracy at 6 dB against the number of parameters. Both recurrent decoders exceed the original six-layer ECCT with 34–56% of its parameters.*

−ln BER from the final test of each training run (the protocol of the paper's tables):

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

* Both recurrent decoders exceed the original 6-layer ECCT on all three codes at 6 dB, with 34–56% of its parameters.
* R-ECCT also exceeds the non-recurrent EEC stack on BCH(63,51) and Polar(128,64), with 24% and 39% of its parameters.
* On the two Polar codes, the non-recurrent EEC stack is more accurate than R-EEC. It uses 4.5× the parameters and, at 6 dB,
  2.8–3.6× the decoding time of R-EEC (Section 4.2).

### 4.2 Decoding time against single-pass decoders

![Decoding time against single-pass decoders](figs/fig5_time_vs_single_pass.png)

*Fig. 5. Decoding time per batch at 6 dB on one A100. The recurrent decoders use early exit with batch compaction; the single-pass decoders run once.*

Milliseconds per batch. Recurrent decoders use early exit with compaction; single-pass decoders run once.
The −ln BER column is the early-exit result of the paired test of Section 1.

**Polar(64,32)**

| Decoder | Seed | Params | −ln BER @6 dB (paired test) | ms @4 dB, b=1024 | ms @4 dB, b=8192 | ms @6 dB, b=1024 | ms @6 dB, b=8192 |
|---|---|---|---|---|---|---|---|
| EEC N=6,T=1 (non-recurrent, untied) | 42 | 150113 | **10.04** | **12.502** | 99.43 | **12.502** | 99.456 |
| R-EEC N=1,T=6 (proposed) | 1 | 32993 | 9.66 | 13.959 | **56.636** | 13.636 | **33.796** |
| R-ECCT N=2,T=5 | 1 | 38017 | 9.58 | 29.555 | 206.793 | 20.315 | 111.499 |

**BCH(63,51)**

| Decoder | Seed | Params | −ln BER @6 dB (paired test) | ms @4 dB, b=1024 | ms @4 dB, b=8192 | ms @6 dB, b=1024 | ms @6 dB, b=8192 |
|---|---|---|---|---|---|---|---|
| ECCT N=6,T=1 (our arch., run once) | 42 | 86741 | 9.51 | 25.762 | 202.76 | 25.76 | 202.76 |
| EEC N=6,T=1 (non-recurrent, untied) | 42 | 149441 | 9.88 | **10.298** | 77.686 | **10.293** | 77.664 |
| R-EEC N=1,T=6 (proposed) | 42 | 32321 | 9.74 | 13.241 | **37.84** | 12.88 | **28.011** |
| R-ECCT N=2,T=5 | 42 | 35925 | **10.0** | 19.663 | 126.551 | 17.141 | 79.988 |

**Polar(128,64)**

| Decoder | Seed | Params | −ln BER @6 dB (paired test) | ms @4 dB, b=1024 | ms @4 dB, b=8192 | ms @6 dB, b=1024 | ms @6 dB, b=8192 |
|---|---|---|---|---|---|---|---|
| ECCT N=6,T=1 (our arch., run once) | 42 | 110401 | 8.76 | 107.884 | - | 107.897 | - |
| EEC N=6,T=1 (non-recurrent, untied) | 42 | 153185 | 9.96 | **25.041** | 198.926 | 25.037 | 198.852 |
| R-EEC N=1,T=6 (proposed) | 42 | 36065 | 9.41 | 26.127 | **183.382** | **17.104** | **75.99** |
| R-ECCT N=2,T=5 | 42 | 59585 | **10.04** | 122.743 | 961.011 | 55.115 | 404.164 |

* At 6 dB and batch 32,768, R-EEC with early exit decodes **3.6×** (Polar(64,32)), **3.9×** (BCH(63,51)) and **2.8×** (Polar(128,64))
  faster than the non-recurrent EEC stack.
* At 6 dB, R-ECCT with early exit is **2.5×** (BCH(63,51), batch 8,192) and **2.0×** (Polar(128,64), batch 1,024) faster than the
  six-layer ECCT, and more accurate.
* At 4 dB words need more iterations, so the advantage is smaller.

---

## 5. Ablations: weight tying, re-injection, gate, deep supervision

*Answers 9F30-4 and 8977-3.*

Four variants of R-EEC (N = 1, T = 6) on Polar(64,32), each trained for 1000 epochs:

* **Proposed**: evidence re-injected at every iteration through the gated merge, loss on every iterate (deep supervision).
* **Plain weight tying**: evidence injected only at t = 1, then the block iterates on its own state.
* **Ungated re-injection**: evidence added at every iteration without the gate.
* **No deep supervision**: loss on the final iterate only.

![Ablations](figs/fig6_ablations.png)

*Fig. 6. Ablations of R-EEC on Polar(64,32). (a) Average number of iterations used by early exit. (b) Measured speedup of early exit at 6 dB for a batch of 32,768 words.*

−ln BER, training-time test:

| R-EEC N=1, T=6 variant | Params | 4 dB | 5 dB | 6 dB |
|---|---|---|---|---|
| Proposed: gated re-injection + deep supervision (mean of 3 seeds) | 33.0k | 5.46 | 7.32 | **9.77** |
| Plain weight tying (evidence injected only at t=1) | 33.0k (26.7k used) | **5.48** | **7.33** | 9.75 |
| Ungated re-injection | 33.0k (28.8k used) | 5.40 | 7.24 | 9.53 |
| No deep supervision (loss on final iterate only) | 33.0k | 5.47 | 7.32 | 9.75 |

Early exit for the same variants (paired test; speedup at batch 32,768):

| Variant | Seed | −ln BER exit @4 dB | Avg. iters @4 dB | Speedup @4 dB | −ln BER exit @6 dB | Avg. iters @6 dB | Speedup @6 dB |
|---|---|---|---|---|---|---|---|
| R-EEC N=1,T=6 (proposed) | 1 | **5.49** | 2.4 | 2.43× | **9.66** | 1.16 | 4.83× |
| R-EEC, plain weight tying | 42 | 5.44 | **2.36** | 2.47× | 9.57 | **1.14** | 4.9× |
| R-EEC, ungated re-injection | 42 | 5.37 | 2.51 | 2.31× | 9.46 | 1.19 | 4.72× |
| R-EEC, no deep supervision | 42 | 5.44 | 3.48 | 1.68× | 9.61 | 2.02 | 2.86× |

* **Weight-tied iteration is the source of the accuracy.** Plain weight tying matches the proposed model (9.75 vs 9.77), and it uses
  only 26.7k of the 33.0k parameters. The method is therefore simpler than presented: one transformer block, iterated.
* **The gate matters when evidence is re-injected.** Re-injection without the gate loses 0.24 at 6 dB.
* **Deep supervision is what makes early exit effective.** It does not change the final-iterate BER, but without it words need 2.02
  instead of 1.16 iterations at 6 dB, and the measured speedup drops from 4.8× to 2.9×.

The camera-ready will present weight-tied iteration, deep supervision and compacted syndrome-gated exit as the contributions and report
the gate as an ablated design choice.

---

## 6. Relation to recurrent neural belief-propagation decoders

*Answers 9F30-4.*

The recurrent neural belief-propagation decoders of Nachmani et al. (Allerton 2016; IEEE J. Sel. Topics Signal Process. 2018) tie the
learned weights of the Tanner-graph message-passing across iterations and train with a multi-iteration loss. Weight sharing across decoding iterations
and multi-loss training therefore have this precedent, and the camera-ready will credit it explicitly in the Background. Our work
applies the same two principles to a different model class and measures what follows:

| | Recurrent neural BP (Nachmani et al.) | This work |
|---|---|---|
| Iterated unit | One BP iteration with learned edge weights | One transformer block (ECCT masked self-attention or EEC attention) |
| Input | Channel LLRs | Magnitude and syndrome (codeword-independent training) |
| Training | Multi-loss over iterations | Deep supervision over iterations |
| Stopping | Fixed number of iterations | Per-word syndrome-gated exit with batch compaction |
| Reported here | | Paired full-budget vs early-exit BER/FER, wall-clock time, FLOPs per module |

---

## 7. Changes in the camera-ready version

1. Section 3.3 states the two exact properties of early exit and reports the paired BER/FER table (Section 1 above).
2. The abstract, contributions and conclusion quote measured speedups and FLOPs instead of an iteration ratio; Algorithm 1 includes batch compaction (Section 2).
3. Eq. (2) and Eq. (4) are corrected and dimensioned; parameter counts and the initial state are explained (Section 3).
4. A baselines table adds the original ECCT and the non-recurrent EEC decoder (Section 4).
5. An ablation table reports plain weight tying, ungated re-injection and no deep supervision; the contributions are restated accordingly (Section 5).
6. The Background credits the recurrent neural BP decoders of Nachmani et al. (Section 6).
7. The Polar(128,64) R-ECCT entry is updated to the completed 1000-epoch run (10.02 at 6 dB).

## Reproducing these results

See the [main README](../README.md). `slurm/gen_rebuttal_jobs.sh` writes the Slurm scripts for every training run above;
`X_Eval.py` produces the paired, timing and FLOP results for a trained run; `tools/aggregate_eval.py` collects them into tables.
The results file [`rebuttal_results_all.csv`](rebuttal_results_all.csv) groups the rows by experiment:
1 original ECCT baselines, 2 non-recurrent EEC baselines, 3 ablations, 4 the 1000-epoch Polar(128,64) run,
5 paired full-budget vs early-exit evaluation, 6 wall-clock time per batch, 7 per-iteration MACs.
