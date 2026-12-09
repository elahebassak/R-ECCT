# Recurrent Error Correction Code Transformers with Efficient Message-Passing Attention and Syndrome-Gated Early Exit

Elaheh Bassak and Elvino S. Sousa, Department of Electrical and Computer Engineering, University of Toronto.
Submitted to ICASSP 2027.

**Supplementary material for the author response: [`rebuttal/README.md`](rebuttal/README.md)** (point-by-point answers to the reviewers with tables and figures; in IEEE format as [PDF](rebuttal/supplementary_material.pdf)).

## Overview

The Error Correction Code Transformer (ECCT) gains accuracy by stacking distinct attention layers, so
parameters and latency grow with depth. This repository recasts depth as an iteration axis: one
weight-tied transformer block is applied T times, every iterate is supervised, and a codeword stops
iterating as soon as its hard decision satisfies all parity checks (syndrome-gated early exit). With
batch compaction, finished words leave the GPU batch every iteration, so the saving in iterations
becomes measured wall-clock throughput. Two block types are provided:

* **R-ECCT**: the masked self-attention block of ECCT, iterated.
* **R-EEC**: the efficient error-correcting (EEC) attention of the Efficient Message-Passing Transformer
  (two streams, no value projection, parity-check-matrix projections), iterated.

Headline results (−ln BER at 6 dB, higher is better; 1000-epoch training):

| Code | Original ECCT N=6 | R-ECCT (ours) | R-EEC (ours) |
|---|---|---|---|
| Polar(64,32) | 9.12 (85.7k params) | **9.70** (38.0k) | 9.63 (33.0k) |
| BCH(63,51) | 9.81 (83.6k) | **10.00** (35.9k) | 9.83 (32.3k) |
| Polar(128,64) | 8.92 (107.2k) | **10.02** (59.6k) | 9.40 (36.1k) |

With early exit and batch compaction, throughput on an A100 rises 3.9–4.8× at 6 dB for R-EEC on
Polar(64,32), with no increase in frame error rate. Details: [`rebuttal/README.md`](rebuttal/README.md).

## Files

| File | Content |
|---|---|
| `X_Model.py` | Recurrent decoders: tied ECCT / EEC block, gated merge, deep supervision, early exit with batch compaction |
| `X_Main.py` | Training and test driver (same data pipeline and protocol as the original `Main.py`) |
| `X_Codes.py` | Syndrome utilities and decision feedback (re-exports `Codes.py`) |
| `X_Eval.py` | Paired full-budget vs early-exit evaluation, wall-clock timing, per-module FLOP accounting |
| `tools/harvest_results.py` | Collects training logs into CSV tables and BER plots |
| `tools/aggregate_eval.py` | Collects `X_Eval.py` outputs and original-ECCT logs into tables |
| `slurm/gen_rebuttal_jobs.sh` | Writes Slurm scripts for the baselines, ablations and evaluation |
| `tools/make_supplement_figures.py`, `tools/make_supplement_tex.py` | Draw the figures and build the LaTeX source of the supplement (`rebuttal/latex/`) from `rebuttal/rebuttal_results_all.csv` |
| `Main.py`, `Model.py`, `Codes.py`, `Codes_DB/` | Original ECCT code and parity-check matrices, unmodified ([yoniLc/ECCT](https://github.com/yoniLc/ECCT), MIT license) |

## Installation

```bash
python -m venv env && source env/bin/activate
pip install -r requirements.txt
```

## Usage

Run every command from the repository root. Results go to `Results_RECCT/<run>/` (`logging.txt`, `best_model`).

```bash
# R-EEC (one EEC block, 6 iterations) on Polar(64,32)
python X_Main.py --gpus=0 --code_type=POLAR --code_n=64 --code_k=32 \
    --block_type=eec --N_dec=1 --T_iters=6 --d_model=32 --h=8 --feedback_mode=none --early_exit

# R-ECCT (two-layer ECCT block, 5 iterations) on BCH(63,51)
python X_Main.py --gpus=0 --code_type=BCH --code_n=63 --code_k=51 \
    --block_type=ecct --N_dec=2 --T_iters=5 --d_model=32 --h=8 --feedback_mode=none --early_exit

# Original ECCT baseline (authors' code)
python Main.py --gpus=0 --code_type=POLAR --code_n=64 --code_k=32 --N_dec=6 --d_model=32 --h=8

# Paired early-exit evaluation, timing and FLOPs of a trained run
python X_Eval.py --run Results_RECCT/<run> --code_type POLAR --code_n 64 --code_k 32 \
    --gpus 0 --ebno 4 5 6 --time_batch_sizes 256 1024 8192 32768

# Tables
python tools/harvest_results.py --out figs
python tools/aggregate_eval.py --results_dir Results_RECCT --stock_dir Results_ECCT --out figs_rebuttal
```

Main options of `X_Main.py`:

| Option | Meaning |
|---|---|
| `--block_type ecct\|eec` | Iterated block: ECCT masked self-attention or EEC attention |
| `--N_dec`, `--T_iters` | Layers per block, number of iterations |
| `--merge_mode gated\|ungated\|none` | Evidence re-injection: gated (default), ungated, or none (plain weight tying) |
| `--no_deep_sup` | Loss on the final iterate only |
| `--early_exit` | Report early-exit decoding and average iterations at test time |
| `--feedback_mode none\|hard\|soft` | Decision feedback into the syndrome (ablation; not used in the main results) |
| `--seed` | Random seed |

Defaults follow the original ECCT protocol: 1000 epochs of 1000 batches of 128 words, Adam with a cosine
schedule from 1e-4, training on the all-zero codeword over 2–7 dB, test at 4/5/6 dB.

## Acknowledgement

The data pipeline, ECCT layers and code database come from the original ECCT implementation by
Choukroun and Wolf ([yoniLc/ECCT](https://github.com/yoniLc/ECCT)); the EEC attention follows the
Efficient Message-Passing Transformer.

## License

MIT (see `LICENSE`). The original ECCT files keep their MIT license (see `LICENSE-ECCT`).
