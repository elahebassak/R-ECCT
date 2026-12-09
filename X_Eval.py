"""
X_Eval.py  --  paired evaluation of a trained recurrent decoder (rebuttal).

For ONE trained run directory this script answers, on identical received
words and the identical trained weights:

  (A) Does syndrome-gated early exit change BER/FER?   [reviewers 9F30-1, 8977-1]
      - BER / FER with the full iteration budget T  (forward())
      - BER / FER with early exit                  (forward_early_exit())
      - per-word disagreement rate (early-exit decision != full-budget decision)
      - undetected errors: words that exited early (zero syndrome) but are
        wrong; split into "full budget would have been right" vs "also wrong"
      - rescued errors: words where early exit is right and full budget wrong
      - full-budget decisions that are valid-but-wrong codewords
  (B) What does early exit cost/save in REAL time?    [reviewers 9F30-2, 8977-2]
      - GPU (or CPU) wall-clock per batch and per word for
          full budget / early exit WITH batch compaction / early exit WITHOUT
  (C) FLOP accounting per iteration for every module incl. the syndrome
      check, and the expected per-word FLOPs under early exit.

Usage (from the folder that holds X_Model.py and Codes_DB/):
  python X_Eval.py --run Results_RECCT/<run_dir> \
      --code_type POLAR --code_n 64 --code_k 32 --gpus 0 \
      --ebno 4 5 6 --min_fer 100 --min_words 100000 \
      --time_batch_sizes 256 1024 --out eval_<tag>.json

Writes a JSON (all numbers) and prints a compact table. Nothing here changes
training; it only loads 'best_model' from the run dir.
"""
import os, sys, json, time, math, argparse, random
import numpy as np
import torch
from torch.utils.data import DataLoader

from X_Codes import (bin_to_sign, sign_to_bin, EbN0_to_std,
                     Get_Generator_and_Parity, hard_decision,
                     hard_syndrome_bin)
import X_Model  # noqa: F401  (needed so torch.load can unpickle the classes)
from X_Main import ECC_Dataset, set_seed


# ----------------------------------------------------------------------------
def load_run(run_dir, device):
    path = os.path.join(run_dir, 'best_model')
    try:
        model = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # older torch without weights_only kwarg
        model = torch.load(path, map_location=device)
    model.to(device).eval()
    return model


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def model_config(model, code):
    """Best-effort description of the loaded model for the FLOP table."""
    is_eec = model.__class__.__name__.startswith('Recurrent_EEC')
    if is_eec:
        d = model.mag_embed.shape[1]
        N_dec = len(model.block.pairs)
        h = model.block.pairs[0].m_layer.attn.h
    else:
        d = model.src_embed.shape[1]
        N_dec = len(model.block.layers)
        h = model.block.layers[0].self_attn.h
    mm = getattr(model, 'merge_mode', 'gated')
    merges = [mod for name, mod in model.named_modules()
              if mod.__class__.__name__ == 'GatedMerge']
    unused = 0
    if mm == 'none':
        unused = sum(p.numel() for mg in merges for p in mg.parameters())
    elif mm == 'ungated':
        unused = sum(p.numel() for mg in merges for p in mg.W_g.parameters())
    return dict(block_type='eec' if is_eec else 'ecct', d=d, N_dec=N_dec, h=h,
                T=int(model.T_iters), n=code.n, k=code.k, merge_mode=mm,
                deep_sup=bool(getattr(model, 'deep_sup', True)),
                params=count_params(model),
                params_used=count_params(model) - unused)


# ----------------------------------------------------------------------------
def flop_table(cfg, H, src_mask=None):
    """Multiply-accumulate counts PER ITERATION, per received word, for each
    module; FLOPs = 2*MACs. Attention costs are counted on the mask / parity
    support only (the sparse products that are actually executed)."""
    n, k, d, h, N = cfg['n'], cfg['k'], cfg['d'], cfg['h'], cfg['N_dec']
    m = n - k
    Ns = n + m
    nnzH = int((H > 0).sum().item())
    rows = {}
    if cfg['block_type'] == 'eec':
        # one pair-block = M-update (src S len m, tgt M len n) + S-update
        def eec_update(Lsrc, Ltgt):
            qk = 2 * Lsrc * d * d                 # W_Q, W_K
            glob = Lsrc * d                       # pooled query + softmax
            proj = nnzH * (d // h) * h            # P K^i over all heads
            bcast = Ltgt * d                      # rank-one product
            wo = Ltgt * d * d                     # W_O
            ffn = 8 * Ltgt * d * d                # d->4d->d
            norms = 3 * (Lsrc + Ltgt) * d
            return qk + glob + proj + bcast + wo + ffn + norms
        per_pair = eec_update(m, n) + eec_update(n, m)
        rows['block (N_dec pair-blocks)'] = N * per_pair
        rows['gated merge (both streams)'] = 3 * Ns * d * d
        rows['readout (H^T S, linear)'] = nnzH * d + n * d + 2 * Ns * d
    else:
        nnzM = int((~src_mask).sum().item()) if src_mask is not None else Ns * Ns
        per_layer = 4 * Ns * d * d + 2 * nnzM * (d // h) * h + 8 * Ns * d * d \
                    + 4 * Ns * d
        rows['block (N_dec masked-attn layers)'] = N * per_layer
        rows['gated merge'] = 3 * Ns * d * d
        rows['readout (d->1, then 2n-k -> n)'] = Ns * d + Ns * n
    rows['embedding'] = Ns * d
    rows['syndrome check (H x_hat)'] = nnzH + n   # XOR-adds + hard decision
    total = sum(rows.values())
    return rows, total, nnzH


# ----------------------------------------------------------------------------
def evaluate_paired(model, code, device, ebno, min_fer, min_words,
                    batch_size, seed):
    set_seed(seed)
    std = EbN0_to_std(ebno, code.k / code.n)
    ds = ECC_Dataset(code, [std], len=batch_size, zero_cw=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    H = model.pc_matrix_f
    T = int(model.T_iters)
    acc = dict(words=0, bits=0,
               bit_err_full=0, bit_err_exit=0, frame_err_full=0,
               frame_err_exit=0, disagree=0, exited_early=0, iters_sum=0,
               undetected_exit_wrong=0, undetected_exit_wrong_full_right=0,
               exit_right_full_wrong=0, full_valid_but_wrong=0)
    while True:
        m_, x, z, y, mag, syn = next(iter(dl))
        x, y, mag, syn = x.to(device), y.to(device), mag.to(device), syn.to(device)
        with torch.no_grad():
            z_full = model(mag, syn, y=y)[-1]
            z_exit, iters = model.forward_early_exit(mag, syn, y, compact=True)
        xh_full = hard_decision(z_full, y)
        xh_exit = hard_decision(z_exit, y)
        err_full = (xh_full != x)
        err_exit = (xh_exit != x)
        fe_full = err_full.any(1)
        fe_exit = err_exit.any(1)
        early = iters < T
        disagree = (xh_full != xh_exit).any(1)
        valid_full = hard_syndrome_bin(xh_full, H).sum(1) == 0
        B = x.size(0)
        acc['words'] += B
        acc['bits'] += B * code.n
        acc['bit_err_full'] += int(err_full.sum())
        acc['bit_err_exit'] += int(err_exit.sum())
        acc['frame_err_full'] += int(fe_full.sum())
        acc['frame_err_exit'] += int(fe_exit.sum())
        acc['disagree'] += int(disagree.sum())
        acc['exited_early'] += int(early.sum())
        acc['iters_sum'] += int(iters.sum())
        acc['undetected_exit_wrong'] += int((early & fe_exit).sum())
        acc['undetected_exit_wrong_full_right'] += int((early & fe_exit & ~fe_full).sum())
        acc['exit_right_full_wrong'] += int((~fe_exit & fe_full).sum())
        acc['full_valid_but_wrong'] += int((valid_full & fe_full).sum())
        done_fer = min(acc['frame_err_full'], acc['frame_err_exit']) >= min_fer
        if (done_fer and acc['words'] >= min_words) or acc['words'] >= 2_000_000:
            break
    W = acc['words']
    out = dict(
        ebno=ebno, words=W, T=T,
        ber_full=acc['bit_err_full'] / acc['bits'],
        ber_exit=acc['bit_err_exit'] / acc['bits'],
        fer_full=acc['frame_err_full'] / W,
        fer_exit=acc['frame_err_exit'] / W,
        avg_iters=acc['iters_sum'] / W,
        frac_exited_early=acc['exited_early'] / W,
        frac_disagree=acc['disagree'] / W,
        undetected_rate=acc['undetected_exit_wrong'] / W,
        undetected_full_would_be_right_rate=acc['undetected_exit_wrong_full_right'] / W,
        exit_rescued_rate=acc['exit_right_full_wrong'] / W,
        full_valid_but_wrong_rate=acc['full_valid_but_wrong'] / W,
    )
    out['neg_ln_ber_full'] = -math.log(max(out['ber_full'], 1e-12))
    out['neg_ln_ber_exit'] = -math.log(max(out['ber_exit'], 1e-12))
    return out


# ----------------------------------------------------------------------------
def time_modes(model, code, device, ebno, batch_sizes, repeats, seed):
    set_seed(seed + 1)
    std = EbN0_to_std(ebno, code.k / code.n)
    res = []
    sync = (lambda: torch.cuda.synchronize()) if device.type == 'cuda' else (lambda: None)
    for bs in batch_sizes:
        try:
            res.append(_time_one(model, code, device, ebno, std, bs, repeats, sync))
        except RuntimeError as ex:      # torch.OutOfMemoryError subclasses RuntimeError
            if 'out of memory' not in str(ex).lower():
                raise
            print(f'   [timing] EbN0={ebno} batch={bs}: CUDA OOM, batch size skipped')
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    return res


def _time_one(model, code, device, ebno, std, bs, repeats, sync):
    ds = ECC_Dataset(code, [std], len=bs, zero_cw=False)
    m_, x, z, y, mag, syn = next(iter(DataLoader(ds, batch_size=bs, num_workers=0)))
    y, mag, syn = y.to(device), mag.to(device), syn.to(device)
    modes = {
        'full_budget': lambda: model(mag, syn, y=y),
        'early_exit_compact': lambda: model.forward_early_exit(mag, syn, y, compact=True),
        'early_exit_naive': lambda: model.forward_early_exit(mag, syn, y, compact=False),
    }
    row = dict(ebno=ebno, batch_size=bs)
    with torch.no_grad():
        for name, fn in modes.items():
            for _ in range(3):      # warm-up
                fn()
            sync()
            ts = []
            for _ in range(repeats):
                t0 = time.perf_counter(); fn(); sync()
                ts.append(time.perf_counter() - t0)
            med = float(np.median(ts))
            row[name + '_ms_per_batch'] = 1e3 * med
            row[name + '_us_per_word'] = 1e6 * med / bs
        _, iters = model.forward_early_exit(mag, syn, y, compact=True)
        row['avg_iters_in_timed_batch'] = float(iters.float().mean())
        row['max_iters_in_timed_batch'] = int(iters.max())
    row['speedup_compact_vs_full'] = row['full_budget_ms_per_batch'] / row['early_exit_compact_ms_per_batch']
    row['speedup_naive_vs_full'] = row['full_budget_ms_per_batch'] / row['early_exit_naive_ms_per_batch']
    return row


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='Results_RECCT/<run_dir>')
    ap.add_argument('--code_type', default='POLAR')
    ap.add_argument('--code_n', type=int, default=64)
    ap.add_argument('--code_k', type=int, default=32)
    ap.add_argument('--gpus', default='0')
    ap.add_argument('--ebno', type=float, nargs='+', default=[4, 5, 6])
    ap.add_argument('--min_fer', type=int, default=100)
    ap.add_argument('--min_words', type=int, default=100_000)
    ap.add_argument('--batch_size', type=int, default=2048)
    ap.add_argument('--time_batch_sizes', type=int, nargs='+', default=[256, 1024])
    ap.add_argument('--time_repeats', type=int, default=20)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    device = torch.device('cuda' if torch.cuda.is_available() and args.gpus != '-1' else 'cpu')

    class Code: pass
    code = Code(); code.n, code.k, code.code_type = args.code_n, args.code_k, args.code_type
    G, Hnp = Get_Generator_and_Parity(code)
    code.generator_matrix = torch.from_numpy(G).transpose(0, 1).long()
    code.pc_matrix = torch.from_numpy(Hnp).long()

    model = load_run(args.run, device)
    cfg = model_config(model, code)
    rows, total_macs, nnzH = flop_table(cfg, model.pc_matrix_f,
                                        getattr(model, 'src_mask', None))

    print(f'\n== {os.path.basename(args.run)}  [{device}]')
    print('   ', {k: v for k, v in cfg.items()})
    print(f'   nnz(H)={nnzH}; per-iteration MACs per word:')
    for k_, v in rows.items():
        print(f'      {k_:36s} {v:12,d}  ({100*v/total_macs:5.2f}%)')
    print(f'      {"TOTAL per iteration":36s} {total_macs:12,d}')

    paired = [evaluate_paired(model, code, device, e, args.min_fer,
                              args.min_words, args.batch_size, args.seed)
              for e in args.ebno]
    print('\n   paired evaluation (same weights, same received words):')
    print('   EbN0  words    -lnBER_full -lnBER_exit  FER_full   FER_exit   avg_it  early%  disagree%  undet(/word)  rescued(/word)')
    for p in paired:
        print(f"   {p['ebno']:4.1f} {p['words']:8d}   {p['neg_ln_ber_full']:6.2f}      {p['neg_ln_ber_exit']:6.2f}   "
              f"{p['fer_full']:.3e}  {p['fer_exit']:.3e}  {p['avg_iters']:5.2f}  {100*p['frac_exited_early']:5.1f}  "
              f"{100*p['frac_disagree']:7.3f}   {p['undetected_rate']:.2e}      {p['exit_rescued_rate']:.2e}")

    out_path = args.out or os.path.join(args.run, 'eval_paired.json')
    for p in paired:
        p['flops_full_per_word'] = 2 * total_macs * p['T']
        p['flops_exit_expected_per_word'] = 2 * total_macs * p['avg_iters']
    with open(out_path, 'w') as f:      # provisional save (timing still empty)
        json.dump(dict(run=args.run, device=str(device), config=cfg,
                       macs_per_iteration=rows, total_macs_per_iteration=total_macs,
                       nnzH=nnzH, paired=paired, timing=[]), f, indent=1)

    timing = []
    for e in args.ebno:
        timing += time_modes(model, code, device, e, args.time_batch_sizes,
                             args.time_repeats, args.seed)
    print('\n   wall-clock per batch (median of repeats):')
    print('   EbN0  bs    full[ms]  exit-compact[ms]  exit-naive[ms]  speedup(compact)  speedup(naive)  avg_it  max_it')
    for r in timing:
        print(f"   {r['ebno']:4.1f} {r['batch_size']:5d}  {r['full_budget_ms_per_batch']:8.2f}  "
              f"{r['early_exit_compact_ms_per_batch']:14.2f}  {r['early_exit_naive_ms_per_batch']:12.2f}  "
              f"{r['speedup_compact_vs_full']:14.2f}x {r['speedup_naive_vs_full']:13.2f}x  "
              f"{r['avg_iters_in_timed_batch']:5.2f}  {r['max_iters_in_timed_batch']:4d}")

    # expected per-word FLOPs under early exit (= avg_iters * per-iter)
    for p in paired:
        p['flops_full_per_word'] = 2 * total_macs * p['T']
        p['flops_exit_expected_per_word'] = 2 * total_macs * p['avg_iters']
        p['syndrome_check_share_of_iter_pct'] = 100 * rows['syndrome check (H x_hat)'] / total_macs

    gpu_name = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'
    out = dict(run=args.run, device=str(device), gpu_name=gpu_name, config=cfg,
               macs_per_iteration=rows, total_macs_per_iteration=total_macs,
               nnzH=nnzH, paired=paired, timing=timing, complete=True)
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=1)
    print(f'\n   wrote {out_path}')


if __name__ == '__main__':
    main()
