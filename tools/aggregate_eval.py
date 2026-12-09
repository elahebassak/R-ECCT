"""
aggregate_eval.py -- collect rebuttal evidence into tables.

Inputs
  Results_RECCT/<run>/eval_paired.json   (written by X_Eval.py)
  Results_RECCT/<run>/logging.txt        (config, seed)
  Results_ECCT/<run>/logging.txt         (stock ECCT baselines from Main.py;
                                          final 'Test BER'/'Test FER' lines)
Outputs (in --out)
  paired_table.csv     : per run x EbN0: -lnBER full/exit, FER full/exit,
                         avg iters, early%, disagree%, undetected, rescued
  timing_table.csv     : per run x EbN0 x batch: ms/batch for 3 modes, speedups
  flops_table.csv      : per run: per-iteration MACs by module, syndrome share
  stock_ecct.csv       : stock ECCT baselines (-lnBER, FER) by code / N
  rebuttal_tables.md   : the same, rendered as markdown for pasting
"""
import os, re, csv, glob, json, math, argparse
from collections import defaultdict

PAIR = re.compile(r'(-?\d+)\s*:\s*([0-9.eE+-]+)')


def cfg_tag(run_dir):
    parts = os.path.basename(run_dir.rstrip('/')).split('__')
    code = parts[0]; m = re.search(r'n_(\d+)_k_(\d+)', parts[1]) if len(parts) > 1 else None
    n, k = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    tag = parts[2] if len(parts) > 2 else ''
    seed = 42
    lp = os.path.join(run_dir, 'logging.txt')
    if os.path.exists(lp):
        t = open(lp, errors='ignore').read()
        sm = re.search(r'seed=(\d+)', t)
        if sm: seed = int(sm.group(1))
    return f'{code}{n}', tag, seed


def collect_paired(results_dir):
    rows, timing, flops = [], [], []
    for jp in sorted(glob.glob(os.path.join(results_dir, '*', 'eval_paired.json'))):
        run = os.path.dirname(jp)
        code, tag, seed = cfg_tag(run)
        J = json.load(open(jp))
        c = J['config']
        for p in J['paired']:
            rows.append(dict(code=code, config=tag, seed=seed, run=os.path.basename(run),
                             params=c['params'], params_used=c.get('params_used', c['params']),
                             T=p['T'], ebno=p['ebno'], words=p['words'],
                             neg_ln_ber_full=round(p['neg_ln_ber_full'], 2),
                             neg_ln_ber_exit=round(p['neg_ln_ber_exit'], 2),
                             fer_full=f"{p['fer_full']:.3e}", fer_exit=f"{p['fer_exit']:.3e}",
                             avg_iters=round(p['avg_iters'], 2),
                             early_pct=round(100 * p['frac_exited_early'], 1),
                             disagree_pct=round(100 * p['frac_disagree'], 3),
                             undetected_per_word=f"{p['undetected_rate']:.2e}",
                             undetected_full_right_per_word=f"{p['undetected_full_would_be_right_rate']:.2e}",
                             rescued_per_word=f"{p['exit_rescued_rate']:.2e}",
                             full_valid_but_wrong_per_word=f"{p['full_valid_but_wrong_rate']:.2e}",
                             flops_full_per_word=int(p['flops_full_per_word']),
                             flops_exit_expected_per_word=int(p['flops_exit_expected_per_word'])))
        for t in J['timing']:
            timing.append(dict(code=code, config=tag, seed=seed, run=os.path.basename(run), device=J.get('gpu_name', J['device']),
                               ebno=t['ebno'], batch=t['batch_size'],
                               full_ms=round(t['full_budget_ms_per_batch'], 3),
                               exit_compact_ms=round(t['early_exit_compact_ms_per_batch'], 3),
                               exit_naive_ms=round(t['early_exit_naive_ms_per_batch'], 3),
                               speedup_compact=round(t['speedup_compact_vs_full'], 2),
                               speedup_naive=round(t['speedup_naive_vs_full'], 2),
                               avg_iters=round(t['avg_iters_in_timed_batch'], 2),
                               max_iters=t['max_iters_in_timed_batch']))
        fl = dict(code=code, config=tag, params=c['params'], nnzH=J['nnzH'],
                  total_macs_per_iter=J['total_macs_per_iteration'])
        for name, v in J['macs_per_iteration'].items():
            fl[name] = v
        fl['syndrome_check_pct'] = round(100 * J['macs_per_iteration']['syndrome check (H x_hat)'] / J['total_macs_per_iteration'], 3)
        flops.append(fl)
    return rows, timing, flops


def _stock_rows(text_lines, code, run, N, params):
    ber = fer = None
    for ln in text_lines:
        if ln.startswith('Test BER'): ber = ln
        if ln.startswith('Test FER'): fer = ln
    if not ber: return []
    bers = {int(a): float(b) for a, b in PAIR.findall(ber[len('Test BER'):])}
    fers = {int(a): float(b) for a, b in PAIR.findall(fer[len('Test FER'):])} if fer else {}
    return [dict(code=code, run=run, N_dec=N, params=params, ebno=e,
                 neg_ln_ber=round(-math.log(bers[e]), 2),
                 fer=f"{fers.get(e, float('nan')):.3e}") for e in sorted(bers)]


def collect_stock(stock_dir, stock_logs=''):
    """Stock ECCT baselines. Preferred source: the per-job slurm logs
    (stockECCT_<CODE><n>_N<N>_<jobid>.err; Main.py logs to stderr), because
    Main.py names its Results_ECCT folder by the start second only, so two jobs
    starting in the same second share one logging.txt. Such shared folders
    are detected (two 'Path to model/logs' lines) and skipped."""
    out, seen = [], set()
    for lp in sorted(glob.glob(stock_logs)) if stock_logs else []:
        m = re.search(r'stockECCT_([A-Z]+)(\d+)_N(\d+)_(\d+)\.(err|out)$', os.path.basename(lp))
        if not m: continue
        code, N = m.group(1) + m.group(2), int(m.group(3))
        t = open(lp, errors='ignore').read()
        if 'Test BER' not in t: continue
        pm = re.search(r'# of Parameters:\s*(\d+)', t)
        rows = _stock_rows(t.splitlines(), code, os.path.basename(lp), N, int(pm.group(1)) if pm else None)
        if rows and (code, N) not in seen:
            seen.add((code, N)); out += rows
    for lp in sorted(glob.glob(os.path.join(stock_dir, '*', 'logging.txt'))) if os.path.isdir(stock_dir) else []:
        run = os.path.basename(os.path.dirname(lp))
        t = open(lp, errors='ignore').read()
        if t.count('Path to model/logs') > 1:
            print(f'[WARN] {run}: two jobs share this folder (same start second); skipped, use the slurm logs')
            continue
        ns = re.search(r"N_dec=(\d+)", t); N = int(ns.group(1)) if ns else None
        pm = re.search(r'# of Parameters:\s*(\d+)', t)
        mm = re.search(r'n_(\d+)', run)
        if not mm: continue
        code = run.split('__')[0] + mm.group(1)
        if (code, N) in seen: continue
        rows = _stock_rows(t.splitlines(), code, run, N, int(pm.group(1)) if pm else None)
        if rows: seen.add((code, N)); out += rows
    out.sort(key=lambda r: (r['code'], r['N_dec'] or 0, r['ebno']))
    return out


def write_csv(rows, path):
    if not rows: return
    cols = []
    for r in rows:                      # union of keys, first-seen order
        cols += [c for c in r if c not in cols]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, restval=''); w.writeheader(); w.writerows(rows)
    print('[csv]', path, len(rows), 'rows')


def md_table(rows, cols, title):
    if not rows: return f'\n### {title}\n(none)\n'
    s = f'\n### {title}\n| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n'
    for r in rows:
        s += '| ' + ' | '.join(str(r.get(c, '')) for c in cols) + ' |\n'
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results_dir', default='Results_RECCT')
    ap.add_argument('--stock_dir', default='Results_ECCT')
    ap.add_argument('--out', default='figs_rebuttal')
    ap.add_argument('--stock_logs', default='stockECCT_*.err',
                    help='glob of slurm logs of the stock ECCT jobs')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, timing, flops = collect_paired(a.results_dir)
    stock = collect_stock(a.stock_dir, a.stock_logs)
    write_csv(rows, os.path.join(a.out, 'paired_table.csv'))
    write_csv(timing, os.path.join(a.out, 'timing_table.csv'))
    write_csv(flops, os.path.join(a.out, 'flops_table.csv'))
    write_csv(stock, os.path.join(a.out, 'stock_ecct.csv'))
    md = '# Rebuttal evidence tables\n'
    md += md_table(rows, ['code', 'config', 'seed', 'params_used', 'ebno', 'neg_ln_ber_full',
                          'neg_ln_ber_exit', 'fer_full', 'fer_exit', 'avg_iters', 'early_pct',
                          'disagree_pct', 'undetected_per_word', 'rescued_per_word'],
                   'Paired: full budget vs. early exit (same weights, same words)')
    md += md_table(timing, ['code', 'config', 'device', 'ebno', 'batch', 'full_ms',
                            'exit_compact_ms', 'exit_naive_ms', 'speedup_compact',
                            'speedup_naive', 'avg_iters', 'max_iters'],
                   'Wall-clock per batch')
    md += md_table(flops, ['code', 'config', 'params', 'nnzH', 'total_macs_per_iter',
                           'syndrome_check_pct'], 'Per-iteration MACs')
    md += md_table(stock, ['code', 'N_dec', 'params', 'ebno', 'neg_ln_ber', 'fer'],
                   'Stock ECCT baselines (original Main.py, no gates)')
    open(os.path.join(a.out, 'rebuttal_tables.md'), 'w').write(md)
    print('[md ]', os.path.join(a.out, 'rebuttal_tables.md'))
    print(md)


if __name__ == '__main__':
    main()
