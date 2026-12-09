"""
harvest_results.py  (seed-aware)
Scrape every Results_RECCT/*/logging.txt produced by X_Main.py into CSVs and
(if matplotlib is available) render the paper figures:
  - BER vs Eb/N0            (semilog-y, one line per config, seeds averaged)
  - avg iterations vs Eb/N0 (early-exit latency, seeds averaged)

Seeds: each run's seed is read from the 'Namespace(... seed=NN ...)' line in
its own log, so repeated runs of one config with different --seed are kept
apart, aggregated to a geometric mean over seeds, and drawn with min/max
error bars. Config label, code, and params come from the run-dir name and the
'# of Parameters:' line. For each run the LAST 'Test BER' / 'Test avg
iterations' lines (final-epoch eval) are used.

Run from the folder containing Results_RECCT/ :
    python harvest_results.py --out figs
"""
import os
import re
import csv
import glob
import math
import argparse
from collections import defaultdict

PAIR = re.compile(r'(-?\d+)\s*:\s*([0-9.eE+-]+)')
SEED = re.compile(r'seed=(\d+)')
PARAMS = re.compile(r'# of Parameters:\s*(\d+)')


def parse_pairs(line):
    out = {}
    for ebno, val in PAIR.findall(line):
        try:
            out[int(ebno)] = float(val)
        except ValueError:
            pass
    return out


def config_from_dirname(name):
    parts = name.split('__')
    code_type = parts[0] if parts else name
    n = k = None
    if len(parts) >= 2:
        m = re.search(r'n_(\d+)_k_(\d+)', parts[1])
        if m:
            n, k = int(m.group(1)), int(m.group(2))
    cfg = parts[2] if len(parts) >= 3 else name
    return cfg, code_type, n, k


def last_line_starting(lines, prefix):
    hit = None
    for ln in lines:
        if ln.strip().startswith(prefix):
            hit = ln
    return hit


def harvest(results_dir):
    # key: (config, code_type, seed) -> record, keeping latest timestamp
    seen = {}
    for log in sorted(glob.glob(os.path.join(results_dir, '*', 'logging.txt'))):
        rundir = os.path.basename(os.path.dirname(log))
        cfg, code_type, n, k = config_from_dirname(rundir)
        with open(log, 'r', errors='ignore') as f:
            lines = f.readlines()
        text = ''.join(lines)
        params = int(PARAMS.search(text).group(1)) if PARAMS.search(text) else None
        seeds_in_log = sorted(set(int(s) for s in SEED.findall(text)))
        seed = seeds_in_log[0] if seeds_in_log else 42
        if len(seeds_in_log) > 1:
            print(f'[WARN] folder collision: {rundir} contains >1 job '
                  f'(seeds {seeds_in_log}); its logging.txt is interleaved and '
                  f'this record may mis-attribute seed/BER. Re-run these '
                  f'(config,seed) points with the patched X_Main for a clean '
                  f'result.')
        ber_line = last_line_starting(lines, 'Test BER')
        it_line = last_line_starting(lines, 'Test avg iterations')
        if ber_line is None:
            print(f'[skip] no Test BER line yet in {rundir}')
            continue
        ber = parse_pairs(ber_line[len('Test BER'):])
        iters = parse_pairs(it_line[len('Test avg iterations'):]) if it_line else {}
        # run timestamp: parse DD_MM_YYYY_HH_MM_SS so newest-run selection is
        # chronological (a plain string compare sorts day-first dates wrongly)
        tm = re.search(r'(\d{2}_\d{2}_\d{4}_\d{2}_\d{2}_\d{2})', rundir)
        if tm:
            from datetime import datetime
            ts = datetime.strptime(tm.group(1), '%d_%m_%Y_%H_%M_%S')
        else:
            ts = rundir.split('__')[-1]
        key = (cfg, code_type, n, k, seed)
        rec = dict(config=cfg, code_type=code_type, n=n, k=k, params=params,
                   seed=seed, ber=ber, iters=iters, ts=ts)
        if key not in seen or ts > seen[key]['ts']:
            seen[key] = rec
    return list(seen.values())


def write_per_seed_csv(records, path):
    cols = ['config', 'code_type', 'n', 'k', 'params', 'seed',
            'ebno', 'ber', 'avg_iters']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(records, key=lambda r: (r['code_type'], r['config'],
                                                r['seed'])):
            for ebno in sorted(r['ber']):
                w.writerow(dict(config=r['config'], code_type=r['code_type'],
                                n=r['n'], k=r['k'], params=r['params'],
                                seed=r['seed'], ebno=ebno,
                                ber=r['ber'][ebno],
                                avg_iters=r['iters'].get(ebno, '')))
    print(f'[csv]  {path}  ({len(records)} runs)')


def aggregate(records):
    """(config, code_type, n, k) -> {params, ebno -> (ber_gmean, ber_min,
    ber_max, it_mean, nseeds)} across seeds. Keyed on (n, k) as well so codes
    of the same family but different length (e.g. POLAR64 vs POLAR128) are
    NEVER merged."""
    groups = defaultdict(list)
    for r in records:
        groups[(r['config'], r['code_type'], r['n'], r['k'])].append(r)
    agg = {}
    for key, recs in groups.items():
        ebnos = sorted(set().union(*[r['ber'].keys() for r in recs]))
        per = {}
        for e in ebnos:
            bers = [r['ber'][e] for r in recs if e in r['ber']]
            its = [r['iters'][e] for r in recs if e in r.get('iters', {})]
            gmean = math.exp(sum(math.log(b) for b in bers) / len(bers))
            per[e] = dict(ber_gmean=gmean, ber_min=min(bers), ber_max=max(bers),
                          it_mean=(sum(its) / len(its)) if its else None,
                          nseeds=len(bers))
        agg[key] = dict(params=recs[0]['params'], per=per)
    return agg


def write_aggregate_csv(agg, path):
    cols = ['config', 'code_type', 'n', 'k', 'params', 'ebno', 'nseeds',
            'ber_gmean', 'ber_min', 'ber_max', 'avg_iters_mean']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for (cfg, code, n, k), d in sorted(agg.items(),
                                           key=lambda kv: (kv[0][1], kv[0][2],
                                                           kv[0][0])):
            for e in sorted(d['per']):
                p = d['per'][e]
                w.writerow(dict(config=cfg, code_type=code, n=n, k=k,
                                params=d['params'], ebno=e, nseeds=p['nseeds'],
                                ber_gmean=f"{p['ber_gmean']:.3e}",
                                ber_min=f"{p['ber_min']:.3e}",
                                ber_max=f"{p['ber_max']:.3e}",
                                avg_iters_mean=('' if p['it_mean'] is None
                                                else f"{p['it_mean']:.2f}")))
    print(f'[csv]  {path}')


def make_plots(agg, outdir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f'[plot] matplotlib unavailable ({e}); CSVs written, skipping '
              f'plots. On Alliance clusters: module load scipy-stack')
        return
    # one figure per (code_type, n, k)  -- never merge lengths
    code_keys = sorted({(code, n, k) for (_, code, n, k) in agg})
    for (code, n, k) in code_keys:
        clabel = f"{code}({n},{k})"
        fname = f"{code}{n}"
        items = sorted([(cfg, d) for (cfg, c, nn, kk), d in agg.items()
                        if (c, nn, kk) == (code, n, k)])
        # BER
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        for cfg, d in items:
            xs = sorted(d['per'])
            ys = [d['per'][e]['ber_gmean'] for e in xs]
            lo = [max(0.0, d['per'][e]['ber_gmean'] - d['per'][e]['ber_min'])
                  for e in xs]
            hi = [max(0.0, d['per'][e]['ber_max'] - d['per'][e]['ber_gmean'])
                  for e in xs]
            ns = max(d['per'][e]['nseeds'] for e in xs)
            lbl = f"{cfg} ({d['params']//1000}k" + (
                f", {ns}s)" if ns > 1 else ")")
            ax.errorbar(xs, ys, yerr=[lo, hi] if ns > 1 else None,
                        marker='o', capsize=3, label=lbl)
        ax.set_yscale('log')
        ax.set_xlabel('Eb/N0 (dB)')
        ax.set_ylabel('BER')
        ax.set_title(f'BER vs Eb/N0 — {clabel}')
        ax.grid(True, which='both', ls=':', alpha=0.5)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = os.path.join(outdir, f'ber_vs_snr_{fname}.png')
        fig.savefig(p, dpi=150)
        print(f'[plot] {p}')
        # iterations
        if any(d['per'][e]['it_mean'] is not None
               for _, d in items for e in d['per']):
            fig, ax = plt.subplots(figsize=(7.5, 5.5))
            for cfg, d in items:
                xs = [e for e in sorted(d['per'])
                      if d['per'][e]['it_mean'] is not None]
                if not xs:
                    continue
                ys = [d['per'][e]['it_mean'] for e in xs]
                ax.plot(xs, ys, marker='s', label=cfg)
            ax.set_xlabel('Eb/N0 (dB)')
            ax.set_ylabel('avg. decoding iterations (early exit)')
            ax.set_title(f'Average iterations vs Eb/N0 — {clabel}')
            ax.grid(True, ls=':', alpha=0.5)
            ax.legend(fontsize=8)
            fig.tight_layout()
            p = os.path.join(outdir, f'avg_iters_vs_snr_{fname}.png')
            fig.savefig(p, dpi=150)
            print(f'[plot] {p}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results_dir', default='Results_RECCT')
    ap.add_argument('--out', default='.')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    records = harvest(args.results_dir)
    if not records:
        print('No completed runs found (no Test BER lines yet).')
        return
    write_per_seed_csv(records, os.path.join(args.out, 'results_per_seed.csv'))
    agg = aggregate(records)
    write_aggregate_csv(agg, os.path.join(args.out, 'results_aggregate.csv'))
    # console table
    print()
    for (cfg, code, n, k), d in sorted(agg.items(),
                                       key=lambda kv: (kv[0][1], kv[0][2],
                                                       kv[0][0])):
        es = sorted(d['per'])
        bers = ' '.join(f"{d['per'][e]['ber_gmean']:.2e}" for e in es)
        ns = max(d['per'][e]['nseeds'] for e in es)
        print(f"{code+str(n):9s} {cfg:24s} {str(d['params']):>7} "
              f"{ns}seed {bers}")
    make_plots(agg, args.out)


if __name__ == '__main__':
    main()
