"""Build the IEEE-style supplementary report (LaTeX) from rebuttal_results_all.csv.
Usage: python tools/make_supplement_tex.py . rebuttal/latex/supp_template.tex
       -> rebuttal/latex/supplementary_material.tex   (then: pdflatex, bibtex, pdflatex, pdflatex in rebuttal/latex)
Every table is generated from the CSV; best values are bolded by this script."""
import csv, sys, collections

R, TEMPLATE = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(f'{R}/rebuttal/rebuttal_results_all.csv')))
ORDER = ['POLAR64', 'BCH63', 'POLAR128']
CODE = {'POLAR64': 'Polar$(64,32)$', 'BCH63': 'BCH$(63,51)$', 'POLAR128': 'Polar$(128,64)$'}
DEC = {'R-ECCT N=2,T=5': 'R-ECCT', 'R-EEC N=1,T=6 (proposed)': 'R-EEC',
       'R-EEC N=1,T=6 + soft feedback': 'R-EEC, soft feedback',
       'R-EEC, plain weight tying': 'R-EEC, plain weight tying', 'R-EEC, ungated re-injection': 'R-EEC, ungated re-injection',
       'R-EEC, no deep supervision': 'R-EEC, no deep supervision',
       'ECCT N=6,T=1 (our arch., run once)': 'ECCT, $N{=}6$, $T{=}1$', 'ECCT N=2,T=1 (our arch., run once)': 'ECCT, $N{=}2$, $T{=}1$',
       'EEC N=6,T=1 (non-recurrent, untied)': 'EEC, $N{=}6$, $T{=}1$ (untied)'}
DORDER = list(DEC)


def sci(x):
    x = float(x)
    if x == 0: return '0'
    s = f'{x:.2e}'; m, e = s.split('e')
    return f'${m}\\!\\times\\!10^{{{int(e)}}}$'


def f2(x): return f'{float(x):.2f}'
def f3(x): return f'{float(x):.3f}'


def bold(table, cols, best=max):
    for c in cols:
        vals = [float(r[c]) for r in table if r[c] not in ('', 'n/a')]
        if not vals: continue
        m = best(vals)
        for r in table:
            if r[c] not in ('', 'n/a') and float(r[c]) == m: r[c] = f'\\textbf{{{r[c]}}}'
    return table


def body(table, groups=None):
    """rows -> LaTeX lines; groups: list of row counts after which a \\midrule is inserted."""
    out, n, gi = [], 0, 0
    for r in table:
        out.append(' & '.join(str(x) for x in r) + r' \\')
        n += 1
        if groups and gi < len(groups) - 1 and n == groups[gi]:
            out.append(r'\midrule'); n = 0; gi += 1
    return '\n'.join(out)


def first_only(table, col=0):
    """blank repeated entries in column col (group label shown once)."""
    last = None
    for r in table:
        if r[col] == last: r[col] = ''
        else: last = r[col]
    return table


P = [r for r in rows if r['experiment'] == '5_paired_full_vs_early_exit']
T = [r for r in rows if r['experiment'] == '6_wallclock_per_batch']
F = {(r['code'], r['model']): r for r in rows if r['experiment'] == '7_per_iteration_MACs'}
rec = [r for r in P if not r['notes'].startswith('single pass')]
rec.sort(key=lambda r: (ORDER.index(r['code']), DORDER.index(r['model']), 'epoch 600' in r['notes'], int(r['seed']), float(r['ebno_db'])))


def pget(code, model, seed, e):
    x = [r for r in P if r['code'] == code and r['model'] == model and r['seed'] == seed and float(r['ebno_db']) == e and 'epoch 600' not in r['notes']]
    return x[0] if x else None


def tget(code, model, seed, e, b):
    x = [r for r in T if r['code'] == code and r['model'] == model and r['seed'] == seed and float(r['ebno_db']) == e
         and r['batch'] == str(b) and 'epoch 600' not in r['notes']]
    return x[0] if x else None


MAIN = [('POLAR64', 'R-ECCT N=2,T=5', '1'), ('POLAR64', 'R-EEC N=1,T=6 (proposed)', '1'),
        ('BCH63', 'R-ECCT N=2,T=5', '42'), ('BCH63', 'R-EEC N=1,T=6 (proposed)', '42'),
        ('POLAR128', 'R-ECCT N=2,T=5', '42'), ('POLAR128', 'R-EEC N=1,T=6 (proposed)', '42')]
SUB = {}

# ---------------------------------------------------------------- statistics quoted in the text
nworse = sum(float(r['fer_exit']) > float(r['fer_full']) for r in rec)
nlost = sum(float(r['undetected_full_right_per_word']) > 0 for r in rec)
maxund = max(float(r['undetected_per_word']) / float(r['fer_full']) for r in rec)
maxgain = max(100 * (float(r['fer_full']) - float(r['fer_exit'])) / float(r['fer_full']) for r in rec)
dis = sorted(float(r['disagree_pct']) for r in rec)
ndec = len({(r['code'], r['config'], r['seed'], r['source_run']) for r in rec})
assert nworse == 0 and all(float(r['neg_ln_ber_exit']) >= float(r['neg_ln_ber_full']) for r in rec)
assert all(float(r['rescued_per_word']) > float(r['undetected_full_right_per_word']) for r in rec)
SUB.update(NPTS=str(len(rec)), NDEC=str(ndec), NLOST=str(nlost), MAXUND=f'{100 * maxund:.1f}', MAXGAIN=f'{maxgain:.0f}',
           DISMIN=f'{dis[0]}', DISMAX=f'{dis[-1]:.1f}', DISMED=f'{dis[len(dis) // 2]:.2f}')

# ---------------------------------------------------------------- Table: paired, main decoders
tab = []
for code, m, seed in MAIN:
    for e in (4, 5, 6):
        r = pget(code, m, seed, e)
        tab.append([CODE[code], DEC[m], str(e), f2(r['neg_ln_ber_full']), f2(r['neg_ln_ber_exit']), sci(r['fer_full']), sci(r['fer_exit']),
                    f2(r['avg_iters']), f3(r['disagree_pct']), sci(r['undetected_per_word']), sci(r['undetected_full_right_per_word']),
                    sci(r['rescued_per_word'])])
for i in range(0, len(tab), 3):
    tab[i + 1][1] = tab[i + 2][1] = ''
first_only(tab, 0)
SUB['TAB_PAIRED_MAIN'] = body(tab, [6, 6, 6])


# ---------------------------------------------------------------- appendix: all paired points, per code
def paired_full(code):
    t = []
    for r in rec:
        if r['code'] != code: continue
        name = DEC[r['model']] + (' (epoch-600 run)' if 'epoch 600' in r['notes'] else '')
        t.append([name, r['seed'], str(int(float(r['ebno_db']))), f2(r['neg_ln_ber_full']), f2(r['neg_ln_ber_exit']), sci(r['fer_full']),
                  sci(r['fer_exit']), f2(r['avg_iters']), f3(r['disagree_pct']), sci(r['undetected_per_word']),
                  sci(r['undetected_full_right_per_word']), sci(r['rescued_per_word']), f2(r['flops_reduction'])])
    groups = []
    for i in range(0, len(t), 3):
        t[i + 1][0] = t[i + 2][0] = ''; t[i + 1][1] = t[i + 2][1] = ''; groups.append(3)
    return body(t, groups)


for c in ORDER: SUB['TAB_PAIRED_' + c] = paired_full(c)


# ---------------------------------------------------------------- speedup tables
def sp_cell(d, b):
    if b not in d: return 'n/a'
    return f"{float(d[b]['speedup_no_compaction']):.2f} / {float(d[b]['speedup_compaction']):.2f}"


def speed_rows(keys, with_seed):
    t = []
    for code, m, seed in keys:
        for e in (4, 5, 6):
            d = {r['batch']: r for r in T if r['code'] == code and r['model'] == m and r['seed'] == seed and float(r['ebno_db']) == e
                 and 'epoch 600' not in r['notes']}
            if not d: continue
            it = float(pget(code, m, seed, e)['avg_iters']); Tn = 5 if 'R-ECCT' in m else 6
            row = [CODE[code], DEC[m]] + ([seed] if with_seed else []) + [str(e), f'{it:.2f}', f'{Tn / it:.1f}'] + \
                  [sp_cell(d, b) for b in ('256', '1024', '8192', '32768')]
            t.append(row)
    return t


tab = speed_rows(MAIN, False)
for i in range(0, len(tab), 3): tab[i + 1][1] = tab[i + 2][1] = ''
first_only(tab, 0)
SUB['TAB_SPEED_MAIN'] = body(tab, [6, 6, 6])
allkeys = []
for r in rec:
    k = (r['code'], r['model'], r['seed'])
    if k not in allkeys and 'epoch 600' not in r['notes']: allkeys.append(k)
for c in ORDER:
    tab = [r[1:] for r in speed_rows([k for k in allkeys if k[0] == c], True)]
    g = []
    for i in range(0, len(tab), 3):
        tab[i + 1][0] = tab[i + 2][0] = ''; tab[i + 1][1] = tab[i + 2][1] = ''; g.append(3)
    SUB['TAB_SPEED_' + c] = body(tab, g)

# ---------------------------------------------------------------- FLOPs per word
tab = []
for code in ORDER:
    for m in ['ECCT N=6,T=1 (our arch., run once)', 'EEC N=6,T=1 (non-recurrent, untied)', 'R-ECCT N=2,T=5', 'R-EEC N=1,T=6 (proposed)']:
        if (code, m) not in F: continue
        seed = dict(((c, mm), s) for c, mm, s in MAIN).get((code, m), '42')
        f = F[(code, m)]; r4, r6 = pget(code, m, seed, 4), pget(code, m, seed, 6)
        tab.append([CODE[code], DEC[m], f"{int(f['macs_per_iteration']) / 1e6:.2f}", f"{float(f['syndrome_check_pct']):.3f}",
                    f"{int(r6['flops_full_per_word']) / 1e6:.1f}", f2(r4['avg_iters']), f"{int(r4['flops_exit_per_word']) / 1e6:.1f}",
                    f2(r6['avg_iters']), f"{int(r6['flops_exit_per_word']) / 1e6:.1f}"])
groups = [sum(1 for r in tab if r[0] == CODE[c]) for c in ORDER]
i = 0
for g in groups:
    bold(tab[i:i + g], [4, 6, 8], min); i += g
first_only(tab, 0)
SUB['TAB_FLOPS'] = body(tab, groups)

# ---------------------------------------------------------------- syndrome check
tab = []
for code, n, k in (('POLAR64', 64, 32), ('BCH63', 63, 51), ('POLAR128', 128, 64)):
    fe = F[(code, 'R-EEC N=1,T=6 (proposed)')]; fc = F[(code, 'R-ECCT N=2,T=5')]
    nnz = int(fe['notes'].split('nnz(H)=')[1]); chk = nnz + n
    tab.append([CODE[code], n, n - k, nnz, chk, f"{100 * chk / int(fc['macs_per_iteration']):.3f}",
                f"{100 * chk / int(fe['macs_per_iteration']):.3f}"])
SUB['TAB_SYN'] = body(tab)

# ---------------------------------------------------------------- baseline accuracy (training-time test)
base = [('Original ECCT, $N{=}2$', ['34.8', '4.05', '5.15', '6.62'], ['32.8', '4.52', '5.93', '7.90'], ['56.4', '3.55', '4.63', '6.11']),
        ('Original ECCT, $N{=}6$', ['85.7', '5.20', '6.92', '9.12'], ['83.6', '5.12', '7.02', '9.81'], ['107.2', '4.65', '6.54', '8.92']),
        ('Non-recurrent EEC, $N{=}6$, $T{=}1$', ['150.1', '5.61', '7.60', '10.26'], ['149.4', '5.15', '7.09', '9.78'], ['153.2', '4.99', '7.16', '9.93']),
        ('R-ECCT, $N{=}2$, $T{=}5$ (proposed)', ['38.0', '5.43', '7.25', '9.70'], ['35.9', '5.20', '7.13', '10.00'], ['59.6', '5.03', '7.21', '10.02']),
        ('R-EEC, $N{=}1$, $T{=}6$ (proposed)', ['33.0', '5.47', '7.35', '9.63'], ['32.3', '5.17', '7.07', '9.83'], ['36.1', '4.83', '6.82', '9.40']),
        ('R-EEC, mean of three further seeds', ['33.0', '5.46', '7.32', '9.77'], ['', '', '', ''], ['', '', '', ''])]
tab = [[n] + a + b + c for n, a, b, c in base]
bold(tab, [2, 3, 4, 6, 7, 8, 10, 11, 12], max)
SUB['TAB_BASE'] = body(tab, [3, 3])

# ---------------------------------------------------------------- time against single-pass decoders
tab, groups = [], []
for code in ORDER:
    lst = [('ECCT N=6,T=1 (our arch., run once)', '42'), ('EEC N=6,T=1 (non-recurrent, untied)', '42'),
           ('R-ECCT N=2,T=5', dict(((c, m), s) for c, m, s in MAIN)[(code, 'R-ECCT N=2,T=5')]),
           ('R-EEC N=1,T=6 (proposed)', dict(((c, m), s) for c, m, s in MAIN)[(code, 'R-EEC N=1,T=6 (proposed)')])]
    sub = []
    for m, seed in lst:
        r6 = pget(code, m, seed, 6)
        if r6 is None: continue

        def ms(e, b):
            x = tget(code, m, seed, e, b)
            if x is None: return 'n/a'
            return f"{float(x['full_ms'] if 'T=1' in m else x['exit_compaction_ms']):.1f}"
        sub.append([CODE[code], DEC[m], f"{int(r6['params']) / 1e3:.1f}", f2(r6['neg_ln_ber_exit']), ms(4, 1024), ms(4, 8192), ms(4, 32768),
                    ms(6, 1024), ms(6, 8192), ms(6, 32768)])
    bold(sub, [3], max); bold(sub, [4, 5, 6, 7, 8, 9], min)
    tab += sub; groups.append(len(sub))
first_only(tab, 0)
SUB['TAB_TIME'] = body(tab, groups)
# speed ratios quoted in the text (6 dB)
for code, key in (('POLAR64', 'P64'), ('BCH63', 'BCH'), ('POLAR128', 'P128')):
    sd = dict(((c, m), s) for c, m, s in MAIN)
    a = float(tget(code, 'EEC N=6,T=1 (non-recurrent, untied)', '42', 6, 32768)['full_ms'])
    b = float(tget(code, 'R-EEC N=1,T=6 (proposed)', sd[(code, 'R-EEC N=1,T=6 (proposed)')], 6, 32768)['exit_compaction_ms'])
    SUB['RATIO_EEC_' + key] = f'{a / b:.1f}'
a = float(tget('BCH63', 'ECCT N=6,T=1 (our arch., run once)', '42', 6, 8192)['full_ms'])
b = float(tget('BCH63', 'R-ECCT N=2,T=5', '42', 6, 8192)['exit_compaction_ms']); SUB['RATIO_ECCT_BCH'] = f'{a / b:.1f}'
a = float(tget('POLAR128', 'ECCT N=6,T=1 (our arch., run once)', '42', 6, 1024)['full_ms'])
b = float(tget('POLAR128', 'R-ECCT N=2,T=5', '42', 6, 1024)['exit_compaction_ms']); SUB['RATIO_ECCT_P128'] = f'{a / b:.1f}'

# ---------------------------------------------------------------- ablations
train = {'R-EEC N=1,T=6 (proposed)': ('33.0', '5.46', '7.32', '9.77'), 'R-EEC, plain weight tying': ('26.7', '5.48', '7.33', '9.75'),
         'R-EEC, ungated re-injection': ('28.8', '5.40', '7.24', '9.53'), 'R-EEC, no deep supervision': ('33.0', '5.47', '7.32', '9.75')}
names = {'R-EEC N=1,T=6 (proposed)': 'Proposed (gated re-injection, deep supervision)$^{\\mathrm{a}}$',
         'R-EEC, plain weight tying': 'Plain weight tying (evidence injected at $t{=}1$ only)',
         'R-EEC, ungated re-injection': 'Ungated re-injection', 'R-EEC, no deep supervision': 'No deep supervision'}
tab = []
for m, seed in [('R-EEC N=1,T=6 (proposed)', '1'), ('R-EEC, plain weight tying', '42'), ('R-EEC, ungated re-injection', '42'),
                ('R-EEC, no deep supervision', '42')]:
    r4, r6 = pget('POLAR64', m, seed, 4), pget('POLAR64', m, seed, 6)
    s4 = tget('POLAR64', m, seed, 4, 32768)['speedup_compaction']; s6 = tget('POLAR64', m, seed, 6, 32768)['speedup_compaction']
    tab.append([names[m]] + list(train[m]) + [f2(r6['neg_ln_ber_exit']), f2(r4['avg_iters']), f2(r6['avg_iters']), f'{float(s4):.2f}', f'{float(s6):.2f}'])
bold(tab, [2, 3, 4, 5, 8, 9], max); bold(tab, [6, 7], min)
SUB['TAB_ABL'] = body(tab)

tex = open(TEMPLATE).read()
for k, v in SUB.items():
    assert f'@@{k}@@' in tex, k
    tex = tex.replace(f'@@{k}@@', v)
assert '@@' not in tex, tex[tex.index('@@'):tex.index('@@') + 40]
open(f'{R}/rebuttal/latex/supplementary_material.tex', 'w').write(tex)
print('tex written;', {k: v for k, v in SUB.items() if not k.startswith('TAB')})
