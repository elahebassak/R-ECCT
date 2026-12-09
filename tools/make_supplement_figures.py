"""IEEE-style (Times, boxed axes) figures for the supplementary report.
Usage: python tools/make_supplement_figures.py <repo_root>
       -> <repo_root>/rebuttal/latex/figs/*.pdf (vector, for LaTeX) and <repo_root>/rebuttal/figs/*.png (for the README)
All data come from rebuttal/rebuttal_results_all.csv (+ the training-time table values printed in the report)."""
import csv, sys, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

R = sys.argv[1]
OUT = f'{R}/rebuttal/latex/figs'
os.makedirs(OUT, exist_ok=True)
rows = list(csv.DictReader(open(f'{R}/rebuttal/rebuttal_results_all.csv')))
PNG = f'{R}/rebuttal/figs'
os.makedirs(PNG, exist_ok=True)


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.pdf')
    fig.savefig(f'{PNG}/{name}.png', dpi=220)


BLUE, RED, PURPLE, BLACK, GRAY, LGRAY = '#0072BD', '#D95319', '#7E2F8E', '#000000', '#7F7F7F', '#BDBDBD'
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.linewidth': 0.6, 'axes.edgecolor': 'black',
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
    'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.minor.size': 1.8, 'ytick.minor.size': 1.8,
    'axes.grid': True, 'grid.color': '#B0B0B0', 'grid.linestyle': ':', 'grid.linewidth': 0.5, 'axes.axisbelow': True,
    'lines.linewidth': 1.2, 'lines.markersize': 5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'text.color': 'black', 'axes.labelcolor': 'black',
    'xtick.color': 'black', 'ytick.color': 'black', 'hatch.linewidth': 0.5})
CODE = {'POLAR64': 'Polar(64,32)', 'BCH63': 'BCH(63,51)', 'POLAR128': 'Polar(128,64)'}
ORDER = ['POLAR64', 'BCH63', 'POLAR128']
W2 = 7.16                                    # IEEE double-column text width (in)


def legend_box(fig, handles, ncol, y=-0.01):
    lg = fig.legend(handles=handles, loc='upper center', ncol=ncol, frameon=True, fancybox=False, edgecolor='black',
                    facecolor='white', bbox_to_anchor=(0.5, y), borderpad=0.5, columnspacing=1.4, handletextpad=0.5,
                    handlelength=2.2)
    lg.get_frame().set_linewidth(0.6)
    return lg


def P(code=None, model=None, seed=None, e=None, exp='5_paired_full_vs_early_exit', all_runs=False):
    out = []
    for r in rows:
        if r['experiment'] != exp or ('epoch 600' in r['notes'] and not all_runs): continue
        if code and r['code'] != code: continue
        if model and r['model'] != model: continue
        if seed and r['seed'] != seed: continue
        if e and float(r['ebno_db']) != float(e): continue
        out.append(r)
    return out


T = [r for r in rows if r['experiment'] == '6_wallclock_per_batch']
# decoder -> (colour, marker, line style)
STY = {'recct': (BLUE, 'o', '-'), 'reec': (RED, 's', '-'), 'ecct': (BLACK, '^', '--'), 'eec': (GRAY, 'D', '-.')}

# ---------------------------------------------------------------- Fig. 1: accuracy vs. size
base = {'POLAR64': [('ECCT $N{=}2$', 34.8, 6.62, 'ecct'), ('ECCT $N{=}6$', 85.7, 9.12, 'ecct'), ('EEC $N{=}6$', 150.1, 10.26, 'eec'),
                    ('R-ECCT', 38.0, 9.70, 'recct'), ('R-EEC', 33.0, 9.63, 'reec')],
        'BCH63': [('ECCT $N{=}2$', 32.8, 7.90, 'ecct'), ('ECCT $N{=}6$', 83.6, 9.81, 'ecct'), ('EEC $N{=}6$', 149.4, 9.78, 'eec'),
                  ('R-ECCT', 35.9, 10.00, 'recct'), ('R-EEC', 32.3, 9.83, 'reec')],
        'POLAR128': [('ECCT $N{=}2$', 56.4, 6.11, 'ecct'), ('ECCT $N{=}6$', 107.2, 8.92, 'ecct'), ('EEC $N{=}6$', 153.2, 9.93, 'eec'),
                     ('R-ECCT', 59.6, 10.02, 'recct'), ('R-EEC', 36.1, 9.40, 'reec')]}
OFF = {('POLAR64', 'R-ECCT'): (6, 4, 'left'), ('POLAR64', 'R-EEC'): (6, -9, 'left'), ('POLAR64', 'EEC $N{=}6$'): (3, 6, 'right'),
       ('BCH63', 'R-ECCT'): (6, 4, 'left'), ('BCH63', 'R-EEC'): (6, -9, 'left'), ('BCH63', 'ECCT $N{=}6$'): (0, -11, 'center'),
       ('BCH63', 'EEC $N{=}6$'): (3, 6, 'right'), ('POLAR128', 'EEC $N{=}6$'): (3, 6, 'right'), ('POLAR128', 'R-ECCT'): (6, -9, 'left'),
       ('POLAR128', 'ECCT $N{=}6$'): (-6, -2.5, 'right')}
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.25), sharey=True)
for i, (ax, code) in enumerate(zip(axs, ORDER)):
    for name, p, v, k in base[code]:
        c, mk, _ = STY[k]
        ax.plot(p, v, mk, ms=5.5, mfc=c, mec=c, zorder=3)
        if k == 'ecct':          # the legend identifies the marker types; only the two ECCT depths need a label
            ax.annotate(name.replace('ECCT ', ''), (p, v), xytext=(6, -2.5), textcoords='offset points', fontsize=7, ha='left')
    ax.set_title(f'({"abc"[i]}) {CODE[code]}')
    ax.set_xlim(15, 170); ax.set_ylim(5.6, 11.0); ax.set_xlabel(r'Number of parameters ($\times 10^3$)')
axs[0].set_ylabel(r'$-\ln(\mathrm{BER})$ at 6 dB')
legend_box(fig, [Line2D([], [], marker='o', ls='', mfc=BLUE, mec=BLUE, label='R-ECCT (proposed)'),
                 Line2D([], [], marker='s', ls='', mfc=RED, mec=RED, label='R-EEC (proposed)'),
                 Line2D([], [], marker='^', ls='', mfc=BLACK, mec=BLACK, label='Original ECCT'),
                 Line2D([], [], marker='D', ls='', mfc=GRAY, mec=GRAY, label='Non-recurrent EEC (six untied blocks)')], 4, y=-0.07)
fig.subplots_adjust(wspace=0.08)
save(fig, 'fig1_accuracy_vs_size'); plt.close(fig)

# ---------------------------------------------------------------- Fig. 2: paired early exit
rec = [r for r in P(all_runs=True) if not r['notes'].startswith('single pass')]
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.55))
ax = axs[0]
ax.plot([5e-4, 0.6], [5e-4, 0.6], color=BLACK, lw=0.7, ls='--', zorder=1)
for r in rec:
    c, mk, _ = STY['recct' if r['config'].startswith('ecct') else 'reec']
    ax.plot(float(r['fer_full']), float(r['fer_exit']), mk, ms=4.5, mfc='none', mec=c, mew=0.9, zorder=3)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(7e-4, 0.5); ax.set_ylim(7e-4, 0.5)
ax.set_xlabel('FER, full budget'); ax.set_ylabel('FER, early exit'); ax.set_title('(a) FER of the two decoders')
ax = axs[1]
ax.axhline(0, color=BLACK, lw=0.7, ls='--', zorder=1)
for r in rec:
    c, mk, _ = STY['recct' if r['config'].startswith('ecct') else 'reec']
    ff, fe = float(r['fer_full']), float(r['fer_exit'])
    ax.plot(ff, 100 * (fe - ff) / ff, mk, ms=4.5, mfc='none', mec=c, mew=0.9, zorder=3)
ax.set_xscale('log'); ax.set_xlim(7e-4, 0.5); ax.set_ylim(-32, 6)
ax.set_xlabel('FER, full budget'); ax.set_ylabel('Change in FER with early exit (%)')
ax.set_title('(b) Relative change in FER')
LEG2Y = -0.06
legend_box(fig, [Line2D([], [], marker='o', ls='', mfc='none', mec=BLUE, mew=0.9, label='R-ECCT decoders'),
                 Line2D([], [], marker='s', ls='', mfc='none', mec=RED, mew=0.9, label='R-EEC decoders (including ablation variants)'),
                 Line2D([], [], color=BLACK, lw=0.7, ls='--', label='No change')], 3, y=LEG2Y)
fig.subplots_adjust(wspace=0.27)
save(fig, 'fig2_early_exit_paired'); plt.close(fig)
print('fig2: points', len(rec))

# ---------------------------------------------------------------- Fig. 3: speedup vs. batch size (R-EEC)
sel = {'POLAR64': ('R-EEC N=1,T=6 (proposed)', '1'), 'BCH63': ('R-EEC N=1,T=6 (proposed)', '42'),
       'POLAR128': ('R-EEC N=1,T=6 (proposed)', '42')}
B = ['256', '1024', '8192', '32768']
fig, axs = plt.subplots(2, 3, figsize=(W2, 3.75), sharex=True, sharey=True)
for j, code in enumerate(ORDER):
    m, seed = sel[code]
    for i, e in enumerate(('4.0', '6.0')):
        ax = axs[i, j]
        d = {r['batch']: r for r in T if r['code'] == code and r['model'] == m and r['seed'] == seed and r['ebno_db'] == e}
        bound = 6 / float(P(code, m, seed, e)[0]['avg_iters'])
        x = list(range(len(B)))
        yn = [float(d[b]['speedup_no_compaction']) for b in B]; yc = [float(d[b]['speedup_compaction']) for b in B]
        ax.axhline(bound, color=BLACK, lw=0.8, ls=':', zorder=1)
        ax.annotate(f'bound: {bound:.1f}$\\times$', (0.03, bound), xycoords=('axes fraction', 'data'), xytext=(0, 2),
                    textcoords='offset points', fontsize=7)
        ax.plot(x, yn, '--o', color=BLACK, mfc='white', mec=BLACK, mew=0.8, ms=4.5, zorder=3)
        ax.plot(x, yc, '-s', color=RED, mfc=RED, mec=RED, ms=4.5, zorder=4)
        oc, on = (5, -2.5), (5, -2.5)
        if bound - yc[-1] < 0.4:
            if yc[-1] - yn[-1] < 0.8: oc, on = (5, 3), (5, -8)
            else: oc = (5, -9)
        ax.annotate(f'{yc[-1]:.1f}$\\times$', (3, yc[-1]), xytext=oc, textcoords='offset points', fontsize=7)
        ax.annotate(f'{yn[-1]:.1f}$\\times$', (3, yn[-1]), xytext=on, textcoords='offset points', fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(['256', '1024', '8192', '32768']); ax.set_xlim(-0.3, 3.75); ax.set_ylim(0, 7)
        ax.set_title(f'({"abcdef"[3 * i + j]}) {CODE[code]}, {int(float(e))} dB')
        if i == 1: ax.set_xlabel('Batch size (words)')
        if j == 0: ax.set_ylabel('Speedup over full budget')
legend_box(fig, [Line2D([], [], color=RED, marker='s', mfc=RED, mec=RED, label='Early exit with batch compaction'),
                 Line2D([], [], color=BLACK, ls='--', marker='o', mfc='white', mec=BLACK, label='Early exit without compaction'),
                 Line2D([], [], color=BLACK, ls=':', lw=0.8, label=r'Iteration bound $T/\bar{t}$')], 3, y=0.0)
fig.subplots_adjust(wspace=0.07, hspace=0.28)
save(fig, 'fig3_speedup_vs_batch'); plt.close(fig)

# ---------------------------------------------------------------- Fig. 4: FLOPs per word
DEC = [('ECCT N=6,T=1 (our arch., run once)', 'ECCT $N{=}6$', 'ecct'), ('EEC N=6,T=1 (non-recurrent, untied)', 'EEC $N{=}6$', 'eec'),
       ('R-ECCT N=2,T=5', 'R-ECCT', 'recct'), ('R-EEC N=1,T=6 (proposed)', 'R-EEC', 'reec')]
SEED = {('POLAR64', 'R-ECCT N=2,T=5'): '1', ('POLAR64', 'R-EEC N=1,T=6 (proposed)'): '1'}


def tint(hexc, a):
    r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
    return '#%02x%02x%02x' % tuple(int(255 - (255 - v) * a) for v in (r, g, b))


fig, axs = plt.subplots(1, 3, figsize=(W2, 1.95))
for i, (ax, code) in enumerate(zip(axs, ORDER)):
    for k, (m, lab, key) in enumerate(DEC):
        c, mk, _ = STY[key]; y = len(DEC) - 1 - k; seed = SEED.get((code, m), '42'); pr = P(code, m, seed)
        if not pr:
            ax.annotate('not evaluated', (0, y), xytext=(4, -2.5), textcoords='offset points', fontsize=7, style='italic'); continue
        full = int(pr[0]['flops_full_per_word']) / 1e6
        if 'T=1' in m:
            ax.plot(full, y, mk, ms=5.5, mfc=c, mec=c, zorder=3)
            ax.annotate(f'{full:.1f}', (full, y), xytext=(6, -2.5), textcoords='offset points', fontsize=7)
        else:
            e4 = int(P(code, m, seed, 4)[0]['flops_exit_per_word']) / 1e6; e6 = int(P(code, m, seed, 6)[0]['flops_exit_per_word']) / 1e6
            ax.plot([e6, full], [y, y], color=c, lw=0.9, zorder=2)
            ax.plot(full, y, mk, ms=5.5, mfc='white', mec=c, mew=0.9, zorder=3)
            ax.plot(e4, y, mk, ms=5.5, mfc=tint(c, 0.45), mec=c, mew=0.9, zorder=3)
            ax.plot(e6, y, mk, ms=5.5, mfc=c, mec=c, mew=0.9, zorder=4)
            ax.annotate(f'{e6:.1f}', (e6, y), xytext=(0, 5.5), textcoords='offset points', fontsize=7, ha='center')
            ax.annotate(f'{full:.1f}', (full, y), xytext=(6, -2.5), textcoords='offset points', fontsize=7)
    ax.set_ylim(-0.6, len(DEC) - 0.35); ax.grid(axis='y', visible=False); ax.set_xlim(left=0)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.13)
    ax.set_yticks(range(len(DEC))); ax.set_yticklabels([d[1] for d in DEC][::-1] if i == 0 else [''] * len(DEC))
    ax.tick_params(axis='y', which='both', left=False, right=False)
    ax.set_title(f'({"abc"[i]}) {CODE[code]}'); ax.set_xlabel(r'FLOPs per decoded word ($\times 10^6$)')
legend_box(fig, [Line2D([], [], marker='s', ls='', mfc='white', mec=BLACK, mew=0.9, label='Recurrent decoder, full budget'),
                 Line2D([], [], marker='s', ls='', mfc=tint(BLACK, 0.45), mec=BLACK, mew=0.9, label='Early exit at 4 dB'),
                 Line2D([], [], marker='s', ls='', mfc=BLACK, mec=BLACK, label='Early exit at 6 dB'),
                 Line2D([], [], marker='^', ls='', mfc=BLACK, mec=BLACK, label='Single-pass decoder')], 4, y=-0.09)
fig.subplots_adjust(wspace=0.08)
save(fig, 'fig4_flops_per_word'); plt.close(fig)

# ---------------------------------------------------------------- Fig. 5: decoding time at 6 dB
FILL = {'ecct': ('#4D4D4D', None), 'eec': (LGRAY, None), 'recct': (BLUE, None), 'reec': (RED, None)}


def ms(code, m, e, b):
    seed = SEED.get((code, m), '42')
    x = [r for r in T if r['code'] == code and r['model'] == m and r['seed'] == seed and r['ebno_db'] == e and r['batch'] == b
         and 'epoch 600' not in r['notes']]
    if not x: return None
    return float(x[0]['full_ms'] if 'T=1' in m else x[0]['exit_compaction_ms'])


fig, axs = plt.subplots(2, 3, figsize=(W2, 3.1))
for i, b in enumerate(('1024', '8192')):
    for j, code in enumerate(ORDER):
        ax = axs[i, j]; vals = [ms(code, m, '6.0', b) for m, _, _ in DEC]; mx = max(v for v in vals if v)
        for k, ((m, lab, key), v) in enumerate(zip(DEC, vals)):
            y = len(DEC) - 1 - k
            if v is None:
                why = 'exceeds 40 GB' if code == 'POLAR128' else 'not measured'
                ax.annotate(why, (0, y), xytext=(4, -2.5), textcoords='offset points', fontsize=7, style='italic')
            else:
                ax.barh(y, v, height=0.52, color=FILL[key][0], edgecolor='black', linewidth=0.5, zorder=3)
                ax.annotate(f'{v:.0f}', (v, y), xytext=(3, -2.5), textcoords='offset points', fontsize=7)
        ax.set_ylim(-0.6, len(DEC) - 0.4); ax.set_xlim(0, mx * 1.2); ax.grid(axis='y', visible=False)
        ax.set_yticks(range(len(DEC))); ax.set_yticklabels([d[1] for d in DEC][::-1] if j == 0 else [''] * len(DEC))
        ax.tick_params(axis='y', which='both', left=False, right=False)
        ax.set_title(f'({"abcdef"[3 * i + j]}) {CODE[code]}, batch {b}')
        if i == 1: ax.set_xlabel('Time per batch (ms)')
legend_box(fig, [Patch(facecolor='#4D4D4D', edgecolor='black', lw=0.5, label='Six-layer ECCT, single pass'),
                 Patch(facecolor=LGRAY, edgecolor='black', lw=0.5, label='Non-recurrent EEC, single pass'),
                 Patch(facecolor=BLUE, edgecolor='black', lw=0.5, label='R-ECCT with early exit'),
                 Patch(facecolor=RED, edgecolor='black', lw=0.5, label='R-EEC with early exit')], 4, y=-0.005)
fig.subplots_adjust(wspace=0.08, hspace=0.42)
save(fig, 'fig5_time_vs_single_pass'); plt.close(fig)

# ---------------------------------------------------------------- Fig. 6: ablations
V = [('R-EEC N=1,T=6 (proposed)', '1', 'Proposed', RED, 's', '-'),
     ('R-EEC, plain weight tying', '42', 'Plain weight tying', BLACK, '^', '--'),
     ('R-EEC, ungated re-injection', '42', 'Ungated re-injection', GRAY, 'D', '-.'),
     ('R-EEC, no deep supervision', '42', 'No deep supervision', PURPLE, 'v', ':')]
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3))
ax = axs[0]
for m, seed, lab, c, mk, ls in V:
    ys = [float(P('POLAR64', m, seed, e)[0]['avg_iters']) for e in (4, 5, 6)]
    ax.plot([4, 5, 6], ys, ls=ls, marker=mk, color=c, mfc=c, mec=c, ms=4.8, zorder=4 if c in (RED, PURPLE) else 3)
ax.set_xticks([4, 5, 6]); ax.set_xlim(3.8, 6.2); ax.set_ylim(0, 4)
ax.set_xlabel(r'$E_b/N_0$ (dB)'); ax.set_ylabel(r'Average iterations until exit ($T=6$)')
ax.set_title('(a) Iterations used by early exit')
ax = axs[1]
for k, (m, seed, lab, c, mk, ls) in enumerate(V):
    y = len(V) - 1 - k
    v = float([r for r in T if r['code'] == 'POLAR64' and r['model'] == m and r['seed'] == seed and r['ebno_db'] == '6.0'
               and r['batch'] == '32768'][0]['speedup_compaction'])
    ax.barh(y, v, height=0.52, color=c if c != BLACK else '#4D4D4D', edgecolor='black', linewidth=0.5, zorder=3)
    ax.annotate(f'{v:.1f}$\\times$', (v, y), xytext=(3, -2.5), textcoords='offset points', fontsize=7)
ax.set_ylim(-0.6, len(V) - 0.4); ax.set_xlim(0, 6); ax.grid(axis='y', visible=False)
ax.set_yticks(range(len(V))); ax.set_yticklabels([v[2] for v in V][::-1]); ax.tick_params(axis='y', which='both', left=False, right=False)
ax.set_xlabel('Measured speedup of early exit at 6 dB (batch 32768)'); ax.set_title('(b) Measured speedup')
legend_box(fig, [Line2D([], [], color=c, ls=ls, marker=mk, mfc=c, mec=c, label=lab) for _, _, lab, c, mk, ls in V], 4, y=-0.07)
fig.subplots_adjust(wspace=0.42)
save(fig, 'fig6_ablations'); plt.close(fig)
print('IEEE figures written to', OUT)
