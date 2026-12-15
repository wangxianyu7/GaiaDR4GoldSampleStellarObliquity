"""Figure 2: the forward model of Section 3.3 as a graphical model (observed, latent and derived quantities).
Writes outputs/fig_model.pdf.  Run from the top-level directory:  python code/40_figure_model.py"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 11})
fig, ax = plt.subplots(figsize=(7.0, 4.6))
ax.set_xlim(0, 10)
ax.set_ylim(-0.5, 6.0)
ax.set_aspect('equal')
ax.axis('off')
R = 0.42
nodes = {}


def node(key, x, y, label, kind='latent', fs=13):
    face = 'lightgray' if kind == 'observed' else 'white'
    ax.add_patch(Circle((x, y), R, facecolor=face, edgecolor='k', lw=1.3, ls='--' if kind == 'det' else '-', zorder=3))
    ax.text(x, y, label, ha='center', va='center', fontsize=fs, zorder=4)
    nodes[key] = (x, y, R, R)


def box(key, x, y, w, h, label, fs=10):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.03,rounding_size=0.12',
                                facecolor='#eef3fa', edgecolor='k', lw=1.1, zorder=3))
    ax.text(x, y, label, ha='center', va='center', fontsize=fs, zorder=4)
    nodes[key] = (x, y, w / 2, h / 2)


def edge(a, b, ls='-'):
    (x1, y1, w1, h1), (x2, y2, w2, h2) = nodes[a], nodes[b]
    dx, dy = x2 - x1, y2 - y1
    d = (dx * dx + dy * dy) ** 0.5
    def clip(w, h):     # distance from the centre to the edge along the direction (circle or box)
        if w == h:
            return w
        return min(w / abs(dx / d) if dx else 1e9, h / abs(dy / d) if dy else 1e9)
    s = (x1 + dx / d * clip(w1, h1), y1 + dy / d * clip(w1, h1))
    e = (x2 - dx / d * clip(w2, h2), y2 - dy / d * clip(w2, h2))
    ax.add_patch(FancyArrowPatch(s, e, arrowstyle='-|>', mutation_scale=12, lw=1.1, color='k', ls=ls, zorder=2))


node('sigma', 1.0, 5.4, r'$\sigma$')
ax.add_patch(FancyBboxPatch((0.25, 0.25), 9.5, 4.35, boxstyle='round,pad=0.02,rounding_size=0.15', fill=False, lw=1.0))

node('psi', 1.0, 3.6, r'$\psi_j$')
node('i', 2.9, 3.6, r'$i_j$', 'observed')
node('istar', 2.0, 2.0, r'$i_{\star j}$', 'det')
node('amp', 4.3, 2.0, r'$a_j$')
box('star', 4.3, 0.95, 3.2, 0.6, r'stellar properties: $T_{\rm eff}$, $T$, $P_{\rm rot}$', fs=9.5)
box('sel', 6.75, 2.0, 2.3, 0.9, 'detected?\n(activity, threshold)')
node('obs', 8.9, 2.0, r'$\Delta\!\log a_j$', 'observed', fs=10)
node('slope', 6.75, 5.4, r'$\hat b$', 'det')

edge('sigma', 'psi'); edge('psi', 'istar'); edge('i', 'istar'); edge('istar', 'amp'); edge('star', 'amp')
edge('amp', 'sel'); edge('sel', 'obs'); edge('obs', 'slope', ls=(0, (3, 2))); edge('i', 'slope', ls=(0, (3, 2)))

ax.text(1.55, 5.4, 'obliquity dispersion', va='center', fontsize=9.5)
ax.text(1.0, 2.95, 'obliquity', ha='center', va='top', fontsize=8.5)
ax.text(3.42, 3.6, 'orbital incl.\n(Gaia)', ha='left', va='center', multialignment='center', fontsize=8.5)
ax.text(2.0, 1.35, 'stellar incl.', ha='center', va='top', fontsize=8.5)
ax.text(4.3, 2.55, r'amplitude $\propto\sin^{\beta} i_\star$', ha='center', va='bottom', fontsize=8.5)
ax.text(8.9, 1.42, 'amplitude\nresidual (TESS)', ha='center', va='top', multialignment='center', fontsize=8.5)
ax.text(7.3, 5.4, 'Theil–Sen slope of\n' + r'$\Delta\!\log a_j$ against $\log_{10}\sin i_j$', va='center', fontsize=9.5)
# legend
for k, (face, ls, name) in enumerate((('lightgray', '-', 'observed'), ('white', '-', 'latent'), ('white', '--', 'derived'))):
    lx = (3.2, 5.05, 6.55)[k]
    ax.add_patch(Circle((lx, -0.2), 0.16, facecolor=face, edgecolor='k', lw=1.1, ls=ls, zorder=3))
    ax.text(lx + 0.26, -0.2, name, va='center', fontsize=9.5)

fig.tight_layout()
from common import OUT
fig.savefig(OUT / 'fig_model.pdf', bbox_inches='tight')
print('written outputs/fig_model.pdf')
