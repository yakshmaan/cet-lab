"""
Constitutive Fragility Index — K4 Financial Network Simulator
=============================================================
Based on the Constitutive Edge framework (Psi operator).

Core math:
  Psi_ij(t)  = sum over k in M(i,j) of [ alpha_k * h_k(t) ]
  W_ij(t)    = beta * h_i * h_j  +  (1 - beta) * Psi_ij(t)
  F_ij(t)    = 1 - Psi_ij(t)          <- fragility index per edge
  L_i(t)     = mean over j != i of [ W_ij(t) * c_ij ]
  Cascade:   if L_i < theta_i: h_i -> h_i * (L_i / theta_i)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import warnings
warnings.filterwarnings('ignore')

# ─── constants ────────────────────────────────────────────────────────────────
NODES   = ['You', 'Sahid', 'Vibek', 'Bali']
COLORS  = ['#378ADD', '#1D9E75', '#BA7517', '#D4537E']
EDGES   = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
BETA    = 0.10       # direct relationship coefficient
THRESH  = 0.40       # liquidity failure threshold
C       = 1.0        # committed credit capacity (normalised)

# mediator sets for each edge in K4
MEDIATORS = {
    (0,1): [2,3], (0,2): [1,3], (0,3): [1,2],
    (1,2): [0,3], (1,3): [0,2], (2,3): [0,1]
}

# node positions for network diagram
POS = np.array([[0.5,1.0],[1.0,0.4],[0.5,0.0],[0.0,0.4]])


# ─── core math ────────────────────────────────────────────────────────────────
def psi(i, j, h):
    """Constitutive edge operator Psi_ij(t)."""
    meds = MEDIATORS[(min(i,j), max(i,j))]
    alpha = 1.0 / len(meds)
    return sum(alpha * h[k] for k in meds)

def edge_weight(i, j, h, beta=BETA):
    """Full edge weight W_ij combining direct + constitutive."""
    return beta * h[i] * h[j] + (1 - beta) * psi(i, j, h)

def fragility(i, j, h):
    """Fragility index F_ij(t) = 1 - Psi_ij(t)."""
    return 1.0 - psi(i, j, h)

def liquidity(i, h, beta=BETA):
    """Node liquidity L_i(t)."""
    total = sum(edge_weight(i, j, h, beta) * C
                for j in range(len(NODES)) if j != i)
    return total / (len(NODES) - 1)

def system_fragility(h):
    """Mean fragility across all edges."""
    return np.mean([fragility(i, j, h) for i,j in EDGES])

def run_cascade(h_init, beta=BETA, max_iter=100):
    """
    Run cascade dynamics until fixed point.
    Returns full health trajectory.
    """
    h = np.array(h_init, dtype=float)
    trajectory = [h.copy()]
    for _ in range(max_iter):
        changed = False
        for i in range(len(NODES)):
            L = liquidity(i, h, beta)
            if L < THRESH and h[i] > 1e-4:
                new_h = h[i] * (L / THRESH)
                if abs(new_h - h[i]) > 1e-4:
                    h[i] = max(0.0, new_h)
                    changed = True
        trajectory.append(h.copy())
        if not changed:
            break
    return h, np.array(trajectory)


# ─── scenario: 2008 analog ────────────────────────────────────────────────────
def scenario_2008():
    """
    Maps real 2008 events onto K4 nodes.
    Node 0 (You)   = JPMorgan      — anchor institution
    Node 1 (Sahid) = Goldman Sachs — secondary mediator
    Node 2 (Vibek) = Lehman Bros   — formal default node
    Node 3 (Bali)  = Bear Stearns  — first mediator to weaken
    """
    timeline = [
        ("Mar 2008: Bear Stearns (Bali) distressed",     [1.0, 1.0, 1.0, 0.55]),
        ("Jun 2008: Bear absorbed, Lehman (Vibek) weak", [1.0, 0.9, 0.75, 0.2]),
        ("Sep 08:   Lehman formal stress",               [0.9, 0.85, 0.35, 0.1]),
        ("Sep 15:   Lehman files Chapter 11",            [0.85, 0.75, 0.05, 0.05]),
        ("Oct 2008: Post-Lehman contagion",              [0.7, 0.6, 0.02, 0.02]),
    ]
    return timeline


# ─── plotting ─────────────────────────────────────────────────────────────────
def plot_network(ax, h, title="K₄ Network"):
    """Draw the K4 network with edge weights and node health."""
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(-0.2, 1.2)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=11, fontweight='normal', pad=8)

    for (i,j) in EDGES:
        w = edge_weight(i, j, h)
        f = fragility(i, j, h)
        color = '#3B6D11' if f < 0.3 else '#BA7517' if f < 0.6 else '#E24B4A'
        lw = 0.5 + w * 4
        ax.plot([POS[i,0], POS[j,0]], [POS[i,1], POS[j,1]],
                color=color, lw=lw, alpha=max(0.15, w), zorder=1)
        mx = (POS[i,0]+POS[j,0])/2
        my = (POS[i,1]+POS[j,1])/2
        ax.text(mx, my, f'{w:.0%}', fontsize=7.5,
                ha='center', va='center', color=color,
                bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.8))

    for i, (n, c, pos) in enumerate(zip(NODES, COLORS, POS)):
        r = 0.06 + h[i] * 0.04
        circle = plt.Circle(pos, r, color=c,
                             alpha=0.2 + h[i]*0.8, zorder=2)
        ax.add_patch(circle)
        ax.text(pos[0], pos[1]+0.001, n, fontsize=9, ha='center',
                va='center', fontweight='500', color='white', zorder=3)
        ax.text(pos[0], pos[1]-r-0.05, f'{h[i]:.0%}',
                fontsize=8, ha='center', color=c)


def plot_fragility_index(ax, h):
    """Bar chart of F_ij per edge."""
    labels = [f'{NODES[i]}–{NODES[j]}' for i,j in EDGES]
    vals   = [fragility(i,j,h)*100 for i,j in EDGES]
    colors = ['#3B6D11' if v<30 else '#BA7517' if v<60 else '#E24B4A' for v in vals]
    bars   = ax.barh(labels, vals, color=colors, height=0.55)
    ax.set_xlim(0, 100)
    ax.set_xlabel('Fragility index F_ij (%)', fontsize=9)
    ax.set_title('Fragility index per edge', fontsize=11, fontweight='normal')
    ax.axvline(30, color='#BA7517', lw=0.8, ls='--', alpha=0.6)
    ax.axvline(60, color='#E24B4A', lw=0.8, ls='--', alpha=0.6)
    for bar, v in zip(bars, vals):
        ax.text(v+1, bar.get_y()+bar.get_height()/2,
                f'{v:.0f}%', va='center', fontsize=8.5)
    ax.tick_params(labelsize=8.5)
    ax.spines[['top','right']].set_visible(False)


def plot_phase_transition(ax):
    """Cascade severity vs beta — your model vs Eisenberg-Noe."""
    betas = np.linspace(0, 1, 50)
    shock_node, shock_mag = 3, 0.8   # Bali collapses 80%

    severities = []
    for b in betas:
        h0 = [1.0, 1.0, 1.0, 1.0]
        h0[shock_node] = 1 - shock_mag
        hf, _ = run_cascade(h0, beta=b)
        severities.append((1 - np.mean(hf)) * 100)

    h_en = [1.0,1.0,1.0,1.0]; h_en[shock_node] = 1 - shock_mag
    hf_en, _ = run_cascade(h_en, beta=1.0)
    en_sev = (1 - np.mean(hf_en)) * 100

    ax.plot(betas, severities, color='#378ADD', lw=2, label='Your model')
    ax.axhline(en_sev, color='#E24B4A', lw=1.5, ls='--', label='Eisenberg-Noe (β=1)')

    # find phase transition
    diffs = np.diff(severities)
    if diffs.max() > 5:
        pt_idx = np.argmax(diffs) + 1
        ax.axvline(betas[pt_idx], color='#BA7517', lw=1.2, ls=':', alpha=0.8)
        ax.text(betas[pt_idx]+0.02, 10, f'PT β={betas[pt_idx]:.2f}',
                color='#BA7517', fontsize=8)

    ax.fill_between(betas, severities, en_sev,
                    where=np.array(severities)<en_sev,
                    alpha=0.12, color='#378ADD',
                    label='Model gap (earlier detection)')
    ax.set_xlabel('β (direct relationship coefficient)', fontsize=9)
    ax.set_ylabel('Cascade severity (%)', fontsize=9)
    ax.set_title('Phase transition: your model vs Eisenberg-Noe', fontsize=11, fontweight='normal')
    ax.legend(fontsize=8, framealpha=0.5)
    ax.tick_params(labelsize=8.5)
    ax.spines[['top','right']].set_visible(False)
    ax.set_ylim(0, 100)


def plot_2008_timeline(ax):
    """Fragility timeline across 2008 scenario steps."""
    events = scenario_2008()
    labels = [e[0][:22] for e in events]
    sf_yours  = []
    sf_en     = []

    for _, h0 in events:
        hf_y, _ = run_cascade(list(h0), beta=BETA)
        hf_e, _ = run_cascade(list(h0), beta=1.0)
        sf_yours.append(system_fragility(hf_y)*100)
        sf_en.append(system_fragility(hf_e)*100)

    x = np.arange(len(events))
    ax.plot(x, sf_yours, 'o-', color='#378ADD', lw=2, ms=6, label='Your model')
    ax.plot(x, sf_en,    's--', color='#E24B4A', lw=1.5, ms=5, label='Eisenberg-Noe')
    ax.fill_between(x, sf_yours, sf_en,
                    where=np.array(sf_yours)>np.array(sf_en),
                    alpha=0.12, color='#378ADD', label='Earlier detection window')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='right', fontsize=7.5)
    ax.set_ylabel('System fragility F̄ (%)', fontsize=9)
    ax.set_title('2008 scenario — constitutive model vs Eisenberg-Noe', fontsize=11, fontweight='normal')
    ax.legend(fontsize=8, framealpha=0.5)
    ax.tick_params(labelsize=8.5)
    ax.spines[['top','right']].set_visible(False)
    ax.set_ylim(0, 100)
    ax.axhline(40, color='#BA7517', lw=0.7, ls=':', alpha=0.5)
    ax.text(0.01, 41, 'stress threshold', fontsize=7.5, color='#BA7517',
            transform=ax.get_yaxis_transform())


def plot_mediator_heatmap(ax, h):
    """Show mediator stress contribution per node."""
    stress = [1 - h[i] for i in range(len(NODES))]
    mediated_edges = [
        len([e for e in EDGES if i in MEDIATORS[(min(e),max(e))]])
        for i in range(len(NODES))
    ]
    impact = [stress[i] * mediated_edges[i] for i in range(len(NODES))]

    bars = ax.bar(NODES, [s*100 for s in stress],
                  color=COLORS, alpha=0.75, width=0.5)
    ax2 = ax.twinx()
    ax2.plot(NODES, impact, 'D--', color='#7F77DD', ms=7, lw=1.5,
             label='Systemic impact\n(stress × edges mediated)')
    ax2.set_ylabel('Systemic impact score', fontsize=9, color='#7F77DD')
    ax2.tick_params(labelsize=8, colors='#7F77DD')
    ax.set_ylabel('Node stress (1 - h_i) %', fontsize=9)
    ax.set_title('Mediator stress heatmap', fontsize=11, fontweight='normal')
    ax.tick_params(labelsize=9)
    ax.spines[['top']].set_visible(False)
    ax2.spines[['top']].set_visible(False)
    ax.set_ylim(0, 110)
    for bar, s in zip(bars, stress):
        ax.text(bar.get_x()+bar.get_width()/2, s*100+2,
                f'{s:.0%}', ha='center', fontsize=8.5)


# ─── main dashboard ───────────────────────────────────────────────────────────
def build_dashboard(h_current=None):
    if h_current is None:
        # default: Bali at 25%, Vibek at 55% — stressed but not collapsed
        h_current = [1.0, 0.85, 0.55, 0.25]

    h_post, traj = run_cascade(h_current.copy())

    fig = plt.figure(figsize=(16, 12), facecolor='white')
    fig.suptitle(
        'Constitutive Fragility Index Dashboard\n'
        r'$\mathcal{F}_{ij}(t) = 1 - \Psi_{ij}(t) = 1 - \sum_{k \in \mathcal{M}(i,j)} \alpha_k \cdot h_k(t)$',
        fontsize=13, fontweight='normal', y=0.98
    )

    gs = gridspec.GridSpec(3, 3, figure=fig,
                           hspace=0.45, wspace=0.38,
                           top=0.92, bottom=0.06,
                           left=0.06, right=0.97)

    # row 0: network before | network after | fragility bars
    ax_nb = fig.add_subplot(gs[0, 0])
    ax_na = fig.add_subplot(gs[0, 1])
    ax_fi = fig.add_subplot(gs[0, 2])
    plot_network(ax_nb, h_current, "Network — pre-cascade")
    plot_network(ax_na, h_post,   "Network — post-cascade")
    plot_fragility_index(ax_fi, h_post)

    # row 1: phase transition (spans 2) | mediator heatmap
    ax_pt = fig.add_subplot(gs[1, :2])
    ax_hm = fig.add_subplot(gs[1, 2])
    plot_phase_transition(ax_pt)
    plot_mediator_heatmap(ax_hm, h_post)

    # row 2: 2008 timeline (full width)
    ax_tl = fig.add_subplot(gs[2, :])
    plot_2008_timeline(ax_tl)

    # summary text box
    sf_pre  = system_fragility(h_current)*100
    sf_post = system_fragility(h_post)*100
    n_crit  = sum(1 for i,j in EDGES if fragility(i,j,h_post)>0.6)
    fig.text(0.5, 0.005,
        f'Pre-cascade F̄ = {sf_pre:.1f}%   |   '
        f'Post-cascade F̄ = {sf_post:.1f}%   |   '
        f'Critical edges = {n_crit}/6   |   '
        f'β (direct coeff) = {BETA}   |   '
        f'Threshold θ = {THRESH}',
        ha='center', fontsize=9, color='#5F5E5A'
    )

    plt.savefig('/Users/apple/Documents/cet-lab/fragility_dashboard.png',
                dpi=150, bbox_inches='tight', facecolor='white')
    print("Dashboard saved.")
    return fig


if __name__ == '__main__':
    # ── scenario 1: baseline stressed network ──
    print("Running baseline scenario...")
    build_dashboard(h_current=[1.0, 0.85, 0.55, 0.25])

    # ── print key metrics to console ──
    h = [1.0, 0.85, 0.55, 0.25]
    h_post, _ = run_cascade(h.copy())
    print("\n── Fragility Index per edge (post-cascade) ──")
    for i,j in EDGES:
        f = fragility(i,j,h_post)
        flag = "CRITICAL" if f>0.6 else "WARNING" if f>0.3 else "stable"
        print(f"  F({NODES[i]},{NODES[j]}) = {f:.3f}  [{flag}]")
    print(f"\n  System fragility F̄ = {system_fragility(h_post):.3f}")
    print(f"  Node health post-cascade: {dict(zip(NODES, [f'{x:.2f}' for x in h_post]))}")
