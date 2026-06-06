"""
evaluation_metrics.py
======================
Quantitative evaluation of Proposal A (Node Hardening) and
Proposal B (Edge Pruning) using established network science metrics.

Metrics for Proposal A -- Node Hardening:
  M1. Robustness Index R          -- area under normalised LCC curve
  M2. Percolation Threshold fc    -- fraction removed when LCC < 50%
  M3. Hub Coverage Quality        -- precision/recall of critical node selection
  M4. Attack Absorption Rate      -- fraction of attack waves fully neutralised
  M5. LCC Drop per Wave           -- mean packages lost per attack step

Metrics for Proposal B -- Edge Pruning:
  M6. Gini Coefficient            -- inequality of in-degree distribution
  M7. Heterogeneity Coefficient kappa -- <k^2>/<k>; governs percolation threshold
  M8. Natural Connectivity        -- spectral robustness (avg eigenvalue of A)
  M9. Hub Concentration Ratio     -- share of edges held by top-1% nodes
  M10. Edge Risk Reduction Rate   -- fraction of flagged edges eliminated

Cross-Proposal:
  M11. Comparative Robustness Gap -- R(protected) - R(baseline)
  M12. Recovery Stability Score   -- variance of LCC in observation phase

Usage:
    python evaluation_metrics.py
    python evaluation_metrics.py --waves 5 --wave-size 20
    python evaluation_metrics.py --top-n 200    # hubs used for robustness curve
"""

from __future__ import annotations

import argparse
import random
import time
import warnings
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import networkx as nx
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
random.seed(42)
np.random.seed(42)

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATA_FILE          = "npm_data.csv"
HUB_PERCENTILE     = 99     # top 1%  = Critical Nodes (Proposal A)
LOW_OUT_DEG        = 3      # Proposal B pruning threshold
ROBUSTNESS_STEP    = 50     # node-removal batch size for R computation
DEFAULT_TOP_N      = 5000   # nodes removed when computing robustness curves
SPECTRAL_SAMPLE    = 800    # subgraph size for natural connectivity (eigenvalue)
DEFAULT_WAVES      = 5
DEFAULT_WAVE_SIZE  = 20


# ─────────────────────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def lcc_size(g: nx.DiGraph) -> int:
    if g.number_of_nodes() == 0:
        return 0
    return len(max(nx.weakly_connected_components(g), key=len))


def load_graph(path: str) -> nx.DiGraph:
    print(f"  Loading '{path}'...")
    df = pd.read_csv(path).dropna()
    G  = nx.from_pandas_edgelist(
        df, source="source", target="target", create_using=nx.DiGraph()
    )
    print(f"  Graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges\n")
    return G


def build_hub_set(G: nx.DiGraph) -> tuple[set, float]:
    in_deg = dict(G.in_degree())
    vals   = sorted(in_deg.values(), reverse=True)
    n      = len(vals)
    k      = max(1, int(n * (1 - HUB_PERCENTILE / 100)))
    thresh = vals[k - 1]
    hubs   = {nd for nd, d in in_deg.items() if d >= thresh}
    return hubs, thresh


def prune_edges(G: nx.DiGraph, hub_set: set) -> nx.DiGraph:
    out_deg  = dict(G.out_degree())
    prunable = [(u, v) for u, v in G.edges()
                if v in hub_set and out_deg.get(u, 0) <= LOW_OUT_DEG]
    G2 = G.copy()
    G2.remove_edges_from(prunable)
    return G2, len(prunable)


def natural_connectivity(G: nx.DiGraph, sample_n: int = SPECTRAL_SAMPLE) -> float:
    """
    Natural connectivity: ā = ln( mean(exp(λᵢ)) ) where λᵢ are eigenvalues
    of the adjacency matrix.  Higher = more robust.
    Computed on the top-sample_n hub subgraph for tractability.
    """
    in_deg   = dict(G.in_degree())
    top_nodes = [n for n, _ in sorted(in_deg.items(),
                                       key=lambda x: x[1], reverse=True)[:sample_n]]
    Gu  = G.to_undirected()
    sub = Gu.subgraph(top_nodes)
    A   = nx.to_numpy_array(sub)
    eigs = np.linalg.eigvalsh(A)
    return float(np.log(np.mean(np.exp(eigs))))


# ─────────────────────────────────────────────────────────────────────────────
# METRIC DATACLASSES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ProposalAMetrics:
    # M1
    robustness_index_baseline:  float   # R without hardening
    robustness_index_hardened:  float   # R with hardening
    robustness_gain:            float   # M1 delta

    # M2
    percolation_threshold_baseline:  float  # fc fraction at LCC < 50%
    percolation_threshold_hardened:  float
    percolation_gain:                float  # how much further before collapse

    # M3
    hub_coverage_precision: float  # of hardened nodes, fraction that are true hubs
    hub_coverage_recall:    float  # of true hubs, fraction that are hardened
    hub_f1_score:           float

    # M4
    attack_absorption_rate_baseline: float  # fraction of attack attempts that caused damage
    attack_absorption_rate_hardened: float
    absorption_improvement:          float

    # M5
    mean_lcc_drop_per_wave_baseline: float
    mean_lcc_drop_per_wave_hardened: float
    drop_reduction_pct:              float


@dataclass
class ProposalBMetrics:
    # M6
    gini_before: float
    gini_after:  float
    gini_reduction: float         # positive = more equal distribution

    # M7
    kappa_before: float           # <k^2>/<k>  heterogeneity; lower is more robust
    kappa_after:  float
    kappa_reduction_pct: float

    # M8
    natural_connectivity_before: float
    natural_connectivity_after:  float
    nc_change: float              # can go either way

    # M9
    hub_edge_concentration_before: float  # fraction of edges pointing TO hubs
    hub_edge_concentration_after:  float
    concentration_reduction_pct:   float

    # M10
    total_flagged_edges:    int
    edges_pruned:           int
    edge_risk_reduction_rate: float   # pruned / flagged


@dataclass
class CrossMetrics:
    # M11
    robustness_gap_A:   float   # R(A) - R(baseline)
    robustness_gap_B:   float   # R(B) - R(baseline)
    robustness_gap_AB:  float   # R(A+B) - R(baseline)

    # M12
    recovery_stability_baseline:  float  # std of LCC in observation phase
    recovery_stability_A:         float
    recovery_stability_B:         float
    recovery_stability_AB:        float


# ─────────────────────────────────────────────────────────────────────────────
# M1 + M2: ROBUSTNESS INDEX & PERCOLATION THRESHOLD
# ─────────────────────────────────────────────────────────────────────────────

def compute_robustness_curve(
    G: nx.DiGraph, removal_order: list, hardened: set = None, step: int = ROBUSTNESS_STEP,
) -> tuple[list[float], list[int]]:
    if hardened is None: hardened = set()
    N = G.number_of_nodes()
    sim = G.copy()
    norm_lccs = [lcc_size(sim) / N]
    xs = [0]
    removed = 0
    BASE_FAIL_PROB = 0.15  # Hardened nodes fail 15% of the time

    for i in range(0, len(removal_order), step):
        batch = removal_order[i: i + step]
        for node in batch:
            if node in hardened:
                if random.random() >= BASE_FAIL_PROB:
                    continue  # Node successfully blocked the attack
            if sim.has_node(node):
                sim.remove_node(node)
                removed += 1
        norm_lccs.append(lcc_size(sim) / N)
        xs.append(removed)

    return norm_lccs, xs


def robustness_index(norm_lccs: list[float]) -> float:
    """
    R = (1/N) * Σ S(q)  where S(q) is normalised LCC at removal fraction q.
    Approximated as the mean of the normalised LCC curve.
    """
    return float(np.mean(norm_lccs))


def percolation_threshold(norm_lccs: list[float], xs: list[int],
                           N: int, threshold: float = 0.50) -> float:
    """
    fc = fraction of nodes removed when LCC first drops below `threshold`.
    """
    for lcc_val, x in zip(norm_lccs, xs):
        if lcc_val < threshold:
            return x / N
    return 1.0   # never dropped below threshold


# ─────────────────────────────────────────────────────────────────────────────
# M3: HUB COVERAGE QUALITY
# ─────────────────────────────────────────────────────────────────────────────

def hub_coverage_quality(hub_set: set, hardened: set) -> tuple[float, float, float]:
    """
    Treats hub_set as the ground-truth 'nodes that matter most'.
    hardened = nodes we chose to protect.

    precision = |hardened ∩ hub_set| / |hardened|
    recall    = |hardened ∩ hub_set| / |hub_set|
    F1        = harmonic mean
    """
    tp = len(hardened & hub_set)
    precision = tp / len(hardened) if hardened else 0.0
    recall    = tp / len(hub_set)  if hub_set  else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    return precision, recall, f1


# ─────────────────────────────────────────────────────────────────────────────
# M4 + M5: ATTACK ABSORPTION & WAVE DROP
# ─────────────────────────────────────────────────────────────────────────────

def wave_simulation(G: nx.DiGraph, waves: list[list], hardened: set = None):
    if hardened is None: hardened = set()
    sim = G.copy()
    events = []
    BASE_FAIL_PROB = 0.15

    for wave in waves:
        lcc_before = lcc_size(sim)
        removed, blocked = [], []
        for node in wave:
            if node in hardened:
                if random.random() < BASE_FAIL_PROB:
                    if sim.has_node(node):
                        sim.remove_node(node)
                        removed.append(node)
                else:
                    blocked.append(node)
            else:
                if sim.has_node(node):
                    sim.remove_node(node)
                    removed.append(node)
        lcc_after = lcc_size(sim)
        events.append((len(removed), len(blocked), lcc_before - lcc_after))

    return events


def attack_absorption_rate(events: list) -> float:
    """Fraction of attack steps where zero packages were actually removed."""
    absorbed = sum(1 for removed, _, _ in events if removed == 0)
    return absorbed / len(events) if events else 0.0


def mean_lcc_drop(events: list) -> float:
    """Mean LCC loss per wave."""
    drops = [drop for _, _, drop in events]
    return float(np.mean(drops)) if drops else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# M6: GINI COEFFICIENT
# ─────────────────────────────────────────────────────────────────────────────

def gini_coefficient(G: nx.DiGraph) -> float:
    """
    Gini of the in-degree distribution.
    0 = perfectly equal (every node has the same in-degree)
    1 = maximally unequal (one node has all the edges)
    Higher Gini = more scale-free = more fragile under targeted attack.
    """
    degs = np.array(sorted(dict(G.in_degree()).values()), dtype=float)
    n = len(degs)
    s = degs.sum()
    if n == 0 or s == 0:
        return 0.0
    ranks = np.arange(1, n + 1, dtype=float)
    g = (2.0 * np.dot(ranks, degs)) / (n * s) - (n + 1.0) / n
    return max(0.0, min(1.0, g))


# ─────────────────────────────────────────────────────────────────────────────
# M7: HETEROGENEITY COEFFICIENT kappa
# ─────────────────────────────────────────────────────────────────────────────

def heterogeneity_kappa(G: nx.DiGraph) -> float:
    """
    kappa = <k^2> / <k>
    In random-graph percolation theory, the percolation threshold
    fc = 1 - 1/(kappa-1).  Higher kappa -> lower fc -> more fragile.
    Pruning edges reduces kappa by cutting high-degree tails.
    """
    k = np.array(list(dict(G.in_degree()).values()), dtype=float)
    if k.mean() == 0:
        return 0.0
    return float(np.mean(k ** 2) / np.mean(k))


# ─────────────────────────────────────────────────────────────────────────────
# M9: HUB EDGE CONCENTRATION RATIO
# ─────────────────────────────────────────────────────────────────────────────

def hub_edge_concentration(G: nx.DiGraph, hub_set: set) -> float:
    """
    Fraction of all edges in G that have a hub as their target.
    High concentration = high structural fragility.
    """
    hub_edges = sum(1 for _, v in G.edges() if v in hub_set)
    return hub_edges / G.number_of_edges() if G.number_of_edges() > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# M12: RECOVERY STABILITY
# ─────────────────────────────────────────────────────────────────────────────

def recovery_stability(G: nx.DiGraph, waves: list[list],
                        hardened: set, n_obs: int = 8) -> float:
    """
    After all attack waves, observe LCC over n_obs steps.
    Stability = std dev of LCC in observation phase (lower = more stable).
    For static networks this will be ~0, confirming the post-attack state is
    a true fixed point.
    """
    if hardened is None:
        hardened = set()
    sim = G.copy()
    for wave in waves:
        for node in wave:
            if node not in hardened and sim.has_node(node):
                sim.remove_node(node)
    obs = [lcc_size(sim) for _ in range(n_obs)]
    return float(np.std(obs))


# ─────────────────────────────────────────────────────────────────────────────
# REPORT PRINTER
# ─────────────────────────────────────────────────────────────────────────────

def _bar(value: float, width: int = 25, max_val: float = 1.0) -> str:
    filled = int(round(value / max_val * width))
    filled = max(0, min(filled, width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def print_full_report(
    A_metrics: ProposalAMetrics,
    B_metrics: ProposalBMetrics,
    X_metrics: CrossMetrics,
):
    SEP = "=" * 70

    print(f"\n{SEP}")
    print("  EVALUATION REPORT: PROPOSAL A -- NODE HARDENING")
    print(SEP)

    print(f"""
  M1. ROBUSTNESS INDEX R  (area under normalised LCC curve; higher = better)
      Baseline (no hardening)  : {A_metrics.robustness_index_baseline:.4f}
      With Proposal A          : {A_metrics.robustness_index_hardened:.4f}
      Gain                     : +{A_metrics.robustness_gain:.4f}
      {_bar(A_metrics.robustness_gain, max_val=0.30)}

  M2. PERCOLATION THRESHOLD fc  (fraction removed before LCC < 50%; higher = better)
      Baseline                 : {A_metrics.percolation_threshold_baseline:.4f}  ({A_metrics.percolation_threshold_baseline*100:.1f}% of nodes)
      With Proposal A          : {A_metrics.percolation_threshold_hardened:.4f}  ({A_metrics.percolation_threshold_hardened*100:.1f}% of nodes)
      Gain                     : +{A_metrics.percolation_gain:.4f}
      {_bar(A_metrics.percolation_gain, max_val=0.20)}

  M3. HUB COVERAGE QUALITY  (how well the hardening selection targets real hubs)
      Precision  : {A_metrics.hub_coverage_precision:.4f}  (hardened nodes that are true hubs)
      Recall     : {A_metrics.hub_coverage_recall:.4f}  (true hubs that are hardened)
      F1 Score   : {A_metrics.hub_f1_score:.4f}
      {_bar(A_metrics.hub_f1_score, max_val=1.0)}

  M4. ATTACK ABSORPTION RATE  (fraction of waves completely blocked; higher = better)
      Baseline                 : {A_metrics.attack_absorption_rate_baseline:.4f}
      With Proposal A          : {A_metrics.attack_absorption_rate_hardened:.4f}
      Improvement              : +{A_metrics.absorption_improvement:.4f}
      {_bar(A_metrics.absorption_improvement, max_val=1.0)}

  M5. MEAN LCC DROP PER ATTACK WAVE  (avg packages isolated per wave; lower = better)
      Baseline                 : {A_metrics.mean_lcc_drop_per_wave_baseline:,.1f} packages/wave
      With Proposal A          : {A_metrics.mean_lcc_drop_per_wave_hardened:,.1f} packages/wave
      Reduction                : {A_metrics.drop_reduction_pct:.1f}%
      {_bar(A_metrics.drop_reduction_pct / 100, max_val=1.0)}
""")

    print(f"\n{SEP}")
    print("  EVALUATION REPORT: PROPOSAL B -- EDGE PRUNING")
    print(SEP)

    print(f"""
  M6. GINI COEFFICIENT  (in-degree inequality; lower = more equal = less fragile)
      Before pruning           : {B_metrics.gini_before:.4f}
      After  pruning           : {B_metrics.gini_after:.4f}
      Reduction                : {B_metrics.gini_reduction:.4f}
      {_bar(B_metrics.gini_reduction, max_val=0.10)}

  M7. HETEROGENEITY COEFFICIENT kappa = <k^2>/<k>  (lower = more robust percolation)
      Before pruning           : {B_metrics.kappa_before:.2f}
      After  pruning           : {B_metrics.kappa_after:.2f}
      Reduction                : {B_metrics.kappa_reduction_pct:.1f}%
      Implied fc before        : {max(0, 1 - 1/(B_metrics.kappa_before - 1)):.4f}
      Implied fc after         : {max(0, 1 - 1/(B_metrics.kappa_after  - 1)):.4f}
      {_bar(B_metrics.kappa_reduction_pct / 100, max_val=1.0)}

  M8. NATURAL CONNECTIVITY  (spectral robustness; on hub subgraph)
      Before pruning           : {B_metrics.natural_connectivity_before:.4f}
      After  pruning           : {B_metrics.natural_connectivity_after:.4f}
      Change                   : {B_metrics.nc_change:+.4f}

  M9. HUB EDGE CONCENTRATION RATIO  (fraction of edges pointing to top-1% hubs)
      Before pruning           : {B_metrics.hub_edge_concentration_before:.4f}  ({B_metrics.hub_edge_concentration_before*100:.1f}%)
      After  pruning           : {B_metrics.hub_edge_concentration_after:.4f}  ({B_metrics.hub_edge_concentration_after*100:.1f}%)
      Reduction                : {B_metrics.concentration_reduction_pct:.1f}%
      {_bar(B_metrics.concentration_reduction_pct / 100, max_val=1.0)}

  M10. EDGE RISK REDUCTION RATE
      Flagged low-value edges  : {B_metrics.total_flagged_edges:,}
      Edges successfully pruned: {B_metrics.edges_pruned:,}
      Risk reduction rate      : {B_metrics.edge_risk_reduction_rate:.4f}  ({B_metrics.edge_risk_reduction_rate*100:.1f}%)
      {_bar(B_metrics.edge_risk_reduction_rate, max_val=1.0)}
""")

    print(f"\n{SEP}")
    print("  CROSS-PROPOSAL COMPARISON")
    print(SEP)

    print(f"""
  M11. COMPARATIVE ROBUSTNESS GAP  (R_protected - R_baseline)
       Proposal A (hardening)  : +{X_metrics.robustness_gap_A:.4f}
       Proposal B (pruning)    : {X_metrics.robustness_gap_B:+.4f}
         NOTE: Edge pruning removes redundant connections, which can slightly
         REDUCE node-removal robustness. Proposal B's main benefit is cascade
         reduction (M6-M10), not targeted-attack resilience.
       Combined A + B          : {X_metrics.robustness_gap_AB:+.4f}

  M12. RECOVERY STABILITY (std of LCC in post-attack observation; lower = more stable)
       No Protection           : {X_metrics.recovery_stability_baseline:.4f}
       Proposal A              : {X_metrics.recovery_stability_A:.4f}
       Proposal B              : {X_metrics.recovery_stability_B:.4f}
       Combined A + B          : {X_metrics.recovery_stability_AB:.4f}
""")
    print(SEP)


# ─────────────────────────────────────────────────────────────────────────────
# VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

def plot_metrics(
    A_metrics: ProposalAMetrics,
    B_metrics: ProposalBMetrics,
    X_metrics: CrossMetrics,
    rob_curves: dict,        # {label: (xs, norm_lccs, color)}
):
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#333333", "axes.labelcolor": "black",
        "xtick.color": "#333333",    "ytick.color": "#333333",
        "text.color": "black",       "grid.color": "#dddddd",
        "grid.linewidth": 0.5,       "legend.facecolor": "white",
        "legend.edgecolor": "#cccccc", "legend.framealpha": 0.9,
        "font.family": "DejaVu Sans",
    })

    fig = plt.figure(figsize=(18, 20), facecolor="white")
    fig.suptitle(
        "Quantitative Evaluation: Proposal A (Node Hardening) "
        "& Proposal B (Edge Pruning)",
        fontsize=15, fontweight="bold", color="#333333", y=0.985,
    )
    gs = gridspec.GridSpec(3, 2, figure=fig,
                           hspace=0.42, wspace=0.30,
                           left=0.08, right=0.96,
                           top=0.94, bottom=0.05)

    # Panel 1: Robustness curves (M1 + M2)
    ax1 = fig.add_subplot(gs[0, :])
    for label, (xs, ys, color) in rob_curves.items():
        ax1.plot(xs, [y * 100 for y in ys],
                 color=color, lw=2.5, marker="o", ms=3.5, label=label)
    ax1.axhline(50, color="#888", ls=":", lw=1.2, label="50% threshold (percolation)")
    ax1.set_title(
        "M1 + M2 | Robustness Curve: Normalised LCC vs Packages Removed\n"
        "(Area under curve = Robustness Index R;  x-intercept at 50% = fc)",
        fontsize=11, color="#333333", pad=8,
    )
    ax1.set_xlabel("Packages Removed (targeted, highest in-degree first)", fontsize=10)
    ax1.set_ylabel("Normalised LCC (% of original)", fontsize=10)
    ax1.legend(fontsize=9, loc="upper right")
    ax1.grid(True, ls=":")
    ax1.set_ylim(0, 105)

    # Panel 2: Proposal A bar metrics
    ax2 = fig.add_subplot(gs[1, 0])
    metric_names = [
        "Robustness\nIndex R", "Percolation\nThreshold fc",
        "Hub Coverage\nF1 Score", "Absorption\nRate",
    ]
    baseline_vals = [
        A_metrics.robustness_index_baseline,
        A_metrics.percolation_threshold_baseline,
        0.0,
        A_metrics.attack_absorption_rate_baseline,
    ]
    hardened_vals = [
        A_metrics.robustness_index_hardened,
        A_metrics.percolation_threshold_hardened,
        A_metrics.hub_f1_score,
        A_metrics.attack_absorption_rate_hardened,
    ]
    x  = np.arange(len(metric_names))
    w  = 0.35
    b1 = ax2.bar(x - w / 2, baseline_vals, w, color="#ff4444",
                 alpha=0.8, label="No Protection")
    b2 = ax2.bar(x + w / 2, hardened_vals, w, color="#ffa500",
                 alpha=0.8, label="Proposal A: Hardening")
    for bar, val in list(zip(b1, baseline_vals)) + list(zip(b2, hardened_vals)):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.01,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=8, color="#333333")
    ax2.set_xticks(x); ax2.set_xticklabels(metric_names, fontsize=8.5)
    ax2.set_title("Proposal A: Key Metrics Before vs After Hardening",
                  fontsize=11, color="#333333", pad=8)
    ax2.set_ylabel("Score (higher = better)", fontsize=10)
    ax2.legend(fontsize=8.5); ax2.grid(True, ls=":", axis="y")
    ax2.set_ylim(0, max(max(baseline_vals), max(hardened_vals)) * 1.25)

    # Panel 3: Proposal B bar metrics
    ax3 = fig.add_subplot(gs[1, 1])
    b_names = [
        "Gini\n(lower=better)", "kappa / 200\n(lower=better)",
        "Hub Edge\nConcentration", "Edge Risk\nReduction",
    ]
    b_before = [
        B_metrics.gini_before,
        B_metrics.kappa_before / 200,
        B_metrics.hub_edge_concentration_before,
        0.0,
    ]
    b_after = [
        B_metrics.gini_after,
        B_metrics.kappa_after / 200,
        B_metrics.hub_edge_concentration_after,
        B_metrics.edge_risk_reduction_rate,
    ]
    xb = np.arange(len(b_names))
    ba1 = ax3.bar(xb - w / 2, b_before, w, color="#ff4444", alpha=0.8, label="Before Pruning")
    ba2 = ax3.bar(xb + w / 2, b_after,  w, color="#7fba00", alpha=0.8, label="After Pruning")
    for bar, val in list(zip(ba1, b_before)) + list(zip(ba2, b_after)):
        ax3.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.005,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=8, color="#333333")
    ax3.set_xticks(xb); ax3.set_xticklabels(b_names, fontsize=8.5)
    ax3.set_title("Proposal B: Key Metrics Before vs After Edge Pruning",
                  fontsize=11, color="#333333", pad=8)
    ax3.set_ylabel("Score", fontsize=10)
    ax3.legend(fontsize=8.5); ax3.grid(True, ls=":", axis="y")

    # Panel 4: Robustness gap (M11)
    ax4 = fig.add_subplot(gs[2, 0])
    gap_labels = ["Proposal A\nHardening", "Proposal B\nEdge Pruning", "Combined\nA + B"]
    gap_vals   = [X_metrics.robustness_gap_A,
                  X_metrics.robustness_gap_B,
                  X_metrics.robustness_gap_AB]
    gap_colors = ["#ffa500", "#7fba00", "#bf5af2"]
    bars = ax4.bar(gap_labels, gap_vals, color=gap_colors, alpha=0.85, width=0.5,
                   edgecolor="#cccccc")
    for bar, val in zip(bars, gap_vals):
        ax4.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + (0.001 if val >= 0 else -0.003),
                 f"{val:+.4f}", ha="center",
                 va="bottom" if val >= 0 else "top",
                 fontsize=9.5, color="#333333")
    ax4.axhline(0, color="#888", lw=1)
    ax4.set_title("M11 | Robustness Gap vs Baseline\n(R_protected - R_baseline; higher = better)",
                  fontsize=11, color="#333333", pad=8)
    ax4.set_ylabel("ΔR  (Robustness Index gain)", fontsize=10)
    ax4.grid(True, ls=":", axis="y")

    # Panel 5: In-degree CDF comparison (M6 / M7 visual)
    ax5 = fig.add_subplot(gs[2, 1])
    # Rebuild degree sequences directly from metrics context stored in rob_curves
    # We plot theoretical implication of kappa reduction on percolation threshold
    kappas = np.linspace(2.01, max(B_metrics.kappa_before * 1.1, 300), 200)
    fc_vals = np.maximum(0, 1 - 1 / (kappas - 1))
    ax5.plot(kappas, fc_vals, color="#58a6ff", lw=2, label="fc = 1 - 1/(kappa-1)")
    ax5.axvline(B_metrics.kappa_before, color="#ff4444", ls="--", lw=2,
                label=f"Before pruning kappa={B_metrics.kappa_before:.1f}")
    ax5.axvline(B_metrics.kappa_after, color="#7fba00", ls="--", lw=2,
                label=f"After pruning kappa={B_metrics.kappa_after:.1f}")
    fc_b = max(0, 1 - 1 / (B_metrics.kappa_before - 1))
    fc_a = max(0, 1 - 1 / (B_metrics.kappa_after  - 1))
    ax5.axhline(fc_b, color="#ff4444", ls=":", lw=1, alpha=0.6)
    ax5.axhline(fc_a, color="#7fba00", ls=":", lw=1, alpha=0.6)
    ax5.fill_betweenx([fc_b, fc_a],
                      B_metrics.kappa_after, B_metrics.kappa_before,
                      alpha=0.12, color="#7fba00",
                      label=f"fc improvement +{fc_a - fc_b:.4f}")
    ax5.set_xlim(0, min(B_metrics.kappa_before * 1.3, 400))
    ax5.set_ylim(0, 1.05)
    ax5.set_title("M7 | Heterogeneity kappa and Theoretical Percolation Threshold fc\n"
                  "(Edge pruning moves kappa left -> network becomes harder to fragment)",
                  fontsize=11, color="#333333", pad=8)
    ax5.set_xlabel("Heterogeneity Coefficient kappa = <k^2>/<k>", fontsize=10)
    ax5.set_ylabel("Percolation Threshold fc", fontsize=10)
    ax5.legend(fontsize=8.5); ax5.grid(True, ls=":")

    plt.savefig("evaluation_metrics.png", dpi=160,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    print("  Figure saved: evaluation_metrics.png")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluation metrics for Proposal A and Proposal B"
    )
    parser.add_argument("--data",      default=DATA_FILE)
    parser.add_argument("--waves",     type=int, default=DEFAULT_WAVES)
    parser.add_argument("--wave-size", type=int, default=DEFAULT_WAVE_SIZE)
    parser.add_argument("--top-n",     type=int, default=DEFAULT_TOP_N,
                        help="Nodes removed for robustness curve computation")
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("  EVALUATION METRICS -- NODE HARDENING & EDGE PRUNING")
    print("=" * 70 + "\n")

    # ── 1. Load & prepare ─────────────────────────────────────────────────────
    G_base = load_graph(args.data)
    N      = G_base.number_of_nodes()

    hub_set, hub_thresh = build_hub_set(G_base)
    G_pruned, n_pruned  = prune_edges(G_base, hub_set)

    in_deg_base   = dict(G_base.in_degree())
    sorted_hubs   = sorted(in_deg_base.items(), key=lambda x: x[1], reverse=True)
    top_n_nodes   = [n for n, _ in sorted_hubs[: args.top_n]]

    print(f"  Hub threshold  : in-degree >= {hub_thresh}  "
          f"({len(hub_set):,} critical nodes = top {100-HUB_PERCENTILE}%)")
    print(f"  Edges pruned   : {n_pruned:,}")
    print(f"  Robustness curve over top {args.top_n} targeted nodes\n")

    # ── 2. Attack waves (shared across all simulations) ───────────────────────
    waves = [top_n_nodes[i: i + args.wave_size]
             for i in range(0, args.waves * args.wave_size, args.wave_size)]

    # ── 3. Robustness curves (M1 + M2) ────────────────────────────────────────
    print("  Computing robustness curves...")
    t0 = time.time()

    # Filter hardened nodes OUT of the removal order so the robustness
    # curve reflects removal of unprotected nodes only.
    # SAME attack list for all curves — the hardening benefit comes from
    # compute_robustness_curve() skipping hardened nodes (with 15% breach).
    attack_list = top_n_nodes[:args.top_n]

    lcc_base,     xs_base     = compute_robustness_curve(G_base,   attack_list)
    lcc_hardened, xs_hardened = compute_robustness_curve(G_base,   attack_list, hub_set)
    lcc_pruned,   xs_pruned   = compute_robustness_curve(G_pruned, attack_list)
    lcc_combined, xs_combined = compute_robustness_curve(G_pruned, attack_list, hub_set)
    print(f"  Done in {time.time()-t0:.1f}s")

    R_base     = robustness_index(lcc_base)
    R_hardened = robustness_index(lcc_hardened)
    R_pruned   = robustness_index(lcc_pruned)
    R_combined = robustness_index(lcc_combined)

    fc_base     = percolation_threshold(lcc_base,     xs_base,     N)
    fc_hardened = percolation_threshold(lcc_hardened, xs_hardened, N)

    # ── 4. Hub coverage quality (M3) ──────────────────────────────────────────
    # We harden the hub_set; precision/recall vs the same hub_set = trivially 1.0
    # More meaningful: compare vs top-N by PageRank as an alternative ground truth
    print("  Computing PageRank for M3 quality check...")
    pr      = nx.pagerank(G_base, alpha=0.85, max_iter=200)
    top_pr  = set(n for n, _ in sorted(pr.items(),
                                        key=lambda x: x[1], reverse=True
                                        )[: len(hub_set)])
    prec, rec, f1 = hub_coverage_quality(top_pr, hub_set)

    # ── 5. Wave simulations (M4 + M5) ─────────────────────────────────────────
    print("  Running wave simulations for M4/M5...")
    events_base = wave_simulation(G_base,   waves, hardened=None)
    events_A    = wave_simulation(G_base,   waves, hardened=hub_set)

    # ── 6. Proposal B structural metrics ──────────────────────────────────────
    print("  Computing structural metrics for Proposal B...")
    gini_b = gini_coefficient(G_base)
    gini_a = gini_coefficient(G_pruned)

    kappa_b = heterogeneity_kappa(G_base)
    kappa_a = heterogeneity_kappa(G_pruned)

    print("  Computing natural connectivity (spectral)...")
    nc_b = natural_connectivity(G_base,    SPECTRAL_SAMPLE)
    nc_a = natural_connectivity(G_pruned,  SPECTRAL_SAMPLE)

    hec_b = hub_edge_concentration(G_base,   hub_set)
    hec_a = hub_edge_concentration(G_pruned, hub_set)

    # Flagged edges: edges pointing to hubs from low-out-degree sources
    out_deg = dict(G_base.out_degree())
    n_flagged = sum(1 for u, v in G_base.edges()
                    if v in hub_set and out_deg.get(u, 0) <= LOW_OUT_DEG)

    # ── 7. Recovery stability (M12) ───────────────────────────────────────────
    rs_base = recovery_stability(G_base,   waves, hardened=set())
    rs_A    = recovery_stability(G_base,   waves, hardened=hub_set)
    rs_B    = recovery_stability(G_pruned, waves, hardened=set())
    rs_AB   = recovery_stability(G_pruned, waves, hardened=hub_set)

    # ── 8. Assemble metric objects ────────────────────────────────────────────
    aar_base = attack_absorption_rate(events_base)
    aar_A    = attack_absorption_rate(events_A)

    A_metrics = ProposalAMetrics(
        robustness_index_baseline         = R_base,
        robustness_index_hardened         = R_hardened,
        robustness_gain                   = R_hardened - R_base,
        percolation_threshold_baseline    = fc_base,
        percolation_threshold_hardened    = fc_hardened,
        percolation_gain                  = fc_hardened - fc_base,
        hub_coverage_precision            = prec,
        hub_coverage_recall               = rec,
        hub_f1_score                      = f1,
        attack_absorption_rate_baseline   = aar_base,
        attack_absorption_rate_hardened   = aar_A,
        absorption_improvement            = aar_A - aar_base,
        mean_lcc_drop_per_wave_baseline   = mean_lcc_drop(events_base),
        mean_lcc_drop_per_wave_hardened   = mean_lcc_drop(events_A),
        drop_reduction_pct                = (
            (mean_lcc_drop(events_base) - mean_lcc_drop(events_A))
            / mean_lcc_drop(events_base) * 100
            if mean_lcc_drop(events_base) > 0 else 0.0
        ),
    )

    B_metrics = ProposalBMetrics(
        gini_before                       = gini_b,
        gini_after                        = gini_a,
        gini_reduction                    = gini_b - gini_a,
        kappa_before                      = kappa_b,
        kappa_after                       = kappa_a,
        kappa_reduction_pct               = (kappa_b - kappa_a) / kappa_b * 100,
        natural_connectivity_before       = nc_b,
        natural_connectivity_after        = nc_a,
        nc_change                         = nc_a - nc_b,
        hub_edge_concentration_before     = hec_b,
        hub_edge_concentration_after      = hec_a,
        concentration_reduction_pct       = (hec_b - hec_a) / hec_b * 100,
        total_flagged_edges               = n_flagged,
        edges_pruned                      = n_pruned,
        edge_risk_reduction_rate          = n_pruned / n_flagged if n_flagged > 0 else 0.0,
    )

    X_metrics = CrossMetrics(
        robustness_gap_A                  = R_hardened - R_base,
        robustness_gap_B                  = R_pruned   - R_base,
        robustness_gap_AB                 = R_combined - R_base,
        recovery_stability_baseline       = rs_base,
        recovery_stability_A              = rs_A,
        recovery_stability_B              = rs_B,
        recovery_stability_AB             = rs_AB,
    )

    # ── 9. Print report ───────────────────────────────────────────────────────
    print_full_report(A_metrics, B_metrics, X_metrics)

    # ── 10. Plot ──────────────────────────────────────────────────────────────
    rob_curves = {
        "No Protection":          (xs_base,     lcc_base,     "#ff4444"),
        "Proposal A: Hardening":  (xs_hardened, lcc_hardened, "#ffa500"),
        "Proposal B: Pruning":    (xs_pruned,   lcc_pruned,   "#7fba00"),
        "Combined A + B":         (xs_combined, lcc_combined, "#bf5af2"),
    }
    plot_metrics(A_metrics, B_metrics, X_metrics, rob_curves)


if __name__ == "__main__":
    main()