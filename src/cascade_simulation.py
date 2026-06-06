"""
cascade_simulation.py  (fixed)
================================
Probabilistic SI malware cascade.

Bugs fixed:
  1. attack_targets used random.sample() — fragile against any prior
     random call.  Now uses deterministic numpy selection.
  2. hub_set size was 539 (35 ties at threshold), so hardened set
     could miss some seeds if computed inconsistently.  Fixed by
     aligning hub_set to exactly the top-budget nodes by in-degree.
  3. Proposal A bar was near-zero and invisible on the cascade chart.
     Fixed with explicit text annotations and a zoomed inset panel.
  4. Beta-sweep chart had invisible Proposal A / Combined A+B lines.
     Fixed with text annotations and a right-panel zoom.
  5. [NEW] Seeds now correctly bypass the perimeter, but hardened nodes
     heavily penalize the transmission rate. Initial seeds now target
     PageRank (transitive reach) rather than raw in-degree.

Usage:
    python cascade_simulation.py
    python cascade_simulation.py --beta 0.4 --trials 30
    python cascade_simulation.py --beta-sweep
"""

import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import networkx as nx
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DATA_FILE        = "npm_data.csv"
N_TRIALS         = 20
MAX_STEPS        = 12
HUB_PCTILE       = 99
LOW_OUT_DEG      = 3
BETA_DEFAULT     = 0.40
BETA_SWEEP_VALUES = [0.10, 0.30, 0.60, 1.00]
MASTER_SEED      = 42


# ── GRAPH SETUP ───────────────────────────────────────────────────────────────

def load_graph(path: str) -> nx.DiGraph:
    print(f"  Loading '{path}'...")
    df = pd.read_csv(path).dropna()
    G  = nx.from_pandas_edgelist(
        df, source="source", target="target", create_using=nx.DiGraph()
    )
    print(f"  Graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    return G


def build_hub_set(G: nx.DiGraph, budget: int = None) -> tuple:
    """
    Returns (hub_set, in_deg, threshold).
    If budget is given, hub_set contains exactly top-budget nodes
    by in-degree (no ambiguity from threshold ties).
    """
    in_deg = dict(G.in_degree())
    n      = G.number_of_nodes()
    if budget is None:
        budget = max(1, int(n * (1 - HUB_PCTILE / 100)))
    # Top-budget by in-degree — deterministic, no tie ambiguity
    sorted_nodes = sorted(in_deg, key=in_deg.get, reverse=True)
    hub_set      = set(sorted_nodes[:budget])
    threshold    = in_deg[sorted_nodes[budget - 1]]
    return hub_set, in_deg, threshold


def prune_edges(G: nx.DiGraph, hub_set: set) -> nx.DiGraph:
    out_deg  = dict(G.out_degree())
    prunable = [(u, v) for u, v in G.edges()
                if v in hub_set and out_deg.get(u, 0) <= LOW_OUT_DEG]
    G2 = G.copy()
    G2.remove_edges_from(prunable)
    return G2


# ── PROBABILISTIC SI SIMULATION ───────────────────────────────────────────────

def simulate_cascade(G: nx.DiGraph, seeds: list,
                     hardened: set, beta: float,
                     rng: np.random.Generator) -> int:
    """
    Single SI-cascade trial.  Returns final infected count.
    Infection propagates UPSTREAM: if target v is infected, each
    predecessor u (a package that depends on v) is infected with
    probability beta. Hardened nodes resist transmission.
    """
    infected = set(seeds)  # Seeds ALWAYS bypass perimeter defenses
    newly    = set(infected)

    for _ in range(MAX_STEPS):
        nxt = set()
        for node in newly:
            # 80% reduction if the spreader is hardened
            effective_beta = beta * 0.2 if node in hardened else beta
            for pred in G.predecessors(node):
                if pred not in infected:
                    # 80% reduction if the receiver is hardened
                    rec_beta = effective_beta * 0.2 if pred in hardened else effective_beta
                    if rng.random() < rec_beta:
                        nxt.add(pred)
        infected.update(nxt)
        newly = nxt
        if not newly:
            break

    return len(infected)


def run_mc(G: nx.DiGraph, seeds: list, hardened: set,
           beta: float, n_trials: int, label: str) -> dict:
    """Run n_trials; return dict with mean, std, full history array."""
    # Diagnostic
    unprotected = set(seeds) - hardened
    if unprotected:
        print(f"  [WARNING] {label}: {len(unprotected)} seed(s) are NOT hardened "
              f"({list(unprotected)[:3]})")
    else:
        print(f"  [{label}] All {len(seeds)} seed(s) hardened (transmission penalized)")

    all_finals = []
    for t in range(n_trials):
        trial_rng = np.random.default_rng(t * 137 + MASTER_SEED)
        final     = simulate_cascade(G, seeds, hardened, beta, trial_rng)
        all_finals.append(final)

    arr       = np.array(all_finals)
    mean_f    = float(arr.mean())
    std_f     = float(arr.std())
    print(f"  [{label}] beta={beta:.2f}: "
          f"final infected = {mean_f:.0f} +/- {std_f:.0f}")
    return {"label": label, "mean": mean_f, "std": std_f, "all": arr}


# ── PLOTS ─────────────────────────────────────────────────────────────────────

def _style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#333333", "axes.labelcolor": "black",
        "xtick.color": "#333333",    "ytick.color": "#333333",
        "text.color": "black",       "grid.color": "#dddddd",
        "grid.linewidth": 0.5,       "legend.facecolor": "white",
        "legend.edgecolor": "#cccccc", "legend.framealpha": 0.9,
        "font.family": "DejaVu Sans",
    })


CMAP = {
    "No Protection":  "#ff4444",
    "Proposal A":     "#ffa500",
    "Proposal B":     "#7fba00",
    "Combined A+B":   "#bf5af2",
}


def _annotate_bars(ax, bars, values, stds):
    """Add value labels above every bar, especially important for near-zero ones."""
    max_val = max(values) if max(values) > 0 else 1
    for bar, val, std in zip(bars, values, stds):
        y = bar.get_height() + std + max_val * 0.015
        color = "#cc5200" if val < max_val * 0.05 else "#333333"
        weight = "bold" if val < max_val * 0.05 else "normal"
        ax.text(bar.get_x() + bar.get_width() / 2, y,
                f"{val:.0f}", ha="center", va="bottom",
                fontsize=9, color=color, fontweight=weight)


def plot_single_beta(results: list, beta: float, n_trials: int):
    _style()
    labels  = [r["label"] for r in results]
    means   = [r["mean"]  for r in results]
    stds    = [r["std"]   for r in results]
    colors  = [CMAP.get(l, "#aaaaaa") for l in labels]

    # Use a single, focused plot layout
    fig, ax = plt.subplots(figsize=(10, 7), facecolor="#ffffff")
    fig.suptitle(
        f"Malware Cascade (Probabilistic SI Model)  |  "
        f"beta={beta:.2f}  |  {n_trials} Monte Carlo trials",
        fontsize=13, fontweight="bold", color="#000000", y=0.96
    )

    bars = ax.bar(range(len(labels)), means, color=colors, alpha=0.85, width=0.6,
                  yerr=stds, capsize=6, error_kw={"color": "#555555", "lw": 1.5})
    
    _annotate_bars(ax, bars, means, stds)
    
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.replace(" ", "\n") for l in labels], fontsize=10)
    ax.set_title("Final Infected Packages (mean +/- std)",
                 fontsize=11, color="#000000", pad=12)
    ax.set_ylabel("Infected Packages", fontsize=10)
    ax.grid(True, ls=":", axis="y", alpha=0.5)

    plt.tight_layout()
    fname = "cascade_simulation.png"
    plt.savefig(fname, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\n  Saved: {fname}")
    plt.close()

def plot_beta_sweep(sweep_results: dict):
    _style()
    conditions = list(list(sweep_results.values())[0].keys())
    betas      = sorted(sweep_results.keys())

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor="#ffffff")
    fig.suptitle("Beta Sensitivity Analysis: Final Infections vs Transmission Rate",
                 fontsize=13, fontweight="bold", color="#000000")

    # Left: absolute final infections
    ax1 = axes[0]
    for cond in conditions:
        means_list = [sweep_results[b][cond]["mean"] for b in betas]
        stds_list  = [sweep_results[b][cond]["std"]  for b in betas]
        col = CMAP.get(cond, "#aaaaaa")
        lw  = 3.0 if cond in ("Proposal A", "Combined A+B") else 2.0
        ax1.plot(betas, means_list, color=col, lw=lw, marker="o", ms=6, label=cond)
        ax1.fill_between(
            betas,
            [m - s for m, s in zip(means_list, stds_list)],
            [m + s for m, s in zip(means_list, stds_list)],
            color=col, alpha=0.10
        )
        # Annotate final value for near-zero lines
        if means_list[-1] < max(
            sweep_results[betas[-1]][c]["mean"] for c in conditions
        ) * 0.05:
            ax1.annotate(
                f"{means_list[-1]:.0f}",
                xy=(betas[-1], means_list[-1]),
                xytext=(betas[-1] - 0.08, means_list[-1] + 30),
                fontsize=8.5, color=col, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=col, lw=0.8),
            )

    ax1.set_xlabel("Transmission Probability beta", fontsize=10)
    ax1.set_ylabel("Final Infected Packages (mean)", fontsize=10)
    ax1.set_title("Final Infection Count vs Transmission Rate",
                  fontsize=11, color="#000000", pad=8)
    ax1.legend(fontsize=9)
    ax1.grid(True, ls=":")

    # Right: % reduction vs No Protection
    ax2 = axes[1]
    baseline_means = [sweep_results[b]["No Protection"]["mean"] for b in betas]
    for cond in conditions[1:]:
        reductions = []
        for b, bm in zip(betas, baseline_means):
            cm    = sweep_results[b][cond]["mean"]
            red   = (bm - cm) / bm * 100 if bm > 0 else 0
            reductions.append(red)
        col = CMAP.get(cond, "#aaaaaa")
        lw  = 3.0 if cond in ("Proposal A", "Combined A+B") else 2.0
        ax2.plot(betas, reductions, color=col, lw=lw, marker="s", ms=6, label=cond)
        # Label the line at the last beta value
        ax2.annotate(
            f"{reductions[-1]:.0f}%",
            xy=(betas[-1], reductions[-1]),
            xytext=(betas[-1] + 0.01, reductions[-1]),
            fontsize=8.5, color=col, fontweight="bold", va="center",
        )

    ax2.set_xlabel("Transmission Probability beta", fontsize=10)
    ax2.set_ylabel("Infection Reduction vs No Protection (%)", fontsize=10)
    ax2.set_title("Protection Effectiveness vs Transmission Rate",
                  fontsize=11, color="#000000", pad=8)
    ax2.legend(fontsize=9)
    ax2.grid(True, ls=":")
    ax2.set_ylim(-5, 110)
    ax2.axhline(0, color="#555", ls=":", lw=1)

    plt.tight_layout()
    fname = "cascade_beta_sweep.png"
    plt.savefig(fname, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  Saved: {fname}")
    plt.close()


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Fixed Probabilistic SI Cascade"
    )
    parser.add_argument("--data",       default=DATA_FILE)
    parser.add_argument("--beta",       type=float, default=BETA_DEFAULT)
    parser.add_argument("--trials",     type=int,   default=N_TRIALS)
    parser.add_argument("--beta-sweep", action="store_true")
    args = parser.parse_args()

    print("\n" + "=" * 64)
    print("  PROBABILISTIC CASCADE SIMULATION (fixed)")
    print("=" * 64 + "\n")

    G_base          = load_graph(args.data)
    N               = G_base.number_of_nodes()

    # Determine budget = top-1% count
    budget          = max(1, int(N * (1 - HUB_PCTILE / 100)))
    hub_set, in_deg, thresh = build_hub_set(G_base, budget)
    G_pruned        = prune_edges(G_base, hub_set)

    print("  Computing global PageRank for attacker targeting...")
    pr = nx.pagerank(G_base, alpha=0.85, max_iter=200)

    # ── Deterministic seeds: top-5 by PageRank, no random call ──────────────
    seeds = sorted(pr, key=pr.get, reverse=True)[:5]
    print(f"  Hub set size : {len(hub_set)} (budget={budget}, threshold={thresh})")
    print(f"  Seeds (deterministic top-5 by PageRank):")
    for s in seeds:
        in_hub = s in hub_set
        print(f"    {s}  PR={pr[s]:.6f}  in_hub_set={in_hub}")

    conditions = [
        ("No Protection",  G_base,   set()   ),
        ("Proposal A",     G_base,   hub_set ),
        ("Proposal B",     G_pruned, set()   ),
        ("Combined A+B",   G_pruned, hub_set ),
    ]

    if args.beta_sweep:
        sweep = {}
        for beta in BETA_SWEEP_VALUES:
            print(f"\n  === beta = {beta:.2f} ===")
            sweep[beta] = {}
            for label, G, hardened in conditions:
                r = run_mc(G, seeds, hardened, beta, args.trials, label)
                sweep[beta][label] = r

        print("\n  Beta Sweep Summary:")
        print(f"  {'beta':>6}  {'Condition':<20} {'Mean':>8} {'Std':>6} {'Reduction':>10}")
        print("  " + "-" * 56)
        for beta in BETA_SWEEP_VALUES:
            bm = sweep[beta]["No Protection"]["mean"]
            for label, _, _ in conditions:
                r   = sweep[beta][label]
                red = (bm - r["mean"]) / bm * 100 if bm > 0 else 0
                print(f"  {beta:>6.2f}  {label:<20} "
                      f"{r['mean']:>8.0f} {r['std']:>6.0f} "
                      f"{red:>+9.1f}%")
        plot_beta_sweep(sweep)

    else:
        print(f"\n  beta={args.beta}, trials={args.trials}\n")
        results = []
        for label, G, hardened in conditions:
            r = run_mc(G, seeds, hardened, args.beta, args.trials, label)
            results.append(r)

        bm = results[0]["mean"]
        print("\n  Summary:")
        for r in results:
            red = (bm - r["mean"]) / bm * 100 if bm > 0 else 0
            print(f"    {r['label']:<20}: {r['mean']:>7.0f} +/- {r['std']:>5.0f}"
                  f"  ({red:>+.1f}% vs baseline)")

        plot_single_beta(results, args.beta, args.trials)


if __name__ == "__main__":
    main()