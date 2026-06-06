"""
baseline_comparison.py  (Ultimate Academic Edition)
===================================================
Compares TNHP and Advanced TNHP against classic baselines.

New Features in this version:
  1. Advanced TNHP: Uses Approximate Betweenness Centrality to find and 
     protect structural "Hidden Bridges".
  2. Dual Attack Scenarios: Evaluates robustness against both PageRank-targeted 
     attacks (standard) AND Betweenness-targeted attacks (Bridge Attacks).
  3. Fragmentation Tracking: Measures how many isolated "islands" the network 
     shatters into during an attack (Shatter Resistance).
  4. Academic Theme: Outputs a clean, white-background 4-panel figure formatted 
     specifically for IEEE paper inclusion.
"""

import argparse
import math
import sys
import time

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

MASTER_SEED = 42
rng_global  = np.random.default_rng(MASTER_SEED)

DATA_FILE       = "npm_data.csv"
HUB_PCTILE      = 99
BETA_CASCADE    = 0.40
MC_TRIALS       = 20
ROB_STEP        = 20     # Step size for node removal
ATTACK_BUDGET   = 2000   # Total nodes removed in robustness simulation


# ── GRAPH HELPERS ─────────────────────────────────────────────────────────────

def load_graph(path: str) -> nx.DiGraph:
    print(f"  Loading '{path}'...")
    df = pd.read_csv(path).dropna()
    G  = nx.from_pandas_edgelist(
        df, source="source", target="target", create_using=nx.DiGraph()
    )
    print(f"  {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    return G

def lcc_size(g: nx.DiGraph) -> int:
    if g.number_of_nodes() == 0:
        return 0
    return len(max(nx.weakly_connected_components(g), key=len))


# ── IMMUNISATION STRATEGIES ───────────────────────────────────────────────────

def strategy_tnhp_advanced(G: nx.DiGraph, budget: int, pr: dict, bc: dict) -> set:
    """
    TNHP-Advanced: 3-Factor Log-Scaled Composite Score.
    Uses Approximate Betweenness to find hidden structural bridges.
    """
    in_deg = dict(G.in_degree())
    
    log_in = {n: math.log2(d + 1) for n, d in in_deg.items()}
    log_pr = {n: math.log2(p * 1e6 + 1) for n, p in pr.items()}
    log_bc = {n: math.log2(b * 1e6 + 1) for n, b in bc.items()}
    
    max_in = max(log_in.values()) or 1
    max_pr = max(log_pr.values()) or 1
    max_bc = max(log_bc.values()) or 1
    
    scores = {}
    for n in G.nodes():
        # 35% PageRank + 35% In-Degree + 30% Betweenness
        scores[n] = (
            0.35 * (log_pr[n] / max_pr) + 
            0.35 * (log_in[n] / max_in) +
            0.30 * (log_bc[n] / max_bc)
        )
        
    return set(sorted(scores, key=scores.get, reverse=True)[:budget])


def strategy_tnhp_standard(G: nx.DiGraph, budget: int, pr: dict) -> set:
    """Standard TNHP (Degree + PageRank only)"""
    in_deg = dict(G.in_degree())
    
    log_in = {n: math.log2(d + 1) for n, d in in_deg.items()}
    log_pr = {n: math.log2(p * 1e6 + 1) for n, p in pr.items()}
    max_in = max(log_in.values()) or 1
    max_pr = max(log_pr.values()) or 1
    
    scores = {}
    for n in G.nodes():
        scores[n] = 0.60 * (log_pr[n] / max_pr) + 0.40 * (log_in[n] / max_in)
    return set(sorted(scores, key=scores.get, reverse=True)[:budget])


def strategy_random(G: nx.DiGraph, budget: int, seed: int = 1) -> set:
    rng   = np.random.default_rng(seed)
    nodes = np.array(list(G.nodes()))
    idx   = rng.choice(len(nodes), size=min(budget, len(nodes)), replace=False)
    return set(nodes[idx].tolist())


def strategy_acquaintance(G: nx.DiGraph, budget: int, seed: int = 2) -> set:
    rng     = np.random.default_rng(seed)
    Gu      = G.to_undirected()
    nodes   = np.array(list(G.nodes()))
    counts: dict[str, int] = {}
    
    probe_idx = rng.choice(len(nodes), size=2 * budget, replace=True)
    for idx in probe_idx:
        node = nodes[idx]
        nbrs = list(Gu.neighbors(node))
        if nbrs:
            chosen = nbrs[rng.integers(len(nbrs))]
            counts[chosen] = counts.get(chosen, 0) + 1

    ranked = sorted(counts, key=counts.get, reverse=True)
    result = set(ranked[:budget])

    if len(result) < budget:
        in_deg    = dict(G.in_degree())
        remaining = sorted(
            (n for n in G.nodes() if n not in result),
            key=lambda x: in_deg[x], reverse=True
        )
        result.update(remaining[:budget - len(result)])
    return result


def strategy_degree_threshold(G: nx.DiGraph, budget: int) -> set:
    in_deg = dict(G.in_degree())
    return set(sorted(in_deg, key=in_deg.get, reverse=True)[:budget])


# ── EVALUATION FUNCTIONS ──────────────────────────────────────────────────────

def robustness_curve(G: nx.DiGraph, removal_order: list, hardened: set, N: int) -> tuple:
    """
    Simulates targeted attack. 
    Returns: LCC sizes, Fragmentation Counts (number of components), and X-axis steps.
    """
    sim  = G.copy()
    lccs = [lcc_size(sim) / N]
    frags = [nx.number_weakly_connected_components(sim)]
    xs   = [0]
    removed = 0
    
    for i in range(0, len(removal_order), ROB_STEP):
        batch = removal_order[i: i + ROB_STEP]
        for node in batch:
            if node in hardened:
                continue
            if sim.has_node(node):
                sim.remove_node(node)
                removed += 1
                
        lccs.append(lcc_size(sim) / N)
        frags.append(nx.number_weakly_connected_components(sim))
        xs.append(removed)
        
    return lccs, frags, xs


def cascade_mc(G: nx.DiGraph, seeds: list, hardened: set,
               beta: float, n_trials: int) -> tuple:
    finals = []
    for t in range(n_trials):
        trial_rng = np.random.default_rng(t * 137 + MASTER_SEED)
        infected  = set(seeds)  
        newly     = set(infected)
        for _ in range(12):
            nxt = set()
            for node in newly:
                effective_beta = beta * 0.2 if node in hardened else beta
                for pred in G.predecessors(node):
                    if pred not in infected:
                        rec_beta = effective_beta * 0.2 if pred in hardened else effective_beta
                        if trial_rng.random() < rec_beta:
                            nxt.add(pred)
            infected.update(nxt)
            newly = nxt
            if not newly:
                break
        finals.append(len(infected))

    return float(np.mean(finals)), float(np.std(finals))


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default=DATA_FILE)
    parser.add_argument("--budget", type=int, default=534)
    parser.add_argument("--trials", type=int, default=MC_TRIALS)
    args = parser.parse_args()

    print("\n" + "=" * 68)
    print("  ULTIMATE COMPARATIVE EVALUATION (IEEE Academic Edition)")
    print(f"  Budget: {args.budget} nodes  |  Cascade: {args.trials} trials")
    print("=" * 68 + "\n")

    G = load_graph(args.data)
    N = G.number_of_nodes()
    
    print("  Computing Global PageRank...")
    pr = nx.pagerank(G, alpha=0.85, max_iter=200)
    
    print("  Computing Approximate Betweenness Centrality (k=100)...")
    bc = nx.betweenness_centrality(G, k=100, seed=MASTER_SEED)

    # Define Attack Sequences
    cascade_seeds = sorted(pr, key=pr.get, reverse=True)[:5]
    attack_pr     = sorted(pr, key=pr.get, reverse=True)
    attack_bridge = sorted(bc, key=bc.get, reverse=True)

    print(f"\n  Building {args.budget}-node immunisation sets...")
    t0 = time.time()

    strategies = {
        "No Protection":             set(),
        "TNHP-Advanced (ours)":      strategy_tnhp_advanced(G, args.budget, pr, bc),
        "TNHP-Standard":             strategy_tnhp_standard(G, args.budget, pr),
        "Degree-Threshold":          strategy_degree_threshold(G, args.budget),
        "Acquaintance Immunisation": strategy_acquaintance(G, args.budget, seed=2),
    }
    print(f"  Done in {time.time()-t0:.1f}s")

    print("\n  Running Attack Scenarios & Cascade Simulations...")
    results = {}

    for name, hardened in strategies.items():
        print(f"  >> {name}")
        
        # 1. PageRank Attack
        lcc_pr, frag_pr, xs_pr = robustness_curve(G, attack_pr[:ATTACK_BUDGET], hardened, N)
        
        # 2. Bridge Attack
        lcc_br, frag_br, xs_br = robustness_curve(G, attack_bridge[:ATTACK_BUDGET], hardened, N)
        
        # 3. Malware Cascade
        cas_mean, cas_std = cascade_mc(G, cascade_seeds, hardened, BETA_CASCADE, args.trials)

        results[name] = {
            "xs_pr": xs_pr,       "lcc_pr": lcc_pr,
            "xs_br": xs_br,       "lcc_br": lcc_br,   "frag_br": frag_br,
            "cas_mean": cas_mean, "cas_std": cas_std,
        }
        
    _plot_academic(results, args.budget)


# ── ACADEMIC PLOTTING ────────────────────────────────────────────────────────

def _plot_academic(results: dict, budget: int):
    # White background academic theme
    plt.rcParams.update({
        "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#000000",   "axes.labelcolor": "#000000",
        "xtick.color": "#000000",      "ytick.color": "#000000",
        "text.color": "#000000",       "grid.color": "#e5e5e5",
        "grid.linewidth": 0.8,         "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#000000", "font.family": "DejaVu Sans",
    })

    COLORS = {
        "No Protection":             "#ff4444",
        "TNHP-Advanced (ours)":      "#bf5af2", # Advanced pops in purple
        "TNHP-Standard":             "#ffa500",
        "Degree-Threshold":          "#58a6ff",
        "Acquaintance Immunisation": "#7fba00",
    }

    fig = plt.figure(figsize=(18, 16), facecolor="#ffffff")
    fig.suptitle(
        f"Comparative Analysis: Advanced Centrality Defense vs Traditional Baselines\n"
        f"Protection Budget: {budget} Nodes (Top 1%)",
        fontsize=14, fontweight="bold", y=0.96
    )
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25,
                           left=0.08, right=0.96, top=0.90, bottom=0.08)

    names = list(results.keys())

    # ── Panel 1: Robustness against PageRank Attack
    ax1 = fig.add_subplot(gs[0, 0])
    for name, r in results.items():
        lw = 3.5 if name == "TNHP-Advanced (ours)" else (2.5 if name == "TNHP-Standard" else 1.8)
        ls = "-" if name != "No Protection" else "--"
        ax1.plot(r["xs_pr"], [v * 100 for v in r["lcc_pr"]],
                 color=COLORS[name], lw=lw, ls=ls, label=name)
    ax1.axhline(50, color="#888", ls=":", lw=1.2)
    ax1.set_title("A: Network Robustness (PageRank-Targeted Attack)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Nodes Removed", fontsize=10)
    ax1.set_ylabel("Largest Connected Component (%)", fontsize=10)
    ax1.legend(fontsize=9)
    ax1.grid(True, ls=":")
    ax1.set_ylim(0, 105)

    # ── Panel 2: Robustness against Bridge Attack (Betweenness)
    ax2 = fig.add_subplot(gs[0, 1])
    for name, r in results.items():
        lw = 3.5 if name == "TNHP-Advanced (ours)" else (2.5 if name == "TNHP-Standard" else 1.8)
        ls = "-" if name != "No Protection" else "--"
        ax2.plot(r["xs_br"], [v * 100 for v in r["lcc_br"]],
                 color=COLORS[name], lw=lw, ls=ls, label=name)
    ax2.set_title("B: Network Robustness (Bridge-Targeted Attack)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Nodes Removed", fontsize=10)
    ax2.set_ylabel("Largest Connected Component (%)", fontsize=10)
    ax2.grid(True, ls=":")
    ax2.set_ylim(0, 105)

    # ── Panel 3: Network Fragmentation under Bridge Attack
    ax3 = fig.add_subplot(gs[1, 0])
    for name, r in results.items():
        lw = 3.5 if name == "TNHP-Advanced (ours)" else (2.5 if name == "TNHP-Standard" else 1.8)
        ls = "-" if name != "No Protection" else "--"
        # Plot fragmentation (lower is better)
        ax3.plot(r["xs_br"], r["frag_br"], color=COLORS[name], lw=lw, ls=ls, label=name)
    ax3.set_title("C: Network Fragmentation (Shatter Resistance)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Nodes Removed (Bridge-Targeted Attack)", fontsize=10)
    ax3.set_ylabel("Number of Isolated Components (Lower = Better)", fontsize=10)
    ax3.grid(True, ls=":")

    # ── Panel 4: Cascade Final Infections
    ax4 = fig.add_subplot(gs[1, 1])
    means = [results[n]["cas_mean"] for n in names]
    stds  = [results[n]["cas_std"]  for n in names]
    
    bars = ax4.bar(range(len(names)), means, color=[COLORS[n] for n in names], 
                   alpha=0.85, width=0.6, edgecolor="black", linewidth=1.0,
                   yerr=stds, capsize=5, error_kw={"color": "black", "lw": 1.2})

    for bar, mean, std in zip(bars, means, stds):
        y_text = mean + std + max(means) * 0.02
        ax4.text(bar.get_x() + bar.get_width() / 2, y_text,
                 f"{mean:.0f}", ha="center", va="bottom",
                 fontsize=10, color="black", fontweight="bold")

    ax4.set_xticks(range(len(names)))
    ax4.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=9)
    ax4.set_title(f"D: Malware Cascade Final Infections (β={BETA_CASCADE})", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Infected Packages (Lower = Better)", fontsize=10)
    ax4.grid(True, ls=":", axis="y")

    fname = "comparative_analysis_final.png"
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"\n  Saved Academic Figure: {fname}")
    plt.close()

if __name__ == "__main__":
    main()