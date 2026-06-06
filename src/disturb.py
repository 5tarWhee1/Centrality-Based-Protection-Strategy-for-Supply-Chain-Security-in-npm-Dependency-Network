"""
disturb.py  (enhanced)
=======================
Multi-wave disturbance simulation with realistic, typed attack methods.

Each attack method models a different real-world threat vector and carries
a distinct breach probability against hardened Critical Nodes:

  credential_stuffing  -- attacker tries leaked credentials; 2FA blocks most
  social_engineering   -- phishing / impersonation of maintainer; moderate success
  zero_day_exploit     -- unpatched vulnerability in publish pipeline; high success
  insider_threat       -- compromised maintainer with legitimate access; very high
  supply_chain_poison  -- typosquatting / dependency confusion; medium success

Breach probability also scales with the target node's COMPLIANCE DEFICIT:
  - A fully compliant Critical Node is harder to breach (multiplier 0.5)
  - A non-compliant Critical Node is easier (multiplier 1.5)

Usage:
    python disturb.py --scenario targeted --attack-method zero_day_exploit
    python disturb.py --scenario mixed    --attack-method social_engineering
    python disturb.py --compare-methods          # run all 5 methods, one plot
    python disturb.py --waves 5 --wave-size 20
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
from dataclasses import dataclass, field
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import networkx as nx
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    pass  # Encoding is handled by PYTHONIOENCODING= environment variable.

random.seed(42)
np.random.seed(42)

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATA_FILE         = "npm_data.csv"
HUB_PERCENTILE    = 99
LOW_OUT_DEG       = 1
DEFAULT_WAVES     = 5
DEFAULT_WAVE_SIZE = 20
RECOVERY_STEPS    = 8

# ── ATTACK METHODS ────────────────────────────────────────────────────────────
# Each entry: (display_name, base_breach_probability, description)
# Base probability = chance of breaking through a FULLY COMPLIANT hardened node.
# Non-compliant nodes are easier; see compliance_multiplier() below.

ATTACK_METHODS: dict[str, dict] = {
    "credential_stuffing": {
        "name":        "Credential Stuffing",
        "p_breach":    0.03,
        "color":       "#ff6b6b",
        "description": "Attacker uses leaked credential databases to try maintainer "
                       "accounts. Mandatory 2FA on Critical Nodes blocks ~97% of attempts.",
    },
    "social_engineering": {
        "name":        "Social Engineering / Phishing",
        "p_breach":    0.10,
        "color":       "#ffa500",
        "description": "Targeted phishing or impersonation of a maintainer. 2FA provides "
                       "strong but not perfect protection; code-audit requirements slow "
                       "the attacker even after access is gained.",
    },
    "supply_chain_poison": {
        "name":        "Supply Chain Poisoning",
        "p_breach":    0.18,
        "color":       "#ffdd57",
        "description": "Typosquatting, dependency confusion, or compromising an upstream "
                       "package. Locked versioning and daily integrity checks reduce "
                       "effectiveness but cannot fully prevent it.",
    },
    "zero_day_exploit": {
        "name":        "Zero-Day Exploit",
        "p_breach":    0.28,
        "color":       "#ff4ecd",
        "description": "Exploitation of an unpatched vulnerability in the npm publish "
                       "pipeline or registry API. Automated dependency scanning and "
                       "manual audits reduce the window of exposure.",
    },
    "insider_threat": {
        "name":        "Insider Threat",
        "p_breach":    0.42,
        "color":       "#bf5af2",
        "description": "A legitimate maintainer is coerced or acts maliciously. The "
                       "hardest attack to block — even locked versioning can be bypassed "
                       "by an authorised insider. Multi-maintainer audit requirements "
                       "provide partial mitigation.",
    },
}


# ── DATA STRUCTURES ──────────────────────────────────────────────────────────

@dataclass
class WaveEvent:
    wave_number:        int
    packages_removed:   list
    packages_breached:  list   # hardened nodes that were breached (new)
    packages_blocked:   list   # hardened nodes that held
    lcc_before:         int
    lcc_after:          int
    newly_isolated:     int
    cumulative_removed: int


@dataclass
class SimulationResult:
    label:               str
    color:               str
    attack_method:       str
    lcc_over_time:       list
    isolation_over_time: list
    wave_events:         list
    total_removed:       int
    total_blocked:       int
    total_breached:      int   # new: hardened nodes that were overcome
    final_lcc:           int
    baseline_lcc:        int

    def health_pct(self) -> float:
        return self.final_lcc / self.baseline_lcc * 100

    def resilience_score(self) -> float:
        auc = sum(self.lcc_over_time) / len(self.lcc_over_time)
        return auc / self.baseline_lcc * 100


# ── COMPLIANCE SIMULATOR ─────────────────────────────────────────────────────

def _compliance_multiplier(node: str, hardened: set) -> float:
    """
    Returns a multiplier on the base breach probability based on how compliant
    the node is with its security requirements.

    Fully compliant node  -> multiplier 0.5  (harder to breach)
    Partially compliant   -> multiplier 1.0  (base probability)
    Non-compliant node    -> multiplier 1.5  (easier to breach)

    Uses the same deterministic pseudo-random compliance model as hardening.py.
    """
    if node not in hardened:
        return 1.0  # standard nodes: no compliance requirements

    # Deterministic compliance simulation (mirrors hardening.py logic)
    seed = int(hashlib.md5(node.encode()).hexdigest(), 16) % (2 ** 31)
    rng  = random.Random(seed)

    # Simulate 4 key requirements; each has ~50% base compliance
    requirements = ["2FA", "AUDIT", "LOCKED_VER", "DEP_SCAN"]
    compliant    = sum(1 for _ in requirements if rng.random() < 0.50)
    fraction     = compliant / len(requirements)

    if fraction >= 0.75:
        return 0.5    # well hardened
    elif fraction >= 0.50:
        return 1.0    # average compliance
    else:
        return 1.5    # poor compliance — easier target


# ── GRAPH UTILITIES ──────────────────────────────────────────────────────────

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
    print(f"  Graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    return G


def build_hub_set(G: nx.DiGraph) -> tuple:
    in_deg = dict(G.in_degree())
    vals   = sorted(in_deg.values(), reverse=True)
    n      = len(vals)
    k      = max(1, int(n * (1 - HUB_PERCENTILE / 100)))
    thresh = vals[k - 1]
    hubs   = {node for node, d in in_deg.items() if d >= thresh}
    return hubs, thresh


def prune_edges(G: nx.DiGraph, hub_set: set) -> nx.DiGraph:
    out_deg  = dict(G.out_degree())
    prunable = [(u, v) for u, v in G.edges()
                if v in hub_set and out_deg.get(u, 0) <= LOW_OUT_DEG]
    G2 = G.copy()
    G2.remove_edges_from(prunable)
    print(f"  [Proposal B] Pruned {len(prunable):,} low-value edges.")
    return G2


def build_attack_sequence(G: nx.DiGraph, scenario: str,
                           n_waves: int, wave_size: int) -> list:
    """
    Returns a list of waves.
    Scenarios:
      targeted -- attack the current highest in-degree nodes
      random   -- random packages each wave
      mixed    -- odd waves targeted (hubs), even waves random
    Same attack list is used for all conditions for fair comparison.
    """
    in_deg     = dict(G.in_degree())
    sorted_nodes = [n for n, _ in sorted(in_deg.items(),
                                          key=lambda x: x[1], reverse=True)]
    all_nodes  = list(G.nodes())
    pool = all_nodes.copy()
    random.shuffle(pool)

    waves = []
    next_t = 0; next_r = 0
    for w in range(n_waves):
        if scenario == "targeted":
            waves.append(sorted_nodes[next_t: next_t + wave_size])
            next_t += wave_size
        elif scenario == "random":
            waves.append(pool[next_r: next_r + wave_size])
            next_r += wave_size
        elif scenario == "mixed":
            if w % 2 == 0:
                waves.append(sorted_nodes[next_t: next_t + wave_size])
                next_t += wave_size
            else:
                waves.append(pool[next_r: next_r + wave_size])
                next_r += wave_size
    return waves


# ── CORE SIMULATION ──────────────────────────────────────────────────────────

def run_simulation(
    G:            nx.DiGraph,
    waves:        list,
    hardened:     Optional[set],
    label:        str,
    color:        str,
    baseline_lcc: int,
    attack_method: str = "credential_stuffing",
) -> SimulationResult:
    """
    Run the multi-wave disturbance simulation.

    For hardened nodes, breach probability =
        base_p(attack_method) * compliance_multiplier(node)
    capped at [0, 1].
    """
    if hardened is None:
        hardened = set()

    method_cfg = ATTACK_METHODS[attack_method]
    base_p     = method_cfg["p_breach"]

    sim             = G.copy()
    lcc_track       = [lcc_size(sim)]
    isolation_track = [0]
    wave_events     = []
    cumulative      = 0

    print(f"\n  [{label}] Method: {method_cfg['name']} "
          f"(base p_breach={base_p:.2f})")

    for w_idx, wave in enumerate(waves):
        lcc_before        = lcc_size(sim)
        actually_removed  = []
        breached          = []   # hardened nodes that were overcome
        blocked           = []   # hardened nodes that held

        for node in wave:
            if node in hardened:
                # Effective breach probability depends on compliance
                mult       = _compliance_multiplier(node, hardened)
                p_effective = min(1.0, base_p * mult)
                if random.random() < p_effective:
                    # Breach succeeded despite hardening
                    if sim.has_node(node):
                        sim.remove_node(node)
                        actually_removed.append(node)
                        breached.append(node)
                        cumulative += 1
                else:
                    blocked.append(node)
            else:
                # Unprotected node: removed automatically
                if sim.has_node(node):
                    sim.remove_node(node)
                    actually_removed.append(node)
                    cumulative += 1

        lcc_after      = lcc_size(sim)
        newly_isolated = max(0, lcc_before - lcc_after)

        lcc_track.append(lcc_after)
        isolation_track.append(newly_isolated)
        wave_events.append(WaveEvent(
            wave_number        = w_idx + 1,
            packages_removed   = actually_removed,
            packages_breached  = breached,
            packages_blocked   = blocked,
            lcc_before         = lcc_before,
            lcc_after          = lcc_after,
            newly_isolated     = newly_isolated,
            cumulative_removed = cumulative,
        ))

        print(f"    Wave {w_idx+1:2d}: removed={len(actually_removed):3d} "
              f"(breached={len(breached)}, blocked={len(blocked)}), "
              f"LCC {lcc_before:,} -> {lcc_after:,}")

    stable_lcc = lcc_size(sim)
    for _ in range(RECOVERY_STEPS):
        lcc_track.append(stable_lcc)
        isolation_track.append(0)

    result = SimulationResult(
        label               = label,
        color               = color,
        attack_method       = attack_method,
        lcc_over_time       = lcc_track,
        isolation_over_time = isolation_track,
        wave_events         = wave_events,
        total_removed       = cumulative,
        total_blocked       = sum(len(e.packages_blocked) for e in wave_events),
        total_breached      = sum(len(e.packages_breached) for e in wave_events),
        final_lcc           = stable_lcc,
        baseline_lcc        = baseline_lcc,
    )
    print(f"  [{label}] Final LCC={stable_lcc:,} ({result.health_pct():.1f}%), "
          f"Breached={result.total_breached}, Blocked={result.total_blocked}")
    return result


# ── REPORTS ──────────────────────────────────────────────────────────────────

def print_report(results: list, scenario: str, n_waves: int, wave_size: int):
    print("\n" + "=" * 72)
    print("  DISTURBANCE RESPONSE — MULTI-METHOD COMPARISON")
    print("=" * 72)
    print(f"  Scenario : {scenario.upper()} | "
          f"{n_waves} waves x {wave_size} packages\n")
    print(f"  {'Strategy / Method':<40} {'Health':>7} {'Resilience':>11} "
          f"{'Blocked':>8} {'Breached':>9}")
    print("  " + "-" * 78)
    for r in results:
        method_name = ATTACK_METHODS.get(r.attack_method, {}).get("name", r.attack_method)
        print(f"  {r.label} [{method_name}]"[:40].ljust(40)
              + f" {r.health_pct():>6.1f}%"
              + f" {r.resilience_score():>10.1f}%"
              + f" {r.total_blocked:>8}"
              + f" {r.total_breached:>9}")
    print("=" * 72)


# ── PLOTS ─────────────────────────────────────────────────────────────────────

def plot_single(results: list, n_waves: int, scenario: str, attack_method: str):
    """Standard 3-panel plot for a single attack method."""
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#333333", "axes.labelcolor": "black",
        "xtick.color": "#333333",    "ytick.color": "#333333",
        "text.color": "black",       "grid.color": "#dddddd",
        "grid.linewidth": 0.5,       "legend.facecolor": "white",
        "legend.edgecolor": "#cccccc", "legend.framealpha": 0.9,
        "font.family": "DejaVu Sans",
    })

    method_name = ATTACK_METHODS[attack_method]["name"]
    fig = plt.figure(figsize=(16, 12), facecolor="white")
    fig.suptitle(
        f"Disturbance Response — Scenario: {scenario.upper()}\n"
        f"Attack Method: {method_name}  "
        f"(p_breach={ATTACK_METHODS[attack_method]['p_breach']:.2f} base)",
        fontsize=13, fontweight="bold", color="#333333", y=0.98,
    )
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.28,
                           left=0.08, right=0.96, top=0.92, bottom=0.06)

    steps = range(len(results[0].lcc_over_time))

    ax1 = fig.add_subplot(gs[0, :])
    for r in results:
        ax1.plot(steps, r.lcc_over_time,
                 color=r.color, lw=2.5, marker="o", ms=4, label=r.label)
    ax1.axvspan(0, n_waves, alpha=0.07, color="#ff4444", label="Attack Phase")
    ax1.axvspan(n_waves, max(steps), alpha=0.05, color="#7fba00", label="Stable")
    for w in range(1, n_waves + 1):
        ax1.axvline(w, color="#444", ls=":", lw=0.7)
    ax1.axhline(results[0].baseline_lcc, color="#555", ls="--", lw=1,
                label=f"Baseline ({results[0].baseline_lcc:,})")
    ax1.set_title("Network Health (LCC) Over Time", fontsize=12, color="#333333", pad=8)
    ax1.set_xlabel("Time Step", fontsize=10)
    ax1.set_ylabel("Largest Connected Component Size", fontsize=10)
    ax1.legend(fontsize=8.5, loc="lower left", ncol=2)
    ax1.grid(True, ls=":")

    ax2 = fig.add_subplot(gs[1, 0])
    wave_steps = list(range(1, n_waves + 1))
    width      = 0.18
    offsets    = np.linspace(-(len(results) - 1) * width / 2,
                              (len(results) - 1) * width / 2, len(results))
    for i, r in enumerate(results):
        iso = r.isolation_over_time[1: n_waves + 1]
        ax2.bar([x + offsets[i] for x in wave_steps], iso,
                width=width, color=r.color, alpha=0.8, label=r.label)
    ax2.set_title("Packages Isolated Per Wave\n(Lower = More Resilient)",
                  fontsize=11, color="#333333", pad=8)
    ax2.set_xlabel("Attack Wave"); ax2.set_ylabel("Newly Isolated")
    ax2.legend(fontsize=7.5); ax2.grid(True, ls=":", axis="y")
    ax2.set_xticks(wave_steps)

    ax3 = fig.add_subplot(gs[1, 1])
    x = np.arange(len(results)); w = 0.35
    h_vals = [r.health_pct() for r in results]
    r_vals = [r.resilience_score() for r in results]
    cols   = [r.color for r in results]
    b1 = ax3.bar(x - w/2, h_vals, w, color=cols, alpha=0.8,
                 label="Final Health %", edgecolor="#cccccc")
    b2 = ax3.bar(x + w/2, r_vals, w, color=cols, alpha=0.45,
                 label="Resilience %", edgecolor="#cccccc", hatch="//")
    for bar, val in list(zip(b1, h_vals)) + list(zip(b2, r_vals)):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{val:.1f}%", ha="center", va="bottom",
                 fontsize=8, color="#333333")
    ax3.axhline(100, color="#444", ls=":", lw=1)
    ax3.set_ylim(0, 115)
    ax3.set_xticks(x)
    ax3.set_xticklabels([r.label.replace(" ", "\n") for r in results], fontsize=8)
    ax3.set_title("Final Health vs Resilience Score", fontsize=11, color="#333333", pad=8)
    ax3.set_ylabel("Score (%)"); ax3.legend(fontsize=8.5); ax3.grid(True, ls=":", axis="y")

    fname = f"disturbance_{scenario}_{attack_method}.png"
    plt.savefig(fname, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  Saved: {fname}")
    plt.close()


def plot_method_comparison(method_results: dict, scenario: str,
                            baseline_lcc: int):
    """
    Single figure comparing final health of Proposal A across all 5 attack methods.
    Shows how the same hardening performs against escalating attacker sophistication.
    """
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#333333", "axes.labelcolor": "black",
        "xtick.color": "#333333",    "ytick.color": "#333333",
        "text.color": "black",       "grid.color": "#dddddd",
        "legend.facecolor": "white", "legend.edgecolor": "#cccccc",
        "legend.framealpha": 0.9,
        "font.family": "DejaVu Sans",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), facecolor="white")
    fig.suptitle(
        f"Attack Method Comparison — Scenario: {scenario.upper()}\n"
        "Effect of attacker sophistication on Proposal A (Node Hardening) performance",
        fontsize=13, fontweight="bold", color="#333333", y=1.01,
    )

    methods      = list(method_results.keys())
    p_breaches   = [ATTACK_METHODS[m]["p_breach"] for m in methods]
    colors_m     = [ATTACK_METHODS[m]["color"] for m in methods]
    names        = [ATTACK_METHODS[m]["name"] for m in methods]

    # Left: Final health of Proposal A per method
    a_healths  = [method_results[m]["A"].health_pct()  for m in methods]
    no_healths = [method_results[m]["no"].health_pct() for m in methods]

    x = np.arange(len(methods)); w = 0.35
    ax1.bar(x - w/2, no_healths, w, color="#ff4444", alpha=0.75,
            label="No Protection", edgecolor="#cccccc")
    ax1.bar(x + w/2, a_healths,  w, color=colors_m,  alpha=0.85,
            label="Proposal A (per method)", edgecolor="#cccccc")
    for i, (nh, ah) in enumerate(zip(no_healths, a_healths)):
        ax1.text(x[i] - w/2, nh + 0.5, f"{nh:.0f}%", ha="center",
                 fontsize=7.5, color="#ff4444")
        ax1.text(x[i] + w/2, ah + 0.5, f"{ah:.0f}%", ha="center",
                 fontsize=7.5, color=colors_m[i])
    ax1.set_xticks(x)
    ax1.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8)
    ax1.axhline(100, color="#555", ls=":", lw=1)
    ax1.set_ylim(0, 115)
    ax1.set_title("Final Network Health by Attack Method",
                  fontsize=11, color="#333333", pad=8)
    ax1.set_ylabel("Health Retained (%)", fontsize=10)
    handles = [
        plt.Rectangle((0, 0), 1, 1, fc="#ff4444", alpha=0.75),
        plt.Rectangle((0, 0), 1, 1, fc="#aaaaaa", alpha=0.85),
    ]
    ax1.legend(handles, ["No Protection", "Proposal A"],
               fontsize=9, loc="lower left")
    ax1.grid(True, ls=":", axis="y")

    # Right: Health vs p_breach scatter
    ax2.scatter(p_breaches, a_healths, c=colors_m, s=180, zorder=5,
                edgecolors="white", linewidths=0.8)
    ax2.plot(p_breaches, a_healths, color="#888", lw=1.2, ls="--",
             alpha=0.5, zorder=4)
    for i, (p, h, name) in enumerate(zip(p_breaches, a_healths, names)):
        ax2.annotate(name, (p, h), textcoords="offset points",
                     xytext=(8, 3), fontsize=7.5, color=colors_m[i])
    ax2.axhline(no_healths[0], color="#ff4444", ls=":", lw=1.5,
                label=f"No Protection baseline ({no_healths[0]:.0f}%)")
    ax2.set_xlabel("Attacker Breach Probability (p_breach)", fontsize=10)
    ax2.set_ylabel("Proposal A Final Health (%)", fontsize=10)
    ax2.set_title("Hardening Effectiveness vs Attacker Sophistication",
                  fontsize=11, color="#333333", pad=8)
    ax2.legend(fontsize=9)
    ax2.grid(True, ls=":")
    ax2.set_xlim(-0.02, 0.50)
    ax2.set_ylim(60, 105)

    plt.tight_layout()
    fname = f"disturbance_method_comparison_{scenario}.png"
    plt.savefig(fname, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  Saved: {fname}")
    plt.close()


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Disturbance Response with Typed Attack Methods"
    )
    parser.add_argument("--data",           default=DATA_FILE)
    parser.add_argument("--waves",          type=int, default=DEFAULT_WAVES)
    parser.add_argument("--wave-size",      type=int, default=DEFAULT_WAVE_SIZE)
    parser.add_argument("--scenario",       default="targeted",
                        choices=["targeted", "random", "mixed"])
    parser.add_argument("--attack-method",  default="credential_stuffing",
                        choices=list(ATTACK_METHODS.keys()))
    parser.add_argument("--compare-methods", action="store_true",
                        help="Run all 5 attack methods and produce comparison plot")
    args = parser.parse_args()

    print("\n" + "=" * 72)
    print("  DISTURBANCE RESPONSE — TYPED ATTACK METHODS")
    print("=" * 72 + "\n")

    G_base          = load_graph(args.data)
    hub_set, thresh = build_hub_set(G_base)
    G_pruned        = prune_edges(G_base, hub_set)
    blc_base        = lcc_size(G_base)
    blc_pruned      = lcc_size(G_pruned)

    print(f"\n  Baseline LCC (base)  : {blc_base:,}")
    print(f"  Baseline LCC (pruned): {blc_pruned:,}")
    print(f"  Hub threshold: in-degree >= {thresh} ({len(hub_set):,} hubs)\n")

    waves = build_attack_sequence(G_base, args.scenario,
                                  args.waves, args.wave_size)

    COLORS = {
        "no":  "#ff4444",
        "A":   "#ffa500",
        "B":   "#7fba00",
        "AB":  "#bf5af2",
    }

    if args.compare_methods:
        # ── Run all 5 methods for No Protection + Proposal A ─────────────────
        method_results = {}
        all_results    = []

        for method_key in ATTACK_METHODS:
            r_no = run_simulation(G_base, waves, hardened=None,
                                   label="No Protection",
                                   color=COLORS["no"],
                                   baseline_lcc=blc_base,
                                   attack_method=method_key)
            r_A  = run_simulation(G_base, waves, hardened=hub_set,
                                   label="Proposal A",
                                   color=ATTACK_METHODS[method_key]["color"],
                                   baseline_lcc=blc_base,
                                   attack_method=method_key)
            method_results[method_key] = {"no": r_no, "A": r_A}
            all_results.extend([r_no, r_A])

        plot_method_comparison(method_results, args.scenario, blc_base)

        print("\n  Method Comparison Summary:")
        print(f"  {'Method':<30} {'p_breach':>9} {'No Prot%':>9} {'Prop A%':>8} {'Gap':>7}")
        print("  " + "-" * 66)
        for m, res in method_results.items():
            gap = res["A"].health_pct() - res["no"].health_pct()
            print(f"  {ATTACK_METHODS[m]['name']:<30} "
                  f"{ATTACK_METHODS[m]['p_breach']:>9.2f} "
                  f"{res['no'].health_pct():>8.1f}% "
                  f"{res['A'].health_pct():>7.1f}% "
                  f"{gap:>+6.1f}%")

    else:
        # ── Single method, four strategies ───────────────────────────────────
        method_key = args.attack_method
        print(f"  Attack method : {ATTACK_METHODS[method_key]['name']}")
        print(f"  Description   : {ATTACK_METHODS[method_key]['description']}\n")

        results = [
            run_simulation(G_base,   waves, hardened=None,    label="No Protection",
                           color=COLORS["no"],  baseline_lcc=blc_base,
                           attack_method=method_key),
            run_simulation(G_base,   waves, hardened=hub_set, label="Proposal A",
                           color=COLORS["A"],   baseline_lcc=blc_base,
                           attack_method=method_key),
            run_simulation(G_pruned, waves, hardened=None,    label="Proposal B",
                           color=COLORS["B"],   baseline_lcc=blc_pruned,
                           attack_method=method_key),
            run_simulation(G_pruned, waves, hardened=hub_set, label="Combined A+B",
                           color=COLORS["AB"],  baseline_lcc=blc_pruned,
                           attack_method=method_key),
        ]

        print_report(results, args.scenario, args.waves, args.wave_size)
        plot_single(results, args.waves, args.scenario, method_key)


if __name__ == "__main__":
    main()