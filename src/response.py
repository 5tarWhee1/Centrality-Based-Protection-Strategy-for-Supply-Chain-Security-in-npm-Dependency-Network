"""
disturbance_response.py
========================
Simulates how the npm network responds to a live disturbance event
under three conditions:

  1. NO PROTECTION   -- baseline, nothing hardened or pruned
  2. PROPOSAL A ONLY -- critical nodes resist removal (hardening)
  3. PROPOSAL B ONLY -- low-value hub edges already pruned before attack
  4. COMBINED A + B  -- both proposals active

A "disturbance" is modelled as a multi-wave targeted attack that mirrors
real supply-chain incidents (e.g. a maintainer account compromise that
cascades to downstream packages).

The simulation tracks, at every step:
  - Network health  : size of Largest Weakly Connected Component (LCC)
  - Isolation rate  : packages newly cut off from the main component
  - Recovery        : after the attack stops, does the network stabilise?

Usage:
    python disturbance_response.py
    python disturbance_response.py --waves 3 --wave-size 30
    python disturbance_response.py --scenario random
    python disturbance_response.py --scenario targeted
    python disturbance_response.py --scenario mixed
"""

from __future__ import annotations

import argparse
import random
import sys

# -- Encoding note: PYTHONIOENCODING=utf-8 should be set externally. --

from dataclasses import dataclass, field
from typing import Optional

import networkx as nx
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# ── REPRODUCIBILITY ───────────────────────────────────────────────────────────
random.seed(42)
np.random.seed(42)

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATA_FILE            = "npm_data.csv"
HUB_PERCENTILE       = 99          # top 1% = critical nodes
LOW_OUT_DEG          = 1           # edge pruning threshold (Proposal B)
DEFAULT_WAVES        = 5           # number of attack waves
DEFAULT_WAVE_SIZE    = 20          # packages removed per wave
RECOVERY_STEPS       = 8          # observation steps after attack ends


# ── DATA STRUCTURES ──────────────────────────────────────────────────────────

@dataclass
class WaveEvent:
    wave_number: int
    packages_removed: list[str]
    packages_blocked: list[str]          # hardened nodes that resisted
    lcc_before: int
    lcc_after: int
    newly_isolated: int
    cumulative_removed: int


@dataclass
class SimulationResult:
    label: str
    color: str
    lcc_over_time: list[int]
    isolation_over_time: list[int]       # packages cut off at each step
    wave_events: list[WaveEvent]
    total_removed: int
    total_blocked: int
    final_lcc: int
    baseline_lcc: int

    def health_pct(self) -> float:
        return self.final_lcc / self.baseline_lcc * 100

    def resilience_score(self) -> float:
        """
        Area under the LCC curve, normalised.
        Higher = better -- the network stayed healthier throughout the disturbance.
        """
        auc = sum(self.lcc_over_time) / len(self.lcc_over_time)
        return auc / self.baseline_lcc * 100


# ── GRAPH UTILITIES ──────────────────────────────────────────────────────────

def lcc_size(g: nx.DiGraph) -> int:
    if g.number_of_nodes() == 0:
        return 0
    return len(max(nx.weakly_connected_components(g), key=len))


def load_and_prepare(path: str):
    print(f"  Loading '{path}'...")
    df = pd.read_csv(path).dropna()
    G  = nx.from_pandas_edgelist(
        df, source="source", target="target", create_using=nx.DiGraph()
    )
    print(f"  Graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    return G


def build_hub_set(G: nx.DiGraph) -> tuple[set, int]:
    """Return (hub_set, in_degree_threshold)."""
    in_deg  = dict(G.in_degree())
    vals    = sorted(in_deg.values(), reverse=True)
    n       = len(vals)
    k       = max(1, int(n * (1 - HUB_PERCENTILE / 100)))
    thresh  = vals[k - 1]
    hubs    = {node for node, d in in_deg.items() if d >= thresh}
    return hubs, thresh


def prune_edges(G: nx.DiGraph, hub_set: set) -> nx.DiGraph:
    """Remove low-value edges pointing into hubs (Proposal B)."""
    out_deg  = dict(G.out_degree())
    prunable = [
        (u, v) for u, v in G.edges()
        if v in hub_set and out_deg.get(u, 0) <= LOW_OUT_DEG
    ]
    G2 = G.copy()
    G2.remove_edges_from(prunable)
    print(f"  [Proposal B] Pruned {len(prunable):,} low-value edges.")
    return G2


# ── ATTACK WAVE GENERATOR ─────────────────────────────────────────────────────

def build_attack_sequence(G: nx.DiGraph, scenario: str,
                           n_waves: int, wave_size: int) -> list[list[str]]:
    """
    Returns a list of waves.  Each wave is a list of node names to target.

    Scenarios:
      targeted -- attack the current highest in-degree nodes
      random   -- random packages each wave
      mixed    -- odd waves targeted, even waves random

    CRITICAL: The list is adaptive — the attacker re-evaluates which
    nodes are the most valuable targets AT THE START of the simulation,
    NOT after each step. This means the same attack list is used for
    all four conditions, which is correct for fair comparison.

    Proposal A hardens the top hubs, so those targets are blocked.
    In targeted/mixed scenarios the attacker was unlucky — the hubs
    they wanted to hit were protected. This IS the intended outcome
    of hardening.
    """
    in_deg = dict(G.in_degree())
    sorted_nodes = [n for n, _ in sorted(in_deg.items(),
                                          key=lambda x: x[1], reverse=True)]
    all_nodes = list(G.nodes())
    pool = all_nodes.copy()
    random.shuffle(pool)

    waves = []
    next_targeted = 0  # pointer into sorted_nodes
    next_random   = 0  # pointer into pool

    if scenario == "targeted":
        for w in range(n_waves):
            waves.append(sorted_nodes[next_targeted: next_targeted + wave_size])
            next_targeted += wave_size

    elif scenario == "random":
        for w in range(n_waves):
            waves.append(pool[next_random: next_random + wave_size])
            next_random += wave_size

    elif scenario == "mixed":
        # Even waves: targeted (hubs).  Odd waves: random.
        # A well-prepared attacker would try hubs first, then random nodes.
        for w in range(n_waves):
            if w % 2 == 0:
                waves.append(sorted_nodes[next_targeted: next_targeted + wave_size])
                next_targeted += wave_size
            else:
                waves.append(pool[next_random: next_random + wave_size])
                next_random += wave_size

    return waves


# ── CORE SIMULATION ──────────────────────────────────────────────────────────

def run_simulation(
    G: nx.DiGraph,
    waves: list[list[str]],
    hardened: Optional[set],
    label: str,
    color: str,
    baseline_lcc: int,
) -> SimulationResult:
    
    if hardened is None:
        hardened = set()

    sim = G.copy()
    lcc_track = [lcc_size(sim)]
    isolation_track = [0]
    wave_events = []
    cumulative = 0
    
    # 15% chance a hardened node is breached anyway
    BASE_BREACH_PROB = 0.15 

    print(f"\n  [{label}] Starting simulation...")

    for w_idx, wave in enumerate(waves):
        lcc_before = lcc_size(sim)
        actually_removed = []
        blocked = []

        for node in wave:
            if node in hardened:
                if random.random() < BASE_BREACH_PROB:
                    # Node breached despite hardening
                    if sim.has_node(node):
                        sim.remove_node(node)
                        actually_removed.append(node)
                        cumulative += 1
                else:
                    blocked.append(node)
                continue
            
            if sim.has_node(node):
                sim.remove_node(node)
                actually_removed.append(node)
                cumulative += 1
                
        lcc_after     = lcc_size(sim)
        newly_isolated = max(0, lcc_before - lcc_after)

        lcc_track.append(lcc_after)
        isolation_track.append(newly_isolated)

        event = WaveEvent(
            wave_number       = w_idx + 1,
            packages_removed  = actually_removed,
            packages_blocked  = blocked,
            lcc_before        = lcc_before,
            lcc_after         = lcc_after,
            newly_isolated    = newly_isolated,
            cumulative_removed= cumulative,
        )
        wave_events.append(event)

        print(
            f"    Wave {w_idx+1:2d}: removed={len(actually_removed):3d}, "
            f"blocked={len(blocked):3d}, "
            f"LCC {lcc_before:,} -> {lcc_after:,} "
            f"(-{newly_isolated:,})"
        )

    # ── OBSERVATION PHASE (after attack stops) ────────────────────────────────
    # The network does not actively recover on its own (packages don't reinstall).
    # We observe whether the remaining structure is stable.
    stable_lcc = lcc_size(sim)
    for _ in range(RECOVERY_STEPS):
        lcc_track.append(stable_lcc)
        isolation_track.append(0)

    result = SimulationResult(
        label           = label,
        color           = color,
        lcc_over_time   = lcc_track,
        isolation_over_time = isolation_track,
        wave_events     = wave_events,
        total_removed   = cumulative,
        total_blocked   = sum(len(e.packages_blocked) for e in wave_events),
        final_lcc       = stable_lcc,
        baseline_lcc    = baseline_lcc,
    )
    print(
        f"  [{label}] Done. "
        f"Final LCC={stable_lcc:,} ({result.health_pct():.1f}%), "
        f"Resilience={result.resilience_score():.1f}%, "
        f"Blocked={result.total_blocked}"
    )
    return result


# ── REPORT PRINTER ───────────────────────────────────────────────────────────

def print_comparison_report(results: list[SimulationResult],
                             scenario: str, n_waves: int, wave_size: int):
    baseline = results[0]

    print("\n" + "=" * 72)
    print("  DISTURBANCE RESPONSE COMPARISON REPORT")
    print("=" * 72)
    print(f"\n  Scenario   : {scenario.upper()}")
    print(f"  Attack     : {n_waves} waves x {wave_size} packages/wave "
          f"= {n_waves * wave_size} total attempts")
    print(f"  Baseline LCC (pre-attack): {baseline.baseline_lcc:,}\n")

    print(f"  {'Strategy':<30} {'Final LCC':>10} {'Health %':>9} "
          f"{'Resilience':>11} {'Blocked':>8}")
    print("  " + "-" * 72)
    for r in results:
        diff = r.final_lcc - baseline.final_lcc
        sign = "+" if diff >= 0 else ""
        print(
            f"  {r.label:<30} {r.final_lcc:>10,} "
            f"{r.health_pct():>8.1f}% "
            f"{r.resilience_score():>10.1f}% "
            f"{r.total_blocked:>8}"
        )

    print("\n  Wave-by-Wave Breakdown:")
    for r in results:
        print(f"\n  >> {r.label}")
        print(f"     {'Wave':>5} {'Removed':>8} {'Blocked':>8} "
              f"{'LCC After':>10} {'Isolated':>9}")
        print("     " + "-" * 46)
        for e in r.wave_events:
            print(
                f"     {e.wave_number:>5} {len(e.packages_removed):>8} "
                f"{len(e.packages_blocked):>8} "
                f"{e.lcc_after:>10,} {e.newly_isolated:>9,}"
            )

    # Improvement summary
    no_prot = results[0]
    print("\n  Improvement of Protected Strategies vs No Protection:")
    for r in results[1:]:
        lcc_gain  = r.final_lcc - no_prot.final_lcc
        res_gain  = r.resilience_score() - no_prot.resilience_score()
        print(f"    {r.label:<30}  "
              f"Final LCC  +{lcc_gain:,}  |  "
              f"Resilience +{res_gain:.1f}%")
    print("\n" + "=" * 72)


# ── PLOT ─────────────────────────────────────────────────────────────────────

def plot_results(results: list[SimulationResult],
                 n_waves: int, scenario: str):

    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#333333", "axes.labelcolor": "black",
        "xtick.color": "#333333",    "ytick.color": "#333333",
        "text.color": "black",       "grid.color": "#dddddd",
        "grid.linewidth": 0.5,       "legend.facecolor": "white",
        "legend.edgecolor": "#cccccc", "legend.framealpha": 0.9,
        "font.family": "DejaVu Sans",
    })

    fig = plt.figure(figsize=(16, 14), facecolor="white")
    fig.suptitle(
        f"Disturbance Response Simulation -- Scenario: {scenario.upper()}\n"
        f"{n_waves} Attack Waves × {DEFAULT_WAVE_SIZE} packages/wave",
        fontsize=14, fontweight="bold", color="#333333", y=0.98,
    )

    gs = gridspec.GridSpec(2, 2, figure=fig,
                           hspace=0.38, wspace=0.28,
                           left=0.08, right=0.96,
                           top=0.92, bottom=0.06)

    steps    = range(len(results[0].lcc_over_time))
    n_attack = n_waves   # number of attack steps before recovery phase

    # ── Panel 1: LCC over time ─────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    for r in results:
        ax1.plot(steps, r.lcc_over_time,
                 color=r.color, lw=2.5, marker="o", ms=4, label=r.label)

    # Shade attack vs observation zones
    ax1.axvspan(0, n_attack, alpha=0.07, color="#ff4444", label="Attack Phase")
    ax1.axvspan(n_attack, max(steps), alpha=0.05, color="#7fba00",
                label="Observation Phase")

    for w in range(1, n_attack + 1):
        ax1.axvline(w, color="#444", ls=":", lw=0.7, alpha=0.6)

    ax1.axhline(results[0].baseline_lcc, color="#555", ls="--", lw=1,
                label=f"Pre-attack baseline ({results[0].baseline_lcc:,})")

    ax1.set_title("Network Health (LCC) Over Time During Disturbance",
                  fontsize=12, color="#333333", pad=8)
    ax1.set_xlabel("Time Step  (each step = 1 attack wave)", fontsize=10)
    ax1.set_ylabel("Largest Connected Component Size", fontsize=10)
    ax1.legend(fontsize=8.5, loc="lower left", ncol=2)
    ax1.grid(True, ls=":")
    ax1.set_xlim(0, max(steps))

    ax1.annotate("← Attack waves", xy=(n_attack / 2, ax1.get_ylim()[0]),
                 xytext=(n_attack / 2, ax1.get_ylim()[0] + 200),
                 ha="center", fontsize=8, color="#ff4444")
    ax1.annotate("Stable ↓", xy=(n_attack + RECOVERY_STEPS / 2, ax1.get_ylim()[0]),
                 xytext=(n_attack + RECOVERY_STEPS / 2, ax1.get_ylim()[0] + 200),
                 ha="center", fontsize=8, color="#7fba00")

    # ── Panel 2: Isolation rate per wave ───────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    wave_steps = list(range(1, n_attack + 1))
    width      = 0.18
    offsets    = np.linspace(-(len(results) - 1) * width / 2,
                              (len(results) - 1) * width / 2, len(results))
    for i, r in enumerate(results):
        iso = r.isolation_over_time[1: n_attack + 1]
        ax2.bar([x + offsets[i] for x in wave_steps], iso,
                width=width, color=r.color, alpha=0.8,
                label=r.label)

    ax2.set_title("Packages Isolated Per Attack Wave\n(Lower = More Resilient)",
                  fontsize=11, color="#333333", pad=8)
    ax2.set_xlabel("Attack Wave", fontsize=10)
    ax2.set_ylabel("Packages Newly Isolated", fontsize=10)
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(True, ls=":", axis="y")
    ax2.set_xticks(wave_steps)

    # ── Panel 3: Final health comparison bar ───────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    labels  = [r.label.replace(" ", "\n") for r in results]
    healths = [r.health_pct() for r in results]
    resils  = [r.resilience_score() for r in results]
    colors  = [r.color for r in results]
    x       = np.arange(len(results))
    w       = 0.35

    b1 = ax3.bar(x - w / 2, healths, width=w, color=colors, alpha=0.75,
                 label="Final Health %", edgecolor="#cccccc")
    b2 = ax3.bar(x + w / 2, resils,  width=w, color=colors, alpha=0.45,
                 label="Resilience Score %", edgecolor="#cccccc", hatch="//")

    for bar, val in list(zip(b1, healths)) + list(zip(b2, resils)):
        ax3.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.5,
                 f"{val:.1f}%", ha="center", va="bottom",
                 fontsize=7.5, color="#333333")

    ax3.axhline(100, color="#444", ls=":", lw=1)
    ax3.set_ylim(0, 115)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8)
    ax3.set_title("Final Health vs Resilience Score\nAfter Full Disturbance",
                  fontsize=11, color="#333333", pad=8)
    ax3.set_ylabel("Score (%)", fontsize=10)
    ax3.legend(fontsize=8.5, loc="upper right")
    ax3.grid(True, ls=":", axis="y")

    out = f"disturbance_response_{scenario}.png"
    plt.savefig(out, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\n  Figure saved: {out}")


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Disturbance Response Simulation: Protected vs Unprotected"
    )
    parser.add_argument("--data",       default=DATA_FILE)
    parser.add_argument("--waves",      type=int, default=DEFAULT_WAVES,
                        help="Number of attack waves (default 5)")
    parser.add_argument("--wave-size",  type=int, default=DEFAULT_WAVE_SIZE,
                        help="Packages attacked per wave (default 20)")
    parser.add_argument("--scenario",   default="targeted",
                        choices=["targeted", "random", "mixed"],
                        help="Attack scenario (default: targeted)")
    args = parser.parse_args()

    print("\n" + "=" * 72)
    print("  DISTURBANCE RESPONSE SIMULATION")
    print(f"  Scenario: {args.scenario.upper()}  |  "
          f"Waves: {args.waves}  |  Wave size: {args.wave_size}")
    print("=" * 72 + "\n")

    # ── 1. Load data ──────────────────────────────────────────────────────────
    G_base    = load_and_prepare(args.data)
    hub_set, hub_thresh = build_hub_set(G_base)
    G_pruned  = prune_edges(G_base, hub_set)

    baseline_lcc = lcc_size(G_base)
    print(f"\n  Baseline LCC   : {baseline_lcc:,}")
    print(f"  Hub threshold  : in-degree >= {hub_thresh}  ({len(hub_set):,} hubs)")

    # ── 2. Build attack waves (same sequence for all simulations) ─────────────
    # Waves are built on the BASE graph so the attacker uses the same target list
    waves = build_attack_sequence(G_base, args.scenario,
                                  args.waves, args.wave_size)

    print(f"\n  Attack sequence: {args.waves} waves of {args.wave_size} packages each")

    # ── 3. Run all four simulations ───────────────────────────────────────────
    # IMPORTANT: each simulation uses its OWN graph's initial LCC as baseline.
    # Otherwise the pruned graph (Proposal B) looks worse because its LCC
    # is naturally smaller due to edge removal, not due to attacks.
    results = [
        run_simulation(
            G_base, waves,
            hardened  = None,
            label     = "No Protection",
            color     = "#ff4444",
            baseline_lcc = lcc_size(G_base),
        ),
        run_simulation(
            G_base, waves,
            hardened  = hub_set,
            label     = "Proposal A: Node Hardening",
            color     = "#ffa500",
            baseline_lcc = lcc_size(G_base),
        ),
        run_simulation(
            G_pruned, waves,
            hardened  = None,
            label     = "Proposal B: Edge Pruning",
            color     = "#7fba00",
            baseline_lcc = lcc_size(G_pruned),
        ),
        run_simulation(
            G_pruned, waves,
            hardened  = hub_set,
            label     = "Combined A + B",
            color     = "#bf5af2",
            baseline_lcc = lcc_size(G_pruned),
        ),
    ]

    # ── 4. Print report ───────────────────────────────────────────────────────
    print_comparison_report(results, args.scenario, args.waves, args.wave_size)

    # ── 5. Save plot ──────────────────────────────────────────────────────────
    plot_results(results, args.waves, args.scenario)


if __name__ == "__main__":
    main()