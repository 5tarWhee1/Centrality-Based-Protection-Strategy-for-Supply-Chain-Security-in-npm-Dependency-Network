"""
proposal_b_dww.py
==================
Proposal B: Dependency Weight Warning (DWW) System

Implements the npm CLI intercept described in:
"Securing the Software Supply Chain: A Centrality-Based Protection
Strategy for the npm Dependency Network"

What this does:
  1. Loads the npm dependency graph
  2. Identifies "low-value, high-risk" edges -- edges where:
       - the TARGET package is a hub (top-1% in-degree)
       - the SOURCE has very few other dependencies (out-degree <= threshold)
         implication: source barely uses anything else; the dependency is likely trivial
  3. Exposes a DependencyWeightAnalyser that answers:
       - Is this (source -> target) edge a flagged edge?
       - What is its risk score?
       - What alternatives / actions are suggested?
  4. Simulates the `npm install <package>` intercept for any package

Usage:
    python proposal_b_dww.py
    python proposal_b_dww.py --install axios
    python proposal_b_dww.py --install lodash --from my-tiny-util
    python proposal_b_dww.py --report
    python proposal_b_dww.py --export flagged_edges.csv
"""

from __future__ import annotations

import argparse
import csv
import sys

# -- Encoding note: PYTHONIOENCODING=utf-8 should be set externally. --

from dataclasses import dataclass
from typing import Optional

import networkx as nx
import pandas as pd


# ── CONSTANTS ─────────────────────────────────────────────────────────────────

DATA_FILE = "npm_data.csv"

# A package is a "hub" if it is in the top X% by in-degree
HUB_PERCENTILE = 99          # top 1%

# A source is "low-dependency" if its out-degree is at or below this value
LOW_OUT_DEGREE_THRESHOLD = 1

# Risk score bands
RISK_CRITICAL = 80
RISK_HIGH     = 55
RISK_MEDIUM   = 30


# ── DATA STRUCTURES ──────────────────────────────────────────────────────────

@dataclass
class EdgeRiskProfile:
    source: str
    target: str
    target_in_degree: int
    target_percentile: float
    source_out_degree: int
    risk_score: float
    is_flagged: bool
    warning_level: str    # "CRITICAL" / "HIGH" / "MEDIUM" / "OK"
    reason: str
    suggestion: str


@dataclass
class PackageInstallReport:
    package: str
    requesting_package: Optional[str]
    target_in_degree: int
    target_percentile: float
    is_hub: bool
    edge_risk: Optional[EdgeRiskProfile]
    message: str
    blocked: bool = False   # DWW warns but never hard-blocks


# ── CORE ANALYSER ─────────────────────────────────────────────────────────────

class DependencyWeightAnalyser:
    """
    Analyses every edge in the dependency graph and flags edges that
    represent unnecessary supply-chain risk.

    Risk score formula:
        risk = 0.50 * (target_percentile / 100 * 100)       <- how central the hub is
              + 0.35 * (1 - source_out_norm) * 100           <- how few deps the source has
              + 0.15 * singleton_bonus                        <- bonus if out_degree == 1
    """

    def __init__(self, graph: nx.DiGraph):
        self.G = graph
        self._in_deg:       dict[str, int]   = {}
        self._out_deg:      dict[str, int]   = {}
        self._percentile:   dict[str, float] = {}   # precomputed per node
        self._hub_set:      set[str]         = set()
        self._hub_threshold: float           = 0.0
        self._flagged:      dict[tuple, EdgeRiskProfile] = {}
        self._built = False

    def build(self) -> "DependencyWeightAnalyser":
        print("  [DWW] Computing degree metrics...")
        self._in_deg  = dict(self.G.in_degree())
        self._out_deg = dict(self.G.out_degree())

        # Precompute in-degree percentile for every node (fast, one-pass)
        nodes_by_indeg = sorted(self._in_deg.items(), key=lambda x: x[1])
        n = len(nodes_by_indeg)
        for rank, (node, _) in enumerate(nodes_by_indeg):
            self._percentile[node] = (rank / n) * 100

        # Hub threshold
        sorted_vals = [d for _, d in nodes_by_indeg]
        hub_count = max(1, int(n * (1 - HUB_PERCENTILE / 100)))
        self._hub_threshold = sorted_vals[n - hub_count]
        self._hub_set = {
            node for node, d in self._in_deg.items()
            if d >= self._hub_threshold
        }
        print(f"  [DWW] Hub threshold : in-degree >= {self._hub_threshold:.0f} "
              f"({len(self._hub_set):,} hubs = top {100 - HUB_PERCENTILE}%)")

        print("  [DWW] Scanning edges...")
        flagged_count = 0
        for (source, target) in self.G.edges():
            profile = self._score_edge(source, target)
            if profile.is_flagged:
                self._flagged[(source, target)] = profile
                flagged_count += 1

        pct = flagged_count / self.G.number_of_edges() * 100
        print(f"  [DWW] Flagged {flagged_count:,} edges ({pct:.1f}% of all edges)")
        self._built = True
        return self

    def _score_edge(self, source: str, target: str) -> EdgeRiskProfile:
        target_in  = self._in_deg.get(target, 0)
        source_out = self._out_deg.get(source, 0)
        target_pct = self._percentile.get(target, 0.0)

        target_is_hub = target in self._hub_set

        # Risk components (all 0-100 range before weighting)
        hub_component   = target_pct * 0.50
        trivial_bonus   = max(0.0,
            (LOW_OUT_DEGREE_THRESHOLD - source_out + 1)
            / LOW_OUT_DEGREE_THRESHOLD
        ) * 100 * 0.35
        singleton_bonus = 15.0 if source_out == 1 else 0.0
        risk_score = min(100.0, hub_component + trivial_bonus + singleton_bonus)

        is_flagged = target_is_hub and source_out <= LOW_OUT_DEGREE_THRESHOLD

        if   risk_score >= RISK_CRITICAL and is_flagged: level = "CRITICAL"
        elif risk_score >= RISK_HIGH     and is_flagged: level = "HIGH"
        elif risk_score >= RISK_MEDIUM   and is_flagged: level = "MEDIUM"
        else:                                             level = "OK"

        reason, suggestion = _build_reason_and_suggestion(
            source, target, target_in, source_out, target_pct, level, is_flagged
        )
        return EdgeRiskProfile(
            source=source,
            target=target,
            target_in_degree=target_in,
            target_percentile=round(target_pct, 1),
            source_out_degree=source_out,
            risk_score=round(risk_score, 2),
            is_flagged=is_flagged,
            warning_level=level,
            reason=reason,
            suggestion=suggestion,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def analyse_install(self, package: str,
                         requesting_package: Optional[str] = None
                         ) -> PackageInstallReport:
        """Simulate `npm install <package>` from `requesting_package`."""
        target_in  = self._in_deg.get(package, 0)
        target_pct = self._percentile.get(package, 0.0)
        is_hub     = package in self._hub_set

        edge_risk: Optional[EdgeRiskProfile] = None
        message = ""

        if requesting_package:
            edge_risk = self._score_edge(requesting_package, package)
            if edge_risk.is_flagged:
                message = _format_warning(package, requesting_package, edge_risk)
            else:
                message = (
                    f"  [OK]  No supply-chain warning for "
                    f"'{requesting_package}' -> '{package}'."
                )
        else:
            if is_hub:
                message = (
                    f"\n  [WARNING]  '{package}' is a critical hub "
                    f"(used by {target_in:,} packages, p{target_pct:.0f}).\n"
                    f"  Adding it creates a direct dependency on a high-risk "
                    f"supply-chain node.\n"
                    f"  Consider whether this functionality can be implemented natively."
                )
            else:
                message = f"  [OK]  '{package}' is not a critical hub. No warning."

        return PackageInstallReport(
            package=package,
            requesting_package=requesting_package,
            target_in_degree=target_in,
            target_percentile=round(target_pct, 1),
            is_hub=is_hub,
            edge_risk=edge_risk,
            message=message,
        )

    def flagged_edges(self, level: Optional[str] = None) -> list[EdgeRiskProfile]:
        edges = list(self._flagged.values())
        if level:
            edges = [e for e in edges if e.warning_level == level]
        return sorted(edges, key=lambda e: e.risk_score, reverse=True)

    def export_csv(self, path: str):
        edges = self.flagged_edges()
        if not edges:
            print("  No flagged edges to export.")
            return
        with open(path, "w", newline="") as f:
            fields = [
                "source", "target", "risk_score", "warning_level",
                "target_in_degree", "target_percentile",
                "source_out_degree", "reason", "suggestion",
            ]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for e in edges:
                writer.writerow({
                    "source":            e.source,
                    "target":            e.target,
                    "risk_score":        e.risk_score,
                    "warning_level":     e.warning_level,
                    "target_in_degree":  e.target_in_degree,
                    "target_percentile": e.target_percentile,
                    "source_out_degree": e.source_out_degree,
                    "reason":            e.reason,
                    "suggestion":        e.suggestion,
                })
        print(f"  Exported {len(edges):,} flagged edges -> {path}")

    def summary_report(self) -> str:
        all_f  = self.flagged_edges()
        crit_f = self.flagged_edges("CRITICAL")
        high_f = self.flagged_edges("HIGH")
        med_f  = self.flagged_edges("MEDIUM")

        hub_avg = (sum(self._in_deg[n] for n in self._hub_set)
                   / len(self._hub_set)) if self._hub_set else 0

        # Flagged incoming count per hub
        incoming: dict[str, int] = {}
        for e in all_f:
            incoming[e.target] = incoming.get(e.target, 0) + 1

        lines = [
            "=" * 64,
            "  DEPENDENCY WEIGHT WARNING SYSTEM -- ECOSYSTEM REPORT",
            "=" * 64,
            f"\n  Total edges scanned       : {self.G.number_of_edges():,}",
            f"  Flagged (low-value/hi-risk): {len(all_f):,} "
            f"({len(all_f)/self.G.number_of_edges()*100:.1f}%)",
            f"    CRITICAL                 : {len(crit_f):,}",
            f"    HIGH                     : {len(high_f):,}",
            f"    MEDIUM                   : {len(med_f):,}",
            f"\n  Hub packages (top 1%)     : {len(self._hub_set):,}",
            f"  Hub in-degree avg         : {hub_avg:.1f}",
            "",
            "  Top 15 Highest-Risk Edges:",
            f"  {'Source':<28} {'Target':<22} {'Risk':>6} {'Level':>9}",
            "  " + "-" * 68,
        ]
        for e in all_f[:15]:
            lines.append(
                f"  {e.source:<28} {e.target:<22} "
                f"{e.risk_score:>6.1f} {e.warning_level:>9}"
            )

        lines += [
            "",
            "  Most At-Risk Hubs (by number of flagged incoming edges):",
            f"  {'Package':<25} {'Flagged Incoming':>17} {'Total Incoming':>15}",
            "  " + "-" * 58,
        ]
        for pkg, cnt in sorted(incoming.items(), key=lambda x: x[1], reverse=True)[:10]:
            total = self._in_deg.get(pkg, 0)
            lines.append(f"  {pkg:<25} {cnt:>17,} {total:>15,}")

        lines.append("\n" + "=" * 64)
        return "\n".join(lines)


# ── HELPERS ──────────────────────────────────────────────────────────────────

def _build_reason_and_suggestion(
    source, target, target_in, source_out, target_pct, level, is_flagged
) -> tuple[str, str]:
    if not is_flagged:
        return "Within acceptable risk parameters.", "No action required."

    reason = (
        f"'{target}' is depended on by {target_in:,} packages "
        f"(p{target_pct:.0f} -- top {100-target_pct:.1f}% hub). "
        f"'{source}' only has {source_out} total "
        f"{'dependency' if source_out == 1 else 'dependencies'}, "
        f"suggesting this import may be trivially replaceable."
    )
    if level == "CRITICAL":
        suggestion = (
            f"STRONGLY RECOMMENDED: Audit whether all of '{target}' is actually used. "
            f"If only 1-2 functions are needed, implement them natively or use a "
            f"smaller, lower-centrality alternative."
        )
    elif level == "HIGH":
        suggestion = (
            f"Consider replacing '{target}' with a focused alternative or native code. "
            f"At minimum, pin to an exact version."
        )
    else:
        suggestion = (
            f"Pin '{target}' to an exact version at next dependency audit."
        )
    return reason, suggestion


def _format_warning(package: str, requester: str,
                     risk: EdgeRiskProfile) -> str:
    filled = int(risk.risk_score / 5)
    bar    = "#" * filled + "-" * (20 - filled)
    icon   = "[!!!]" if risk.warning_level == "CRITICAL" else "[!] "
    return (
        f"\n  {'='*60}\n"
        f"  {icon} DEPENDENCY WEIGHT WARNING  [{risk.warning_level}]\n"
        f"  {'='*60}\n"
        f"\n  $ npm install {package}  (called from: {requester})\n"
        f"\n  Risk Score  : {risk.risk_score:.1f}/100   [{bar}]\n"
        f"  Hub status  : '{package}' used by {risk.target_in_degree:,} packages "
        f"(p{risk.target_percentile:.0f})\n"
        f"  Source size : '{requester}' has {risk.source_out_degree} total "
        f"{'dependency' if risk.source_out_degree == 1 else 'dependencies'}\n"
        f"\n  Why flagged:\n    {risk.reason}\n"
        f"\n  Recommendation:\n    {risk.suggestion}\n"
        f"\n  Install will proceed. Run with --force-install to suppress this warning.\n"
        f"  {'='*60}\n"
    )


# ── GRAPH LOADER ─────────────────────────────────────────────────────────────

def load_graph(path: str) -> nx.DiGraph:
    print(f"  Loading data from '{path}'...")
    df = pd.read_csv(path).dropna()
    G  = nx.from_pandas_edgelist(
        df, source="source", target="target", create_using=nx.DiGraph()
    )
    print(f"  Graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    return G


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Proposal B: Dependency Weight Warning System"
    )
    parser.add_argument("--data",    default=DATA_FILE)
    parser.add_argument("--install", default=None,
                        help="Simulate `npm install <package>`")
    parser.add_argument("--from",    dest="from_pkg", default=None,
                        help="The package running the install")
    parser.add_argument("--report",  action="store_true",
                        help="Print full ecosystem risk report")
    parser.add_argument("--export",  default=None,
                        help="Export all flagged edges to CSV")
    args = parser.parse_args()

    print("\n" + "=" * 64)
    print("  PROPOSAL B -- DEPENDENCY WEIGHT WARNING SYSTEM")
    print("=" * 64 + "\n")

    G        = load_graph(args.data)
    analyser = DependencyWeightAnalyser(G).build()

    if not any([args.install, args.report, args.export]):
        args.report = True

    if args.report:
        print(analyser.summary_report())

    if args.install:
        report = analyser.analyse_install(args.install, args.from_pkg)
        print(f"\n  $ npm install {args.install}"
              + (f"  (from: {args.from_pkg})" if args.from_pkg else ""))
        print(report.message)
        sys.exit(1 if report.blocked else 0)

    if args.export:
        analyser.export_csv(args.export)


if __name__ == "__main__":
    main()