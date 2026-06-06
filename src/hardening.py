"""
proposal_a_hardening.py
========================
Proposal A: Centrality-Based Node Hardening Registry

Implements the Critical Node classification system described in:
"Securing the Software Supply Chain: A Centrality-Based Protection
Strategy for the npm Dependency Network"

What this does:
  1. Loads the npm dependency graph
  2. Computes in-degree centrality + PageRank for every package
  3. Produces a composite risk score
  4. Classifies every package into a protection tier (CRITICAL / HIGH / STANDARD)
  5. Exposes a HardeningRegistry that answers real queries:
       - Is a given package a Critical Node?
       - What security requirements apply to it?
       - Which requirements are currently failing?

Usage:
    python proposal_a_hardening.py
    python proposal_a_hardening.py --package lodash
    python proposal_a_hardening.py --export critical_nodes.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys

# -- Encoding note: PYTHONIOENCODING=utf-8 should be set externally  --
# -- (e.g. via run.py subprocess environment) for proper UTF-8 output. --

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import networkx as nx
import pandas as pd


# ── CONSTANTS ─────────────────────────────────────────────────────────────────

DATA_FILE = "npm_data.csv"

# Thresholds that define each protection tier (percentile of composite score)
CRITICAL_PERCENTILE = 99   # top 1%  -> CRITICAL
HIGH_PERCENTILE     = 95   # top 5%  -> HIGH
# everything else  -> STANDARD

# PageRank damping factor
PAGERANK_ALPHA = 0.85


# ── DATA STRUCTURES ──────────────────────────────────────────────────────────

class ProtectionTier(str, Enum):
    CRITICAL = "CRITICAL"   # mandatory hardening, audited, funded
    HIGH     = "HIGH"       # mandatory 2FA + locked versioning
    STANDARD = "STANDARD"   # no extra requirements


@dataclass
class SecurityRequirement:
    name: str
    description: str
    mandatory_for: list[ProtectionTier]


# The full list of security requirements that the TNHP mandates
REQUIREMENTS: list[SecurityRequirement] = [
    SecurityRequirement(
        name="2FA_ENFORCED",
        description="Two-Factor Authentication must be enabled for ALL maintainer accounts.",
        mandatory_for=[ProtectionTier.CRITICAL, ProtectionTier.HIGH],
    ),
    SecurityRequirement(
        name="MANUAL_AUDIT_ON_PUBLISH",
        description="Every new version must pass a manual security code review before publication.",
        mandatory_for=[ProtectionTier.CRITICAL],
    ),
    SecurityRequirement(
        name="LOCKED_VERSIONING",
        description="Semantic version ranges are locked; downstream packages pin exact versions.",
        mandatory_for=[ProtectionTier.CRITICAL, ProtectionTier.HIGH],
    ),
    SecurityRequirement(
        name="DEPENDENCY_SCAN",
        description="Automated vulnerability scan (e.g. npm audit / Snyk) must pass on every commit.",
        mandatory_for=[ProtectionTier.CRITICAL, ProtectionTier.HIGH],
    ),
    SecurityRequirement(
        name="INSTITUTIONAL_FUNDING",
        description="Package is eligible for OpenSSF security grant funding.",
        mandatory_for=[ProtectionTier.CRITICAL],
    ),
    SecurityRequirement(
        name="DAILY_INTEGRITY_CHECK",
        description="npm registry runs a daily hash-integrity check on the published tarball.",
        mandatory_for=[ProtectionTier.CRITICAL],
    ),
]


@dataclass
class PackageProfile:
    name: str
    in_degree: int          # number of packages that depend on this one
    pagerank: float         # PageRank score
    composite_score: float  # normalised 0-100 score used for tier assignment
    tier: ProtectionTier
    percentile: float       # where this package sits in the full distribution
    requirements: list[SecurityRequirement] = field(default_factory=list)
    # Simulated compliance flags (True = currently passing, False = failing)
    compliance: dict[str, bool] = field(default_factory=dict)

    def failing_requirements(self) -> list[SecurityRequirement]:
        return [r for r in self.requirements if not self.compliance.get(r.name, False)]

    def is_compliant(self) -> bool:
        return len(self.failing_requirements()) == 0

    def summary(self) -> str:
        lines = [
            f"  Package   : {self.name}",
            f"  Tier      : {self.tier.value}",
            f"  Percentile: {self.percentile:.1f}th  (in-degree={self.in_degree}, "
            f"pagerank={self.pagerank:.5f}, score={self.composite_score:.2f})",
            f"  Compliant : {'YES' if self.is_compliant() else 'NO -- see failing requirements'}",
        ]
        if self.requirements:
            lines.append("  Requirements:")
            for req in self.requirements:
                status = "[OK]" if self.compliance.get(req.name, False) else "[FAIL]"
                lines.append(f"    [{status}] {req.name}")
                lines.append(f"         {req.description}")
        return "\n".join(lines)


# ── CORE CLASSIFIER ──────────────────────────────────────────────────────────

class CriticalNodeClassifier:
    """
    Computes centrality metrics for every node in the dependency graph
    and assigns each package to a ProtectionTier.

    The composite score is:
        score = 0.6 × normalised_in_degree + 0.4 × normalised_pagerank

    Weights reflect that in-degree is the primary structural fragility
    indicator, while PageRank captures transitive importance.
    """

    IN_DEG_WEIGHT  = 0.6
    PAGERANK_WEIGHT = 0.4

    def __init__(self, graph: nx.DiGraph):
        self.G = graph
        self._profiles: dict[str, PackageProfile] = {}
        self._built = False

    def build(self) -> "CriticalNodeClassifier":
        print("  [Classifier] Computing in-degree centrality...")
        in_degrees = dict(self.G.in_degree())

        print("  [Classifier] Computing PageRank...")
        pageranks = nx.pagerank(self.G, alpha=PAGERANK_ALPHA, max_iter=200)

        # Normalise both metrics to [0, 100]
        max_indeg = max(in_degrees.values()) or 1
        max_pr    = max(pageranks.values())   or 1

        nodes = list(self.G.nodes())
        raw_scores: dict[str, float] = {}

        for node in nodes:
            norm_indeg = (in_degrees[node] / max_indeg) * 100
            norm_pr    = (pageranks[node]  / max_pr)    * 100
            raw_scores[node] = (
                self.IN_DEG_WEIGHT  * norm_indeg +
                self.PAGERANK_WEIGHT * norm_pr
            )

        # Compute per-node percentile ranks
        sorted_scores = sorted(raw_scores.values())
        n = len(sorted_scores)

        def percentile_of(score: float) -> float:
            # fraction of nodes with score <= this one
            idx = next((i for i, s in enumerate(sorted_scores) if s >= score), n - 1)
            return (idx / n) * 100

        # Critical / High thresholds (score values, not percentile values)
        critical_threshold = sorted_scores[int(n * CRITICAL_PERCENTILE / 100)]
        high_threshold     = sorted_scores[int(n * HIGH_PERCENTILE     / 100)]

        print(f"  [Classifier] Assigning tiers "
              f"(CRITICAL>=p{CRITICAL_PERCENTILE}, HIGH>=p{HIGH_PERCENTILE})...")

        for node in nodes:
            score = raw_scores[node]
            pct   = percentile_of(score)

            if score >= critical_threshold:
                tier = ProtectionTier.CRITICAL
            elif score >= high_threshold:
                tier = ProtectionTier.HIGH
            else:
                tier = ProtectionTier.STANDARD

            reqs = [r for r in REQUIREMENTS if tier in r.mandatory_for]

            # Simulate compliance: CRITICAL packages have realistic partial compliance.
            # In a live system this would query the npm registry API.
            compliance = _simulate_compliance(node, tier, in_degrees[node])

            self._profiles[node] = PackageProfile(
                name=node,
                in_degree=in_degrees[node],
                pagerank=pageranks[node],
                composite_score=score,
                tier=tier,
                percentile=pct,
                requirements=reqs,
                compliance=compliance,
            )

        self._built = True
        print(f"  [Classifier] Done. "
              f"CRITICAL={sum(1 for p in self._profiles.values() if p.tier==ProtectionTier.CRITICAL)}, "
              f"HIGH={sum(1 for p in self._profiles.values() if p.tier==ProtectionTier.HIGH)}, "
              f"STANDARD={sum(1 for p in self._profiles.values() if p.tier==ProtectionTier.STANDARD)}")
        return self

    def profile(self, package: str) -> Optional[PackageProfile]:
        return self._profiles.get(package)

    def critical_nodes(self) -> list[PackageProfile]:
        return sorted(
            [p for p in self._profiles.values() if p.tier == ProtectionTier.CRITICAL],
            key=lambda p: p.composite_score, reverse=True
        )

    def non_compliant_nodes(self) -> list[PackageProfile]:
        return [p for p in self._profiles.values()
                if p.tier == ProtectionTier.CRITICAL and not p.is_compliant()]

    def non_compliant_all(self) -> list[PackageProfile]:
        return [p for p in self._profiles.values()
                if p.tier != ProtectionTier.STANDARD and not p.is_compliant()]

    def export_csv(self, path: str):
        rows = []
        for p in sorted(self._profiles.values(),
                         key=lambda x: x.composite_score, reverse=True):
            if p.tier == ProtectionTier.STANDARD:
                continue  # only export critical/high nodes to keep file manageable
            rows.append({
                "package":         p.name,
                "tier":            p.tier.value,
                "in_degree":       p.in_degree,
                "pagerank":        round(p.pagerank, 6),
                "composite_score": round(p.composite_score, 4),
                "percentile":      round(p.percentile, 2),
                "compliant":       p.is_compliant(),
                "failing_reqs":    "|".join(r.name for r in p.failing_requirements()),
            })
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"  Exported {len(rows)} critical/high packages -> {path}")


# ── HARDENING REGISTRY ───────────────────────────────────────────────────────

class HardeningRegistry:
    """
    The live registry that npm / OpenSSF would maintain.
    Given a package name, it answers security questions.
    """

    def __init__(self, classifier: CriticalNodeClassifier):
        self._clf = classifier

    def is_critical(self, package: str) -> bool:
        p = self._clf.profile(package)
        return p is not None and p.tier == ProtectionTier.CRITICAL

    def check_publish_allowed(self, package: str, version: str) -> tuple[bool, str]:
        """
        Simulates the 'pre-publish gate' check.
        Returns (allowed: bool, reason: str).
        """
        p = self._clf.profile(package)
        if p is None:
            return True, "Package not in registry -- no restrictions."

        if p.tier == ProtectionTier.STANDARD:
            return True, "Standard package -- no additional checks required."

        failing = p.failing_requirements()
        if failing:
            names = ", ".join(r.name for r in failing)
            return False, (
                f"PUBLISH BLOCKED for '{package}' (Tier: {p.tier.value})\n"
                f"  Failing requirements: {names}\n"
                f"  Resolve all failing requirements before publishing v{version}."
            )

        return True, f"PUBLISH APPROVED for '{package}' v{version} -- all requirements met."

    def audit_report(self, top_n: int = 20) -> str:
        lines = [
            "=" * 64,
            "  HARDENING REGISTRY -- DAILY AUDIT REPORT",
            "=" * 64,
        ]

        critical = self._clf.critical_nodes()
        non_compliant = self._clf.non_compliant_nodes()
        all_hardened = self._clf.non_compliant_all()
        total_crit = len(critical)
        total_crit_high = sum(1 for p in self._clf._profiles.values()
                              if p.tier != ProtectionTier.STANDARD)

        lines.append(f"\n  Total critical nodes (CRITICAL tier)    : {len(critical):,}")
        lines.append(f"  Total hardened nodes (CRITICAL + HIGH)  : {total_crit_high:,}")
        lines.append(f"  Non-compliant (CRITICAL tier)           : {len(non_compliant):,}")
        if all_hardened:
            lines.append(f"  Non-compliant (CRITICAL + HIGH)         : {len(all_hardened):,}")
        if critical:
            compliance_rate = (1 - len(non_compliant) / total_crit) * 100
            lines.append(f"  Compliance rate (CRITICAL tier)         : {compliance_rate:.1f}%")

        lines.append(f"\n  Top {top_n} Critical Nodes (by composite score):")
        lines.append(f"  {'Rank':<5} {'Package':<25} {'In-Deg':>8} "
                     f"{'Score':>7} {'Compliant':>10}")
        lines.append("  " + "-" * 60)

        for i, p in enumerate(critical[:top_n], 1):
            compliant_str = "YES" if p.is_compliant() else "NO ⚠"
            lines.append(
                f"  {i:<5} {p.name:<25} {p.in_degree:>8,} "
                f"{p.composite_score:>7.2f} {compliant_str:>10}"
            )

        if non_compliant:
            lines.append(f"\n  ⚠  Non-Compliant Packages Requiring Immediate Action:")
            for p in sorted(non_compliant,
                             key=lambda x: x.composite_score, reverse=True)[:10]:
                failing_names = [r.name for r in p.failing_requirements()]
                lines.append(f"    • {p.name:<25}  failing: {', '.join(failing_names)}")

        lines.append("\n" + "=" * 64)
        return "\n".join(lines)


# ── COMPLIANCE SIMULATOR ─────────────────────────────────────────────────────

def _simulate_compliance(package: str, tier: ProtectionTier,
                          in_degree: int) -> dict[str, bool]:
    """
    Simulates real-world compliance state using tiered probabilities.

    Top packages (in_degree > 200): well-maintained, more resources →
        higher compliance naturally.
    Mid packages (in_degree 50-200): moderate compliance.
    Entry-level (< 50): lowest compliance — this is the gap TNHP aims to close.
    """
    import hashlib
    seed = int(hashlib.md5(package.encode()).hexdigest(), 16) % (2**31)
    rng  = __import__("random").Random(seed)

    if tier == ProtectionTier.STANDARD:
        return {}

    # Tiered compliance: top packages already do many of these things;
    # the proposal would bring lower-tier packages up to this standard.
    if in_degree > 200:
        tier_mult = 0.85  # well-maintained top packages
    elif in_degree > 50:
        tier_mult = 0.55  # mid-tier
    else:
        tier_mult = 0.30  # needs the most help — this is TNHP's target

    probs: dict[str, float] = {
        "2FA_ENFORCED":            tier_mult * 0.90,   # npm now pushes 2FA
        "MANUAL_AUDIT_ON_PUBLISH": tier_mult * 0.40,   # harder to achieve
        "LOCKED_VERSIONING":       tier_mult * 0.70,
        "DEPENDENCY_SCAN":         tier_mult * 0.80,
        "INSTITUTIONAL_FUNDING":   1.00,               # always eligible
        "DAILY_INTEGRITY_CHECK":   tier_mult * 0.85,
    }

    result = {}
    for req in REQUIREMENTS:
        if tier in req.mandatory_for:
            result[req.name] = rng.random() < probs.get(req.name, 0.5)
    return result


# ── GRAPH LOADER ─────────────────────────────────────────────────────────────

def load_graph(path: str) -> nx.DiGraph:
    print(f"  Loading data from '{path}'...")
    df = pd.read_csv(path).dropna()
    G  = nx.from_pandas_edgelist(
        df, source="source", target="target", create_using=nx.DiGraph()
    )
    print(f"  Graph loaded: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    return G


# ── CLI ENTRY POINT ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Proposal A: Critical Node Hardening Registry"
    )
    parser.add_argument("--data",    default=DATA_FILE,
                        help="Path to the npm dependency CSV")
    parser.add_argument("--package", default=None,
                        help="Look up a specific package profile")
    parser.add_argument("--publish", nargs=2, metavar=("PACKAGE", "VERSION"),
                        help="Simulate a pre-publish gate check")
    parser.add_argument("--audit",   action="store_true",
                        help="Print the daily audit report")
    parser.add_argument("--export",  default=None,
                        help="Export critical/high nodes to a CSV file")
    args = parser.parse_args()

    print("\n" + "=" * 64)
    print("  PROPOSAL A -- CRITICAL NODE HARDENING REGISTRY")
    print("=" * 64 + "\n")

    G          = load_graph(args.data)
    classifier = CriticalNodeClassifier(G).build()
    registry   = HardeningRegistry(classifier)

    # ── Default: show audit report + top packages ─────────────────────────────
    if not any([args.package, args.publish, args.export]):
        args.audit = True

    if args.audit or (not args.package and not args.publish and not args.export):
        print(registry.audit_report(top_n=20))

    # ── Single package lookup ─────────────────────────────────────────────────
    if args.package:
        p = classifier.profile(args.package)
        if p is None:
            print(f"\n  Package '{args.package}' not found in the registry.")
        else:
            print(f"\n{'='*64}")
            print(f"  PACKAGE PROFILE: {args.package}")
            print(f"{'='*64}")
            print(p.summary())

    # ── Pre-publish gate simulation ───────────────────────────────────────────
    if args.publish:
        pkg, ver = args.publish
        allowed, message = registry.check_publish_allowed(pkg, ver)
        print(f"\n{'='*64}")
        print(f"  PRE-PUBLISH GATE: {pkg} v{ver}")
        print(f"{'='*64}")
        print(f"\n  {message}")
        sys.exit(0 if allowed else 1)

    # ── Export ────────────────────────────────────────────────────────────────
    if args.export:
        classifier.export_csv(args.export)


if __name__ == "__main__":
    main()