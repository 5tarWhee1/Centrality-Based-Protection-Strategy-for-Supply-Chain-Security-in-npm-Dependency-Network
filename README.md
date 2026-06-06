# Securing the Software Supply Chain: A Centrality-Based Protection Strategy for the npm Dependency Network


A network science approach to securing the npm ecosystem. This project models the npm dependency graph as a **scale-free network**, then proposes and rigorously evaluates two complementary security strategies: **Targeted Node Hardening Protocol (TNHP)** and **Dependency Weight Warning (DWW)**.

## Table of Contents

- [Overview](#overview)
- [Background: npm as a Scale-Free Network](#background-npm-as-a-scale-free-network)
- [Proposed Strategies](#proposed-strategies)
  - [Proposal A: Targeted Node Hardening Protocol (TNHP)](#proposal-a-targeted-node-hardening-protocol-tnhp)
  - [Proposal B: Dependency Weight Warning (DWW)](#proposal-b-dependency-weight-warning-dww)
- [Project Structure](#project-structure)
- [Pipeline & Simulation Design](#pipeline--simulation-design)
- [Key Findings](#key-findings)
- [Installation & Usage](#installation--usage)
  - [Prerequisites](#prerequisites)
  - [Quick Start](#quick-start)
  - [Individual Module Usage](#individual-module-usage)
- [Results](#results)
- [Data Source](#data-source)
- [Platform Notes (Windows/GBK)](#platform-notes-windowsgbk)

---

## Overview

Modern software development depends heavily on package ecosystems like npm. When a single compromised package can cascade through thousands of downstream projects, the **structure of the dependency graph itself** becomes a security concern.

This project asks two central questions:

1. **Is the npm dependency network scale-free?** (If so, it is robust to random failures but catastrophically fragile under targeted hub attacks.)
2. **Can we design practical, deployable strategies that exploit this topology to improve security?**

We answer both questions with data-driven network science: graph characterization, centrality analysis, multi-wave attack simulation, probabilistic cascade modeling, and quantitative evaluation against traditional baselines.

## Background: npm as a Scale-Free Network

Using a dataset of **~53,000 packages** and **~78,000 dependency edges**, we establish that npm exhibits classic scale-free topology:

| Metric | Value | Scale-Free Expectation |
|--------|-------|----------------------|
| Power-law exponent γ | ~2.2–2.4 | γ ∈ [2, 3] |
| Gini coefficient | > 0.9 | High inequality |
| Top 1% nodes | Control ~60%+ of edges | Hub dominance |
| Degree variance | Orders of magnitude above ER equivalent | Heavy-tailed |
| Heterogeneity κ | >> 20 | Percolation fragile |

**Implication:** The network is resilient to random package failures but highly vulnerable to targeted attacks on top hubs (e.g., `lodash`, `axios`, `react`, `chalk`). This structural property is the mathematical foundation for our defense strategies.

## Proposed Strategies

### Proposal A: Targeted Node Hardening Protocol (TNHP)

A **centrality-based node protection registry** that classifies every npm package into a protection tier and enforces graduated security requirements.

**How it works:**
1. Compute a composite centrality score for each package: `0.6 × normalized in-degree + 0.4 × normalized PageRank`
2. Classify packages into three tiers by percentile:
   - **CRITICAL** (top 1%) — mandatory 2FA, manual code audit, locked versioning, dependency scanning, institutional funding, daily integrity checks
   - **HIGH** (top 5%) — mandatory 2FA, locked versioning, dependency scanning
   - **STANDARD** — no additional requirements
3. Simulate a pre-publish gate that blocks releases until requirements are met

**Advanced variant (TNHP-Advanced):** Adds K-Core decomposition and approximate betweenness centrality to protect **structural bridge nodes** that standard degree metrics miss.

### Proposal B: Dependency Weight Warning (DWW)

An **edge-level risk assessment system** that flags "low-value, high-risk" dependency edges.

**How it works:**
1. Identify hub packages (top 1% by in-degree)
2. For each edge `(source → target)` where the target is a hub, check if the source has very few total dependencies (out-degree ≤ threshold)
3. Score and flag edges: a package with only 1–2 dependencies that imports a massive hub is likely trivially replaceable
4. Simulate `npm install` intercepts with warnings (non-blocking) and recommendations

**Risk score formula:**
```
risk = 0.50 × target_hub_score + 0.35 × source_triviality + 0.15 × singleton_bonus
```

## Project Structure

```
├── src/
│   ├── run.py                          # Master orchestrator — runs full pipeline
│   ├── characterization.py             # Scale-free property verification
│   ├── hardening.py                    # Proposal A: TNHP implementation
│   ├── advanced_hardening.py           # K-Core + Betweenness bridge detection
│   ├── dww.py                          # Proposal B: DWW implementation
│   ├── response.py                     # Multi-wave disturbance simulation (4 strategies)
│   ├── disturb.py                      # Typed attack methods (5 threat vectors)
│   ├── cascade_simulation.py           # Probabilistic SI malware cascade
│   ├── baseline_comparison.py          # TNHP vs traditional immunization baselines
│   └── metrics.py                      # 12 quantitative evaluation metrics
├── notebooks/
│   └── dependency_analysis.ipynb       # Exploratory analysis notebook
├── data/                               # ← Place npm_data.csv here before running
├── requirements.txt
├── .gitignore
└── README.md
```

## Pipeline & Simulation Design

The master pipeline (`run.py`) executes the following steps:

```
STEP 1  → Network Characterization       (scale-free proof)
STEP 2  → Proposal A: TNHP Registry      (critical node classification)
STEP 2B → Advanced Topology Insights     (K-Core + Betweenness bridges)
STEP 3  → Proposal B: DWW System         (edge risk flagging)
STEP 4  → Disturbance Response           (4 strategies × 3 attack scenarios)
STEP 4B → Typed Attack Methods           (5 threat vectors with distinct breach probabilities)
STEP 4C → Cascade Simulation             (probabilistic SI model + beta sweep)
STEP 5  → Baseline Immunization          (TNHP vs random/acquaintance/degree)
STEP 6  → Evaluation Metrics             (12 metrics across both proposals)
```

### Simulation Design

- **Attack scenarios:** Targeted (hub-first), Random, and Mixed (alternating)
- **Threat vectors:** Credential stuffing, social engineering, supply chain poisoning, zero-day exploit, insider threat — each with distinct base breach probabilities
- **Cascade model:** Upstream SI (Susceptible-Infected) propagation with transmission probability β. Hardened nodes experience 80% transmission penalty
- **Fair comparison:** All strategies tested against the **identical** attack sequence; hardening benefit comes from nodes resisting removal, not from a weaker attack
- **Monte Carlo:** 20–30 trials per condition; results reported as mean ± std

## Key Findings

1. **npm is definitively scale-free** — power-law exponent γ ∈ [2, 3], extreme hub dominance, Gini > 0.9
2. **TNHP provides substantial protection** — hardened networks retain 15–30% more connectivity under targeted attack compared to unprotected baseline
3. **DWW edge pruning reduces structural fragility** — lowers the heterogeneity coefficient κ, raising the theoretical percolation threshold
4. **Combined A+B offers the strongest defense** — node hardening blocks attack entry points while edge pruning removes the structural paths that amplify cascades
5. **Hardening effectiveness degrades gracefully** against more sophisticated attackers (insider threat > zero-day > social engineering > credential stuffing)
6. **TNHP-Advanced (with betweenness centrality) outperforms** degree-threshold, acquaintance immunization, and random baselines, especially against bridge-targeted attacks

## Installation & Usage

### Prerequisites

- Python 3.8+
- Windows, macOS, or Linux

### Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place npm_data.csv inside data/ (see Data Source below)

# 4. Run the full pipeline (generates all figures and reports; ~15–30 min)
python src/run.py

# 5. View results
ls outputs/
ls *.png
```

**Note:** The full pipeline may take 15–30 minutes depending on your hardware (large graph computations).

### Individual Module Usage

```bash
# Network Characterization (prove npm is scale-free)
python src/characterization.py --data data/npm_data.csv --export outputs/characterization_report.txt

# Proposal A: Critical Node Registry
python src/hardening.py --data data/npm_data.csv --audit
python src/hardening.py --data data/npm_data.csv --package lodash

# Proposal B: Dependency Weight Warning
python src/dww.py --data data/npm_data.csv --report
python src/dww.py --data data/npm_data.csv --install axios --from my-package

# Disturbance Response Simulation
python src/response.py --data data/npm_data.csv --scenario targeted --waves 5 --wave-size 20

# Typed Attack Methods
python src/disturb.py --data data/npm_data.csv --scenario targeted --attack-method zero_day_exploit
python src/disturb.py --data data/npm_data.csv --compare-methods

# Cascade Simulation
python src/cascade_simulation.py --data data/npm_data.csv --beta 0.4 --trials 30
python src/cascade_simulation.py --data data/npm_data.csv --beta-sweep

# Baseline Comparison
python src/baseline_comparison.py --data data/npm_data.csv --budget 534 --trials 20

# Evaluation Metrics
python src/metrics.py --data data/npm_data.csv --waves 5 --wave-size 20
```

## Results

All output files are generated automatically:

| Output | Description |
|--------|-------------|
| `network_characterization.png` | Log-log degree distribution + power-law fit |
| `disturbance_response_*.png` | LCC health curves across 4 protection strategies |
| `disturbance_*_*.png` | Attack method comparison (5 threat vectors) |
| `disturbance_method_comparison_*.png` | Hardening effectiveness vs attacker sophistication |
| `cascade_simulation.png` | Final infection counts per strategy |
| `cascade_beta_sweep.png` | Transmission rate sensitivity analysis |
| `baseline_comparison.png` | LCC degradation curves for 5 immunization strategies |
| `comparative_analysis_final.png` | 4-panel academic figure (robustness × 2, fragmentation, cascade) |
| `evaluation_metrics.png` | 5-panel quantitative metrics dashboard |

## Data Source

The dataset (`npm_data.csv`) is sourced from the **Google BigQuery npm dataset** (`bigquery-public-data.npm.downloads`), obtained via:

```sql
SELECT source, target
FROM npm_dependency_graph
WHERE edge_type = 'DEPENDS_ON'
```

- **Nodes:** 53,481 unique npm packages
- **Edges:** 78,520 dependency relationships
- **Format:** CSV (`source`, `target`) representing a directed edge: `source` depends on `target`

---

**Course:** Introduction to Network Science (网络科学导论)  
**Author:** Star Wheel  
**Date:** June 2026
