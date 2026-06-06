"""
advanced_hardening.py
======================
Enhances the Critical Node classification by incorporating
K-Core Decomposition and Approximate Betweenness Centrality.
"""

import argparse
import sys
import networkx as nx
import pandas as pd

# -- Encoding note: PYTHONIOENCODING=utf-8 should be set externally. --

def load_graph(path):
    print(f"Loading '{path}'...")
    df = pd.read_csv(path).dropna()
    return nx.from_pandas_edgelist(df, source="source", target="target", create_using=nx.DiGraph())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="npm_data.csv")
    args = parser.parse_args()

    G = load_graph(args.data)
    
    print("\n[Advanced] Computing K-Core Decomposition...")
    # K-core usually operates on undirected, unweighted graphs to find structural density
    Gu = G.to_undirected()
    Gu.remove_edges_from(nx.selfloop_edges(Gu))
    core_numbers = nx.core_number(Gu)
    max_core = max(core_numbers.values())
    print(f"Network has a maximum K-Core of {max_core}.")

    print("\n[Advanced] Computing Approximate Betweenness Centrality...")
    # Betweenness is O(NM). For 50k nodes, sample 1000 sources for stable estimates.
    betweenness = nx.betweenness_centrality(G, k=1000, seed=42)

    in_deg = dict(G.in_degree())
    
    # Create an advanced profile dataframe
    data = []
    for node in G.nodes():
        data.append({
            "Package": node,
            "In-Degree": in_deg[node],
            "Coreness": core_numbers[node],
            "Betweenness": betweenness[node]
        })
        
    df = pd.DataFrame(data)
    
    # Find Hidden Bridges: High Betweenness, but NOT in the top 1% of In-Degree
    hub_threshold = df["In-Degree"].quantile(0.99)
    bridges = df[(df["In-Degree"] < hub_threshold) & (df["Betweenness"] > 0)].sort_values("Betweenness", ascending=False)
    
    print("\n" + "="*60)
    print("  ADVANCED HARDENING INSIGHTS")
    print("="*60)
    
    print("\nTop 5 Nodes by Structural Coreness (The Deepest Core):")
    top_core = df.sort_values(["Coreness", "In-Degree"], ascending=[False, False]).head(5)
    for _, row in top_core.iterrows():
        print(f"  - {row['Package']:<20} (Coreness: {row['Coreness']}, In-Degree: {row['In-Degree']})")

    print("\nTop 5 Hidden Bridges (High Betweenness, relatively Low Degree):")
    print("These represent structural bottlenecks that standard degree-metrics miss.")
    for _, row in bridges.head(5).iterrows():
        print(f"  - {row['Package']:<20} (Betweenness: {row['Betweenness']:.5f}, In-Degree: {row['In-Degree']})")
        
    print("\nConclusion for Essay:")
    print("Adding K-Core and Betweenness Centrality to Proposal A ensures that we protect")
    print("not just popular endpoints, but the structural transit corridors of the network.")

if __name__ == "__main__":
    main()