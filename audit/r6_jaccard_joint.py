import pickle
import os
import numpy as np
import networkx as nx
from itertools import combinations

campaigns = ['russia', 'UAE', 'cuba', 'iran', 'venezuela', 'china']
signals = ['coRT', 'coURL', 'hashSeq', 'fastRT', 'tweetSim']

for campaign in campaigns:
    path = os.path.expanduser(
        f"~/cib-causal-audit/data/IOHunter/data/processed/{campaign}/0.7_datasets.pkl")
    with open(path, 'rb') as f:
        data = pickle.load(f)

    # Edge sets
    edge_sets = {}
    for s in signals:
        G = data[s]
        edge_sets[s] = set(frozenset(e) for e in G.edges())

    print(f"\n=== {campaign} — Jaccard overlap ===")
    print(f"{'':12}", end="")
    for s in signals:
        print(f"{s:>10}", end="")
    print()
    for s1 in signals:
        print(f"{s1:12}", end="")
        for s2 in signals:
            inter = len(edge_sets[s1] & edge_sets[s2])
            union = len(edge_sets[s1] | edge_sets[s2])
            j = inter/union if union > 0 else 0
            print(f"{j:>10.3f}", end="")
        print()

    # IO-to-IO edge contribution gamma_s
    labels = data['labels']
    nodes = list(data['graph'].nodes())
    io_nodes = set(n for n, l in zip(nodes, labels) if l == 1)

    print(f"\n{campaign} — IO-to-IO edge contribution (gamma_s):")
    total_io_edges = set()
    for s in signals:
        G = data[s]
        io_edges = set(frozenset(e) for e in G.edges()
                      if e[0] in io_nodes and e[1] in io_nodes)
        total_io_edges |= io_edges

    for s in signals:
        G = data[s]
        io_edges_s = set(frozenset(e) for e in G.edges()
                        if e[0] in io_nodes and e[1] in io_nodes)
        gamma = len(io_edges_s) / len(total_io_edges) if total_io_edges else 0
        print(f"  {s:12}: gamma = {gamma:.3f} ({len(io_edges_s)} IO-IO edges)")
