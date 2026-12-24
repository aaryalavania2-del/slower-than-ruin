"""Brute-force edge expansion of the Petersen graph (Theorem 5.1(c) tightness).
Run: python petersen_expansion.py   (requires networkx)"""
import itertools, networkx as nx
G = nx.petersen_graph(); n = G.number_of_nodes()
phi = min(sum((u in S) != (v in S) for u, v in G.edges()) / len(S)
          for k in range(1, n//2 + 1) for S in map(set, itertools.combinations(G, k)))
print(f"phi(Petersen) = {phi} (paper: 1), so phi*n/2 = {phi*n/2}")
