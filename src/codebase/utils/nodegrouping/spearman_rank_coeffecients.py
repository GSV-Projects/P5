import numpy as np
from scipy.stats import spearmanr


class spearman_rank_calc:
    def __init__(self, dataset, nodes):
        self.nodes = nodes
        self.df = dataset

    def spearman_matrix_calc(self):
        n = len(self.nodes)
        distance_matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(i + 1, n):
                node_a = self.nodes[i]
                node_b = self.nodes[j]

                # Align observations by timestamp and remove missing pairs
                pair = self.df[[node_a, node_b]].dropna()

                rho = spearmanr(
                    pair[node_a],
                    pair[node_b]
                )[0]

                # Treat undefined correlations as incompatible
                if not np.isfinite(rho):
                    distance = 2.0
                else:
                    distance = 1 - rho

                distance_matrix[i, j] = distance
                distance_matrix[j, i] = distance

        return distance_matrix