import numpy as np
from scipy.stats import spearmanr


class spearman_rank_calc:
    def __init__(self, dataset, nodes):
        self.nodes = nodes
        self.df = dataset

    def load_active_power(self):
        # Avoid modifying the original DataFrame
        active_power = (
            self.df["consumed_kW"] - self.df["generated_kW"]
        )

        return self.df.assign(
            active_power=active_power
        ).pivot_table(
            index="timestamp",
            columns="gridElementId",
            values="active_power",
            aggfunc="mean",
        )

    def spearman_matrix_calc(self):
        power = self.load_active_power()

        n = len(self.nodes)
        distance_matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(i + 1, n):
                node_a = self.nodes[i]
                node_b = self.nodes[j]

                # Align observations by timestamp and remove missing pairs
                pair = power[[node_a, node_b]].dropna()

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