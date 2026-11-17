import pandas as pd
from scipy.stats import spearmanr
import numpy as np

#TODO : 1. 'Fix so we dont read from csv', 2. Fix into class


class spearman_rank_calc:
    def __init__(self, dataset):
        self.nodes = [26,27,28,29,32,34,36,37,43] 
        self.coefficient_matrix = np.zeros((9,9))
        self.df = dataset

    def load_active_power(self): # Check and ensure correct path
        self.df["active_power"] = self.df["consumed_kW"] - self.df["generated_kW"]
        return self.df.pivot_table(
            index="timestamp",
            columns="gridElementId",
            values="active_power",
            aggfunc="mean",
        )


    def spearman_matrix_calc(self):
        power = self.load_active_power()

        for i, node_a in enumerate(self.nodes):
            for j, node_b in enumerate(self.nodes):
                if node_a == node_b:
                    pair = power[[node_a]].dropna()
                else:
                    pair = power[[node_a, node_b]].dropna()
                rho = spearmanr(pair[node_a], pair[node_b])[0]
                self.coefficient_matrix[i,j] = rho
        return self.coefficient_matrix

