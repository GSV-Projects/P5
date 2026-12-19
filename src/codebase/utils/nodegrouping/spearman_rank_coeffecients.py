import numpy as np
from scipy.stats import spearmanr


class spearman_rank_calc:
    '''
    Class used for calculating a square matrix for a specific set of nodes.
    Describing spearman rank correlation between all nodes.

    Parameters
    ----------    
    dataset (Pandas Dataframe) : Contains Active power measurements from all nodes.

    nodes (List) : The list of nodes which we compute a matrix for.
    '''
    def __init__(self, dataset, nodes):
        self.nodes = nodes
        self.df = dataset

    def spearman_matrix_calc(self):
        '''
        Function that calculates the spearman rank correlation between all combination of nodes given.

        Returns:
            Distance matrix (2D np.array): A 2D matrix that contains the spearman rank correlation between all nodes specified.
        '''

        n = len(self.nodes)
        distance_matrix = np.zeros((n, n)) # Create a square matrix the size of the number of nodes.

        # Loop through all unique combinations of nodes. Second loop uses + 1 to avoid dupliate calculations (Calculating 26 -> 27 is the same as 27 -> 26)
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