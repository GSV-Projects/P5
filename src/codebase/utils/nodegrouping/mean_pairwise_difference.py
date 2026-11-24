import numpy as np

class mean_pairwise_diff:
    def __init__(self, dataset):
        self.nodes = [26,27,28,29,32,34,36,37,43] 
        self.distance_matrix = np.zeros((9,9))
        self.df = dataset

    def mean_difference(self, node_a, node_b):
        differences = abs(node_a - node_b)
        return differences.mean()
    
    def distance_matrix_calc(self):
        for i, node_a in enumerate(self.nodes):
            for j, node_b in enumerate(self.nodes):
                dif = self.mean_difference(self.df[node_a], self.df[node_b])
                self.distance_matrix[i,j] = dif
        return self.distance_matrix


