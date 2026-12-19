import numpy as np

class mean_diff:
    '''
    Class that calculates the distance matrix for magnitude using mean differnece.
    '''
    def __init__(self, dataset):
        self.nodes = [26,27,28,29,32,34,36,37,43] 
        self.distance_matrix = np.zeros((9,9))
        self.df = dataset

    def distance_matrix_calc(self):
        '''
        Function used to make a distance matrix, by calculating the distance between all combinations of nodes.

        Returns:
        Distance matrix (2D Np.array): Returns a square matrix describing the distance between all nodes.
        '''
        for i, node_a in enumerate(self.nodes):
          for j, node_b in enumerate(self.nodes):
              dif = abs(self.df[node_a].mean() - self.df[node_b].mean())
              self.distance_matrix[i,j] = dif
        return self.distance_matrix