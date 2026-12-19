from .mean_pairwise_difference import mean_pairwise_diff
from .spearman_rank_coeffecients import spearman_rank_calc
from sklearn.cluster import AgglomerativeClustering
from .mean_difference import mean_diff
from .dendrogram import plot_dendrogram
from sklearn.model_selection import train_test_split
from matplotlib import pyplot as plt
import pandas as pd


class group_nodes:
    """
    Group_nodes provides all the nessesary methods methods from grouping nodes. To combining their data into a collective dataframe

    Parameters
    ----------
    dataset : The entire pandas dataframe, containing all data observations

    spearman_threshold : Int between 0 - 1. Indicates the minimum spearman rank correlation between grouped nodes: Default value is 0.7

    max_distance_magnitude: Int between 0 - inf. Indicates the maximum distance in magnitude between nodes in each group. Default value is 35

    magnitude_measure: Specifies the method for measuring magnitude. Choose between "mean" or "pairwise_mean". Default value is "pairwise_mean"

    """
    def __init__(self, dataset, spearman_threshold=0.7, max_distance_magnitude=25, magnitude_measure="pairwise_mean"):
        self.shownode = {
            0: 26, 1: 27, 2: 28, 3: 29, 4: 32,
            5: 34, 6: 36, 7: 37, 8: 43
        }
        self.translator = {
            25: 0, 26: 1, 27: 2, 28: 3, 29: 4,
            32: 5, 34: 6, 35: 7, 36: 8, 37: 9,
            43: 10, 44: 11
        }
        self.translator_r = {
            0: 25, 1: 26, 2: 27, 3: 28, 4: 29,
            5: 32, 6: 34, 7: 35, 8: 36, 9: 37,
            10: 43, 11: 44
        }
        self.dfs = dataset
        self.df = self.load_active_power(dataset)
        self.magnitude_measure = magnitude_measure
        self.sperman_threshold = spearman_threshold
        self.max_distance = max_distance_magnitude

        
    def load_active_power(self, dataset):
        '''
        Function for isolating the the active power column from all nodes. As grouping will be performed based on these values
    
        Returns:
            Dataframe: Returns a combined dataframe with all active power measures from each node. This only includes the active power measures thats is part of the training data. Using a 90/10 split
        '''
        training_activepower = []
        for df in dataset:
            X_g = df.iloc[:, :-1] # Features
            Y_g = df.iloc[:, -1] # Target
            y_train = train_test_split(X_g, Y_g, test_size=0.1, random_state=42, shuffle=False)[2] # Save only the training active power values for each node to avoid dataleak
            training_activepower.append(y_train)


        dfs = [df for i, df in enumerate(training_activepower) if i not in [0, 7, 11]] # Combine every node into one big dataset, with the exclusion of nodes 25, 35 and 44 as we dont intent to group these

        # Rename the columns to use correct grid IDs
        result_df = pd.concat(
            [df.rename(self.shownode[j]) for j, df in enumerate(dfs)],
            axis=1
        )

        return result_df
    
    # --------------------------------------------------
    # Magnitude-based clustering
    # --------------------------------------------------
    def group_by_magnitude(self):
        '''
        Function that uses unsupervised clustering algorithm, agglomerative clustering to group nodes based on a distance matrix discribing difference in magnitude between each node.
    
        Returns:
        Dict: Returns a dictionary of the formed groups, with keys indexing from 0. and values being an array of the grouped node ids.
        '''

        # Select the correct magnitude measure method, based on parameter given to the constructor.
        if self.magnitude_measure == "pairwise_mean":
            d_matrix = mean_pairwise_diff(self.df).distance_matrix_calc()
        elif self.magnitude_measure == "mean":
            d_matrix = mean_diff(self.df).distance_matrix_calc()
        else:
            print("error choose valid, magnitude measure")
        

        magnitude_clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=self.max_distance,
            metric="precomputed",
            linkage="average",
        )

        # Agglomerative clustering assigning a group to each node.
        magnitude_labels = magnitude_clustering.fit_predict(d_matrix)

        groups_dict = {}

        # Iterative through the labels given to each node, and put them in the same array.
        for i, label in enumerate(magnitude_labels):
            node_id = self.shownode[i]

            if label not in groups_dict:
                groups_dict[label] = []

            groups_dict[label].append(node_id)

        return groups_dict


    # --------------------------------------------------
    # Spearman-based refinement
    # --------------------------------------------------

    def group_by_spearman(self, groups_dict):
        '''
        Function that takes it output of the initial grouping done by magnitude. Agglomerative clustering is then perform on each group with a distance matrix describing distance in spearman rank correlation. to insure a minumum correlation between all nodes.

        Args:
        groups_dict (Dict) : The initial groups formed using agglomerative clustering with a magnitude difference matrix.

        Returns:
        Dict: Returns a dictionary of the final groups where all nodes in a group have a minimum sperman rank correlation as, specified in the constructor of the class.
        '''
        df = self.df

        distance_threshold = 1 - self.sperman_threshold # Make the spearman rank theshold a distance threshold, as the matrix used in agglomerative clustering describes distance.

        spearman_clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=distance_threshold,
            metric="precomputed",
            linkage="complete",
        )

        refined_groups = {}
        new_group_id = 0

        # Iterate through each group formed by magnitude.
        for original_group in groups_dict.values():

            # No need to cluster a group containing only one node
            if len(original_group) == 1:
                refined_groups[new_group_id] = original_group
                new_group_id += 1
                continue

            # Calculate pairwise Spearman distances within this group
            spearman_matrix = spearman_rank_calc(
                df,
                original_group
            ).spearman_matrix_calc()

            # Obtain refined cluster labels
            spearman_labels = spearman_clustering.fit_predict(
                spearman_matrix
            )

            # Map refined labels back to original node IDs
            for label in set(spearman_labels):
                nodes = [
                    node
                    for node, cluster_label
                    in zip(original_group, spearman_labels)
                    if cluster_label == label
                ]

                refined_groups[new_group_id] = nodes
                new_group_id += 1
        return refined_groups

    def return_groups(self):
        '''
        Function that returns the finally formed groups

        Returns:
        Dict : Dictionary of the finally formed groups
        '''
        magnitude_groups = self.group_by_magnitude()
        groups = self.group_by_spearman(magnitude_groups)
        return groups



    def return_training_data(self, groups, iteration):
        '''
        Function used for returning the training data from combining the observations of each node in a group into one big dataframe. All observations are concatenated in a way that preserves the original chronology of observations.

        Args:
        groups (Dict) : The dictionary containing grouped nodes.

        iteration (int) : Specifies which group to return training data for.

        Returns:
        Dict: Returns a dictionary of the final groups where all nodes in a group have a minimum sperman rank correlation as, specified in the constructor of the class.
        '''
        dfs_g = [self.dfs[self.translator[i]] for i in groups[iteration]] # Copies the dataframe of each node in the group we're interested in

        # Concatenates the dataframes into one. This is done by taking one row at a time from each dataframe. To ensure the chronological order is preserved.
        grouped_df = pd.concat(
            [df.iloc[[i]] for i in range(min(len(df) for df in dfs_g))
            for df in dfs_g],
            ignore_index=True
        )

        X_g = grouped_df.iloc[:, :-1] # Features
        Y_g = grouped_df.iloc[:, -1] # Target
            
        X_train, X_test, y_train, y_test = train_test_split(X_g, Y_g, test_size=0.1, random_state=42, shuffle=False) # Split the data in to 90/10 datasplit. y_test is not used as experiments will use the test y values for an individual node.


        return X_train, y_train, X_test