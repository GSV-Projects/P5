from .mean_pairwise_difference import mean_pairwise_diff
from .spearman_rank_coeffecients import spearman_rank_calc
from sklearn.cluster import AgglomerativeClustering
from .mean_difference import mean_diff
from .dendrogram import plot_dendrogram
from sklearn.model_selection import train_test_split
from matplotlib import pyplot as plt
import pandas as pd
class group_nodes:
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
        training_activepower = []
        for df in dataset:
            X_g = df.iloc[:, :-1] # Features
            Y_g = df.iloc[:, -1] # Target
            y_train = train_test_split(X_g, Y_g, test_size=0.1, random_state=42, shuffle=False)[2]
            training_activepower.append(y_train)


        dfs = [df for i, df in enumerate(training_activepower) if i not in [0, 7, 11]]

        result_df = pd.concat(
            [df.rename(self.shownode[j]) for j, df in enumerate(dfs)],
            axis=1
        )

        return result_df
    
    # --------------------------------------------------
    # Magnitude-based clustering
    # --------------------------------------------------
    def group_by_magnitude(self):
        if self.magnitude_measure == "pairwise_mean":
            d_matrix = mean_pairwise_diff(self.df).distance_matrix_calc()
        elif self.magnitude_measure == "mean":
            d_matrix = mean_diff(self.df).distance_matrix_calc()
        else:
            print("error choose valid, magnitude measure") #make an actual error at one point
        

        magnitude_clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=self.max_distance,
            metric="precomputed",
            linkage="average",
        )

        magnitude_labels = magnitude_clustering.fit_predict(d_matrix)
        groups_dict = {}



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
        df = self.df

        distance_threshold = 1 - self.sperman_threshold

        spearman_clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=distance_threshold,
            metric="precomputed",
            linkage="complete",
        )

        refined_groups = {}
        new_group_id = 0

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
        magnitude_groups = self.group_by_magnitude()
        groups = self.group_by_spearman(magnitude_groups)
        print(groups)
        return groups



    def return_training_data(self, groups, iteration):
        dfs_g = [self.dfs[self.translator[i]] for i in groups[iteration]]

        
        grouped_df = pd.concat(
            [df.iloc[[i]] for i in range(min(len(df) for df in dfs_g))
            for df in dfs_g],
            ignore_index=True
        )

        X_g = grouped_df.iloc[:, :-1] # Features
        Y_g = grouped_df.iloc[:, -1] # Target
            
        # Test train split, kan også ændres senere
        X_train, X_test, y_train, y_test = train_test_split(X_g, Y_g, test_size=0.1, random_state=42, shuffle=False)


        return X_train, y_train, X_test

