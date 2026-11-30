from mean_pairwise_difference import mean_pairwise_diff
from spearman_rank_coeffecients import spearman_rank_calc
from sklearn.cluster import AgglomerativeClustering
import pandas as pd
from mean_difference import mean_diff

class group_nodes:
    def __init__(self, dataset):
        self.df = self.load_active_power(dataset)
        self.shownode = {
        0: 26,
        1: 27,
        2: 28,
        3: 29,
        4: 32,
        5: 34,
        6: 36,
        7: 37,
        8: 43
        }
        
    def load_active_power(self, dataset):
        df = pd.read_csv(
                dataset,
                parse_dates=["timestamp"]
            )
        # Avoid modifying the original DataFrame
        active_power = (
            df["consumed_kW"] - df["generated_kW"]
        )

        return df.assign(
            active_power=active_power
        ).pivot_table(
            index="timestamp",
            columns="gridElementId",
            values="active_power",
            aggfunc="mean",
        )
    
    # --------------------------------------------------
    # Magnitude-based clustering
    # --------------------------------------------------
    def group_by_magnitude(self):
        df = self.df
        d_matrix = mean_pairwise_diff(df).distance_matrix_calc()

        b_matrix = mean_diff(df).distance_matrix_calc()
        print(b_matrix)
        

        magnitude_clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=35,
            metric="precomputed",
            linkage="average",
        )

        magnitude_labels = magnitude_clustering.fit_predict(b_matrix)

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
        spearman_threshold = 0.7
        distance_threshold = 1 - spearman_threshold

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


data = group_nodes("PowerMeasurement2025.csv")
magnitude_groups = data.group_by_magnitude()
print("Magnitude-based groups:", magnitude_groups)
groups = data.group_by_spearman(magnitude_groups)
print("Refined groups after Spearman-based clustering:", groups)
