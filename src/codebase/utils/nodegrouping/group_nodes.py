from mean_pairwise_difference import mean_pairwise_diff
from spearman_rank_coeffecients import spearman_rank_calc
from sklearn.cluster import AgglomerativeClustering
import pandas as pd


df = pd.read_csv(
    "src/data/PowerMeasurement2025.csv",
    parse_dates=["timestamp"]
)

# Map matrix positions to actual node IDs
shownode = {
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


# --------------------------------------------------
# Stage 1: Magnitude-based clustering
# --------------------------------------------------

d_matrix = mean_pairwise_diff(df).distance_matrix_calc()

magnitude_clustering = AgglomerativeClustering(
    n_clusters=None,
    distance_threshold=35,
    metric="precomputed",
    linkage="average",
)

magnitude_labels = magnitude_clustering.fit_predict(d_matrix)

groups_dict = {}

for i, label in enumerate(magnitude_labels):
    node_id = shownode[i]

    if label not in groups_dict:
        groups_dict[label] = []

    groups_dict[label].append(node_id)


print("Initial magnitude groups:")
print(groups_dict)


# --------------------------------------------------
# Stage 2: Spearman-based refinement
# --------------------------------------------------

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


print("\nFinal refined groups:")
print(refined_groups)




#plt.title("Hierarchical Clustering Dendrogram")
# plot the top three levels of the dendrogram
#plot_dendrogram(groups, truncate_mode="level", p=4)
#plt.xlabel("Number of points in node (or index of point if no parenthesis).")
#plt.show()