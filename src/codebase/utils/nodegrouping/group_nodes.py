from mean_pairwise_difference import mean_pairwise_diff
from sklearn.cluster import AgglomerativeClustering
from matplotlib import pyplot as plt
from scipy.cluster.hierarchy import dendrogram
import pandas as pd
import numpy as np


shownode =  {
    0 : 26,
    1 : 27,
    2 : 28,
    3 : 29,
    4 : 32,
    5 : 34,
    6 : 36,
    7 : 37,
    8 : 43
}


def plot_dendrogram(model, **kwargs):
    # Create linkage matrix and then plot the dendrogram

    # create the counts of samples under each node
    counts = np.zeros(model.children_.shape[0])
    n_samples = len(model.labels_)
    for i, merge in enumerate(model.children_):
        current_count = 0
        for child_idx in merge:
            if child_idx < n_samples:
                current_count += 1  # leaf node
            else:
                current_count += counts[child_idx - n_samples]
        counts[i] = current_count

    linkage_matrix = np.column_stack(
        [model.children_, model.distances_, counts]
    ).astype(float)

    # Plot the corresponding dendrogram
    dendrogram(linkage_matrix, **kwargs)

    
list_of_nodes = [26,27,28,29,32,34,36,37,43]

df = pd.read_csv("PowerMeasurement2025.csv", parse_dates=["timestamp"])
d_matrix = mean_pairwise_diff(df).distance_matrix_calc()

clustering = AgglomerativeClustering(
                        n_clusters=None,
                        distance_threshold=0,
                        metric="precomputed",
                        linkage="average",
                        )

labels = clustering.fit(d_matrix)

print(labels)

plt.title("Hierarchical Clustering Dendrogram")
# plot the top three levels of the dendrogram
plot_dendrogram(labels, truncate_mode="level", p=4)
plt.xlabel("Number of points in node (or index of point if no parenthesis).")
plt.show()





