from scipy.cluster.hierarchy import dendrogram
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
    kwargs.setdefault(
        "labels",
        [shownode.get(i, i) for i in range(n_samples)],
    )
    dendrogram(linkage_matrix, **kwargs)