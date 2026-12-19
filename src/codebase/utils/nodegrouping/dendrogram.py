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
    """
    Plot a dendrogram representing the results of an agglomerative
    clustering model from scikit-learn.

    The function converts the fitted AgglomerativeClustering model into
    a linkage matrix compatible with SciPy's dendrogram() function.

    Args:
        model: A fitted sklearn.cluster.AgglomerativeClustering model.
               The model must have been fitted with distance_threshold
               set, or otherwise configured to compute distances
               (compute_distances=True).
        **kwargs: Additional keyword arguments passed to SciPy's
                  dendrogram() function. If no labels are provided,
                  the sample indices are used as default labels.

    Returns:
        None. Displays the dendrogram.

    """

    # Create a linkage matrix from the fitted agglomerative clustering model.
    # SciPy's dendrogram() requires a linkage matrix containing:
    # [index of first child, index of second child, merge distance,
    #  number of original samples contained in the merged cluster].

    # Calculate the number of original samples contained in each cluster.
    counts = np.zeros(model.children_.shape[0])
    n_samples = len(model.labels_)

    for i, merge in enumerate(model.children_):
        current_count = 0

        for child_idx in merge:
            if child_idx < n_samples:
                # The child is an original sample (leaf node).
                current_count += 1
            else:
                # The child is a previously formed cluster.
                # Retrieve the number of original samples it contains.
                current_count += counts[child_idx - n_samples]

        counts[i] = current_count

    # Combine the clustering hierarchy, merge distances, and cluster sizes
    # into the linkage matrix required by SciPy.
    linkage_matrix = np.column_stack(
        [model.children_, model.distances_, counts]
    ).astype(float)

    # Use sample indices as default labels if no custom labels are provided.
    kwargs.setdefault(
        "labels",
        [shownode.get(i, i) for i in range(n_samples)],
    )

    # Plot the dendrogram using the constructed linkage matrix.
    dendrogram(linkage_matrix, **kwargs)