from mean_pairwise_difference import mean_pairwise_diff
from spearman_rank_coeffecients import spearman_rank_calc
from dendrogram import plot_dendrogram
from sklearn.cluster import AgglomerativeClustering
from matplotlib import pyplot as plt
from itertools import combinations
import pandas as pd



df = pd.read_csv("src/data/PowerMeasurement2025.csv", parse_dates=["timestamp"])
d_matrix = mean_pairwise_diff(df).distance_matrix_calc()


clustering = AgglomerativeClustering(
                        n_clusters=None,
                        distance_threshold=35,
                        metric="precomputed",
                        linkage="average",
                        )

groups = clustering.fit(d_matrix)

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

groups_dict = {}

for i, group in enumerate(groups.labels_):
    if int(group) not in groups_dict.keys():
        groups_dict[int(group)] = [i]
    else:
        groups_dict[int(group)].append(i)


print(groups_dict)


spearman_matrix = spearman_rank_calc(df).spearman_matrix_calc()




#print(spearman_matrix)






#plt.title("Hierarchical Clustering Dendrogram")
# plot the top three levels of the dendrogram
#plot_dendrogram(groups, truncate_mode="level", p=4)
#plt.xlabel("Number of points in node (or index of point if no parenthesis).")
#plt.show()





