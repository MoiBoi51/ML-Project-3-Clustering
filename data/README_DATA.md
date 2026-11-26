# How the output data is organised

All coordinates are exactly the input points (nothing is modified or scaled).
Each csv has a header row (`x,y` or `x,y,z`). The ORIGINAL input csv files have no header.

```
data/
  results_summary.csv            one row per (dataset, method run) with all goodness measures
  dataset_N/                     N = 1..7  (matches Dataset N.csv)
    dbscan/                      PRIMARY method: DBSCAN with the selected (eps, minPts)
      cluster_0.csv, cluster_1.csv, ...   points of each cluster found
      noise.csv                  points DBSCAN labelled noise (absent if none)
    kmeans_kK/                   BASELINE: k-means with K clusters
      cluster_0.csv, ...         points of each cluster (k-means has no noise)
    dbscan_top10_param_grid.csv  ten best (minPts, eps) settings found by the selection rule
figures/                         all png figures (raw, k-distance/DBCV, k-selection, results)
```

k-means folders present per dataset: k-1, k, k+1 around the chosen k.
Datasets 3 and 4 additionally contain the silhouette-optimal k (k=8 and k=7) for comparison.
A folder `kmeans_k1` is the trivial "everything in one cluster" run required as k-1 when k=2.
Reproduce everything with: `python code/clustering_project.py <folder_with_Dataset_csvs> <out_dir>`
(Python 3, scikit-learn 1.9.1, hdbscan 0.8.44, random_state=0 for k-means.)
