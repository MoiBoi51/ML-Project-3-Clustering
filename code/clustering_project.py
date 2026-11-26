import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                     
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score)
from sklearn.neighbors import NearestNeighbors
from hdbscan.validity import validity_index  # DBCV

warnings.filterwarnings("ignore")
SEED = 0

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
# (dataset number, file name in the data directory)
DATASETS = [
    (1, "Dataset_1__1_.csv"),
    (2, "Dataset_2__1_.csv"),
    (3, "Dataset_3.csv"),
    (4, "Dataset_4.csv"),
    (5, "Dataset_5.csv"),
    (6, "Dataset_6.csv"),
    (7, "Dataset_7.csv"),
]
MAX_NOISE_FRAC = 0.10        # DBSCAN selection rule: at most 10 % noise
K_RANGE = range(2, 9)        # k-means candidate k values for selection
K_OVERRIDE = {3: 2, 4: 2}
PALETTE = plt.get_cmap("tab10")
NOISE_COLOR = "0.65"


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def load(path):
    """Read a header-less csv of coordinates into an (n, d) float array."""
    return pd.read_csv(path, header=None).values.astype(float)


def axis_names(d):
    return ["x", "y", "z"][:d]


def scores(X, labels):
    """
    Internal goodness measures for one labelling.
    Points labelled -1 (DBSCAN noise) are EXCLUDED from silhouette,
    Davies-Bouldin and Calinski-Harabasz (they need proper clusters) and are
    reported separately as noise_frac.  DBCV handles noise natively.
    Returns NaN where a measure is undefined (e.g. only one cluster).
    """
    labels = np.asarray(labels)
    mask = labels != -1
    k = len(set(labels[mask]))
    out = dict(n_clusters=k, noise_frac=float(1 - mask.mean()),
               silhouette=np.nan, davies_bouldin=np.nan,
               calinski_harabasz=np.nan, dbcv=np.nan)
    if k >= 2:
        Xm, lm = X[mask], labels[mask]
        out["silhouette"] = silhouette_score(Xm, lm)
        out["davies_bouldin"] = davies_bouldin_score(Xm, lm)
        out["calinski_harabasz"] = calinski_harabasz_score(Xm, lm)
        try:
            out["dbcv"] = validity_index(X, labels)
        except Exception:
            pass
    return out


def save_clusters(X, labels, folder):
    """One csv per cluster (cluster_0.csv, ...) and noise.csv if any noise."""
    os.makedirs(folder, exist_ok=True)
    cols = axis_names(X.shape[1])
    for c in sorted(set(labels) - {-1}):
        pd.DataFrame(X[labels == c], columns=cols).to_csv(
            os.path.join(folder, f"cluster_{c}.csv"), index=False)
    if (labels == -1).any():
        pd.DataFrame(X[labels == -1], columns=cols).to_csv(
            os.path.join(folder, "noise.csv"), index=False)


def scatter(ax, X, labels, title):
    """2-D or 3-D scatter coloured by label; noise (-1) in grey with x marks."""
    d = X.shape[1]
    for c in sorted(set(labels)):
        m = labels == c
        col = NOISE_COLOR if c == -1 else PALETTE(c % 10)
        lab = "noise" if c == -1 else f"cluster {c}"
        mk = "x" if c == -1 else "o"
        if d == 2:
            ax.scatter(X[m, 0], X[m, 1], s=9, c=[col], marker=mk, label=lab)
        else:
            ax.scatter(X[m, 0], X[m, 1], X[m, 2], s=9, c=[col], marker=mk, label=lab)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    if d == 3:
        ax.set_zlabel("z")
    ax.legend(fontsize=6, loc="best")


def new_axes(fig, pos, d):
    return fig.add_subplot(*pos, projection="3d") if d == 3 else fig.add_subplot(*pos)


# ----------------------------------------------------------------------
# DBSCAN: parameter selection + final fit
# ----------------------------------------------------------------------
def kdist(X, mp):
    """Sorted distance of every point to its minPts-th nearest neighbour
    (the point itself counts as the 1st, matching sklearn's min_samples)."""
    return np.sort(NearestNeighbors(n_neighbors=mp).fit(X).kneighbors(X)[0][:, -1])


def select_dbscan(X):
    """
    Label-free grid search.  
    """
    d = X.shape[1]
    rows = []
    for mp in [2 * d, 2 * d + 2, 2 * d + 4, 2 * d + 8, 2 * d + 12, 2 * d + 16]:
        kd = kdist(X, mp)
        for eps in np.unique(np.round(np.quantile(kd, np.linspace(.2, .99, 45)), 4)):
            lab = DBSCAN(eps=eps, min_samples=mp).fit_predict(X)
            k = len(set(lab) - {-1})
            nf = float((lab == -1).mean())
            if k < 2 or nf > MAX_NOISE_FRAC:
                continue
            try:
                dv = validity_index(X, lab)
            except Exception:
                continue
            rows.append(dict(minPts=mp, eps=float(eps), clusters=k, noise_frac=nf, dbcv=dv))
    grid = pd.DataFrame(rows).sort_values("dbcv", ascending=False).reset_index(drop=True)
    return grid.iloc[0].to_dict(), grid


# ----------------------------------------------------------------------
# Main per-dataset routine
# ----------------------------------------------------------------------
def process(num, fname, data_dir, out_dir, fig_dir):
    X = load(os.path.join(data_dir, fname))
    n, d = X.shape
    ds_out = os.path.join(out_dir, f"dataset_{num}")
    records = []
    print(f"\n=== Dataset {num}: n={n}, d={d} ===")

    # ---------- exploratory plot ----------
    fig = plt.figure(figsize=(5, 4.5))
    ax = new_axes(fig, (1, 1, 1), d)
    if d == 2:
        ax.scatter(X[:, 0], X[:, 1], s=8)
    else:
        ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=8)
    ax.set_title(f"Dataset {num}: raw data (n={n})", fontsize=9)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    if d == 3:
        ax.set_zlabel("z")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, f"d{num}_raw.png"), dpi=110)
    plt.close(fig)

    # ---------- DBSCAN ----------
    best, grid = select_dbscan(X)
    eps, mp = best["eps"], int(best["minPts"])
    labels = DBSCAN(eps=eps, min_samples=mp).fit_predict(X)
    save_clusters(X, labels, os.path.join(ds_out, "dbscan"))
    grid.head(10).to_csv(os.path.join(ds_out, "dbscan_top10_param_grid.csv"), index=False)
    s = scores(X, labels)
    records.append(dict(dataset=num, method="DBSCAN", setting=f"eps={eps:.3f}, minPts={mp}", **s))
    print(f"DBSCAN eps={eps:.3f} minPts={mp}: {s['n_clusters']} clusters, "
          f"noise={s['noise_frac']:.1%}, DBCV={s['dbcv']:.3f}, sil={s['silhouette']:.3f}")

    # k-distance plot with chosen eps
    kd = kdist(X, mp)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].plot(kd); axs[0].axhline(eps, color="r", ls="--", label=f"chosen eps={eps:.3f}")
    axs[0].set_xlabel("points sorted by distance"); axs[0].set_ylabel(f"distance to {mp}-th neighbour")
    axs[0].set_title(f"Dataset {num}: k-distance plot (minPts={mp})", fontsize=9); axs[0].legend()
    # DBCV vs eps for the chosen minPts (from the constrained grid)
    g = grid[grid.minPts == mp].sort_values("eps")
    axs[1].plot(g.eps, g.dbcv, "o-", ms=3); axs[1].axvline(eps, color="r", ls="--")
    axs[1].set_xlabel("eps"); axs[1].set_ylabel("DBCV")
    axs[1].set_title("DBCV vs eps (runs with >=2 clusters, <=10% noise)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, f"d{num}_dbscan_params.png"), dpi=110)
    plt.close(fig)

    fig = plt.figure(figsize=(5.5, 4.8))
    ax = new_axes(fig, (1, 1, 1), d)
    scatter(ax, X, labels, f"Dataset {num}: DBSCAN eps={eps:.3f}, minPts={mp}\n"
                            f"{s['n_clusters']} clusters, {s['noise_frac']:.1%} noise")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, f"d{num}_dbscan.png"), dpi=110)
    plt.close(fig)

    # ---------- k-means ----------
    sil_by_k, inertia_by_k = {}, {}
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
        sil_by_k[k] = silhouette_score(X, km.labels_)
        inertia_by_k[k] = km.inertia_
    k_sil = max(sil_by_k, key=sil_by_k.get)       # silhouette-optimal k
    k_best = K_OVERRIDE.get(num, k_sil)            # k actually used as "k"
    print(f"k-means silhouette by k: { {k: round(v, 3) for k, v in sil_by_k.items()} } -> silhouette k={k_sil}, used k={k_best}")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    axs[0].plot(list(K_RANGE), [inertia_by_k[k] for k in K_RANGE], "o-")
    axs[0].set_xlabel("k"); axs[0].set_ylabel("inertia (WCSS)"); axs[0].set_title(f"Dataset {num}: elbow plot", fontsize=9)
    axs[1].plot(list(K_RANGE), [sil_by_k[k] for k in K_RANGE], "o-")
    axs[1].axvline(k_sil, color="r", ls="--", label=f"silhouette-optimal k={k_sil}")
    if k_best != k_sil:
        axs[1].axvline(k_best, color="g", ls=":", label=f"k used={k_best} (visual)")
    axs[1].set_xlabel("k"); axs[1].set_ylabel("silhouette"); axs[1].set_title("silhouette vs k", fontsize=9)
    axs[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, f"d{num}_kmeans_k_selection.png"), dpi=110)
    plt.close(fig)

    ks = [k for k in (k_best - 1, k_best, k_best + 1) if k >= 1]
    if k_sil not in ks:
        ks.append(k_sil)                           # extra run: silhouette-optimal k
    fig = plt.figure(figsize=(5 * len(ks), 4.6))
    for j, k in enumerate(ks, 1):
        lab = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(X)
        save_clusters(X, lab, os.path.join(ds_out, f"kmeans_k{k}"))
        s = scores(X, lab)
        tag = ("k-1" if k == k_best - 1 else "k+1" if k == k_best + 1 else
               "k (chosen)" if k == k_best else "silhouette-optimal k")
        records.append(dict(dataset=num, method=f"k-means ({tag})", setting=f"k={k}", **s))
        ax = new_axes(fig, (1, len(ks), j), d)
        ttl = f"Dataset {num}: k-means k={k} ({tag})"
        if k >= 2:
            ttl += f"\nsil={s['silhouette']:.2f}  DBCV={s['dbcv']:.2f}"
        scatter(ax, X, lab, ttl)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, f"d{num}_kmeans.png"), dpi=110)
    plt.close(fig)
    return records


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "output"
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    records = []
    for num, fname in DATASETS:
        records += process(num, fname, data_dir, out_dir, fig_dir)
    summary = pd.DataFrame(records)
    summary.to_csv(os.path.join(out_dir, "results_summary.csv"), index=False)
    print("\n", summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
