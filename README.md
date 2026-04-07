# 🔵 ml-clustering-playground

> A hands-on repository exploring clustering algorithms — from the classics to the cutting edge — with practical examples, visualizations, and benchmarks.

---

## Table of Contents

- [Overview](#overview)
- [Algorithms Covered](#algorithms-covered)
  - [K-Means](#k-means)
  - [Hierarchical Clustering](#hierarchical-clustering)
  - [DBSCAN](#dbscan)
  - [BANDIT](#bandit)
  - [PAM (Partitioning Around Medoids)](#pam-partitioning-around-medoids)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Algorithm Comparison](#algorithm-comparison)
- [Datasets Used](#datasets-used)
- [Visualizations](#visualizations)
- [Contributing](#contributing)
- [References](#references)

---

## Overview

This repository is a practical playground for understanding, implementing, and comparing clustering algorithms. Whether you're a student trying to build intuition or a practitioner evaluating which method fits your data, this repo gives you runnable notebooks, clean implementations, and visual output for each algorithm.

Clustering is unsupervised — there are no labels, no ground truth to train on. The algorithms here each take a different philosophical stance on what a "cluster" even is, which is exactly what makes them interesting to compare side by side.

---

## Algorithms Covered

### K-Means

The workhorse of clustering. Simple, fast, and effective on well-separated, spherical clusters.

**How it works:**
1. Initialize `k` centroids (randomly or via K-Means++ seeding)
2. Assign each point to its nearest centroid
3. Recompute centroids as the mean of their assigned points
4. Repeat until convergence

**Strengths:**
- O(nkt) time complexity — scales well
- Easy to interpret and explain
- Works great on globular, similarly-sized clusters

**Weaknesses:**
- Must specify `k` in advance
- Sensitive to outliers (means get pulled)
- Fails on non-convex shapes and clusters of varying density

**Key parameters:** `k`, `init` (random vs K-Means++), `max_iter`, `n_init`

**When to use:** Tabular data, known approximate cluster count, preprocessing for downstream tasks

```python
from sklearn.cluster import KMeans

km = KMeans(n_clusters=4, init='k-means++', n_init=10, random_state=42)
labels = km.fit_predict(X)
```

---

### Hierarchical Clustering

Builds a full tree (dendrogram) of nested clusters. No need to specify `k` upfront — you cut the tree at the level that makes sense.

**Two flavors:**
- **Agglomerative (bottom-up):** Each point starts as its own cluster; clusters are merged iteratively
- **Divisive (top-down):** Start with one big cluster; split recursively

**Linkage strategies:**
- `single` — minimum pairwise distance (chain-like, elongated clusters)
- `complete` — maximum pairwise distance (compact clusters)
- `average` — mean pairwise distance (balanced trade-off)
- `ward` — minimize within-cluster variance (most popular in practice)

**Strengths:**
- No need to specify `k` before fitting
- Produces interpretable dendrograms
- Works with any distance metric

**Weaknesses:**
- O(n² log n) time and O(n²) space — expensive at scale
- Greedy merges are irreversible

```python
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

Z = linkage(X, method='ward')
model = AgglomerativeClustering(n_clusters=4, linkage='ward')
labels = model.fit_predict(X)
```

---

### DBSCAN

Density-Based Spatial Clustering of Applications with Noise. Finds clusters as dense regions separated by low-density gaps — and explicitly labels outliers as noise.

**Core concepts:**
- **Core point:** has at least `min_samples` neighbors within radius `eps`
- **Border point:** within `eps` of a core point, but not itself a core point
- **Noise point:** neither core nor border — labeled `-1`

**Strengths:**
- Discovers clusters of arbitrary shape
- Robust to outliers — they're explicitly identified
- No need to specify `k`

**Weaknesses:**
- Struggles with varying-density clusters
- Sensitive to `eps` and `min_samples` — requires tuning (k-distance plot helps)
- High-dimensional data degrades distance-based density estimates

```python
from sklearn.cluster import DBSCAN

db = DBSCAN(eps=0.5, min_samples=5)
labels = db.fit_predict(X)
n_noise = list(labels).count(-1)
```

---

### BANDIT

A reinforcement learning-inspired approach to clustering that frames cluster assignment as a multi-armed bandit problem. Rather than committing to a fixed model upfront, BANDIT adaptively explores and exploits cluster structures using an explore/exploit trade-off.

**Core idea:**
Each potential cluster is treated as an "arm" in a bandit problem. The algorithm maintains uncertainty estimates over cluster assignments and uses an acquisition strategy (e.g., UCB or Thompson Sampling) to guide which clusters to explore next. This makes it particularly powerful for streaming data and online settings where data arrives incrementally.

**How it works:**
1. Initialize with a prior over cluster memberships
2. For each incoming point, compute an acquisition score for each cluster
3. Assign the point to the cluster with the highest score (balancing closeness and uncertainty)
4. Update posterior estimates after each assignment
5. Optionally spawn new clusters when no existing cluster is a good fit

**Strengths:**
- Natural fit for online/streaming clustering
- Uncertainty-aware — doesn't overcommit to early structure
- Can discover `k` adaptively rather than requiring it upfront
- Handles concept drift in non-stationary distributions

**Weaknesses:**
- More hyperparameters to tune (exploration schedule, prior strength)
- Slower convergence than K-Means on static datasets
- Less mature tooling and library support vs. classical methods

**Key parameters:** `exploration_rate`, `prior_strength`, `max_clusters`, `acquisition` (ucb / thompson)

```python
# Example using a custom BanditClustering implementation (see src/bandit/)
from src.bandit import BanditClustering

model = BanditClustering(
    max_clusters=10,
    acquisition='ucb',
    exploration_rate=0.3,
    prior_strength=1.0
)

for point in data_stream:
    label = model.assign(point)
    model.update(point, label)
```

**When to use:** Streaming data, unknown number of clusters, non-stationary distributions, when you need principled uncertainty estimates over cluster membership

---

### PAM (Partitioning Around Medoids)

A robust alternative to K-Means that uses actual data points (medoids) as cluster centers rather than computed means. This makes PAM highly resistant to outliers and usable with any distance metric.

**Core algorithm:**
1. Randomly select `k` points as initial medoids
2. Assign every non-medoid point to its nearest medoid
3. For each medoid `m` and each non-medoid point `o`, compute the cost of swapping `m` with `o`
4. Perform the swap if it reduces total cost
5. Repeat until no improving swap exists

**Key variants:**

| Variant | Description | Complexity |
|---------|-------------|------------|
| PAM (original) | Exact swaps, O(k(n-k)²) | Slow on large n |
| CLARA | PAM on random samples | More scalable |
| CLARANS | Randomized neighborhood search | Balances speed + quality |
| FastPAM | Optimized swap evaluation (state of the art) | Near K-Means speed |

**Strengths:**
- Medoids are real data points → interpretable cluster representatives
- Works with any dissimilarity measure (not just Euclidean)
- Much more robust to outliers than K-Means
- Produces stable, reproducible results

**Weaknesses:**
- Classical PAM is O(k(n-k)²) per iteration — expensive at scale
- Still requires specifying `k`
- Slower than K-Means even with FastPAM optimizations

```python
# Using scikit-learn-extra
from sklearn_extra.cluster import KMedoids

pam = KMedoids(n_clusters=4, metric='euclidean', method='pam', init='k-medoids++')
labels = pam.fit_predict(X)
medoid_indices = pam.medoid_indices_
medoid_points = X[medoid_indices]
```

**When to use:** Categorical or mixed data, presence of outliers, non-Euclidean distances (e.g., edit distance, DTW), when interpretable cluster centers matter

---

## Repository Structure

```
ml-clustering-playground/
│
├── data/
│   ├── synthetic/              # Generated datasets (blobs, moons, circles, anisotropic)
│   ├── real/                   # UCI datasets (Iris, Wine, Credit Card)
│   └── streaming/              # Simulated data streams for BANDIT
│
├── src/
│   ├── kmeans/
│   │   ├── kmeans.py           # From-scratch implementation
│   │   └── elbow.py            # Elbow method + silhouette scoring
│   ├── hierarchical/
│   │   ├── agglomerative.py
│   │   └── dendrogram_utils.py
│   ├── dbscan/
│   │   ├── dbscan.py
│   │   └── eps_selector.py     # k-distance plot utility
│   ├── bandit/
│   │   ├── bandit_clustering.py
│   │   ├── acquisition.py      # UCB and Thompson Sampling strategies
│   │   └── streaming_demo.py
│   └── pam/
│       ├── pam.py              # Classical PAM implementation
│       ├── fastpam.py          # FastPAM (Schubert & Rousseeuw 2021)
│       └── clara.py            # CLARA for large datasets
│
├── notebooks/
│   ├── 01_kmeans_basics.ipynb
│   ├── 02_hierarchical_clustering.ipynb
│   ├── 03_dbscan_density.ipynb
│   ├── 04_bandit_streaming.ipynb
│   ├── 05_pam_medoids.ipynb
│   └── 06_algorithm_comparison.ipynb  # Side-by-side benchmark
│
├── visualizations/
│   ├── cluster_plots.py        # Scatter plots with cluster coloring
│   ├── decision_boundaries.py  # 2D decision boundary rendering
│   └── metrics_dashboard.py    # Silhouette, Davies-Bouldin, Calinski-Harabasz
│
├── benchmarks/
│   ├── runtime_comparison.py
│   └── quality_comparison.py
│
├── requirements.txt
├── environment.yml
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.9+
- pip or conda

### Installation

```bash
git clone https://github.com/your-username/ml-clustering-playground.git
cd ml-clustering-playground

# Using pip
pip install -r requirements.txt

# Or using conda
conda env create -f environment.yml
conda activate clustering-playground
```

### Key dependencies

```
scikit-learn>=1.3
scikit-learn-extra>=0.3     # For KMedoids / PAM
scipy>=1.11
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
seaborn>=0.12
plotly>=5.15                # Interactive visualizations
jupyter>=1.0
```

### Quick start

```python
from sklearn.datasets import make_blobs
from src.kmeans import run_kmeans
from src.pam import run_pam
from visualizations.cluster_plots import plot_clusters

X, _ = make_blobs(n_samples=500, centers=4, random_state=42)

km_labels = run_kmeans(X, k=4)
pam_labels = run_pam(X, k=4)

plot_clusters(X, km_labels, title="K-Means")
plot_clusters(X, pam_labels, title="PAM")
```

---

## Algorithm Comparison

| | K-Means | Hierarchical | DBSCAN | BANDIT | PAM |
|---|---|---|---|---|---|
| Specify k? | Yes | No (cut dendrogram) | No | No (adaptive) | Yes |
| Cluster shape | Spherical | Any | Arbitrary | Any | Any |
| Outlier handling | Poor | Poor | Excellent | Good | Excellent |
| Scalability | Excellent | Poor | Moderate | Excellent | Moderate |
| Online/streaming | No | No | No | Yes | No |
| Distance metric | Euclidean | Any | Any | Any | Any |
| Interpretability | Medium | High | Medium | Medium | High |
| Complexity | O(nkt) | O(n² log n) | O(n log n)* | O(n) per point | O(k(n-k)²)† |

\* With spatial indexing  
† FastPAM variant approaches O(n) per swap

---

## Datasets Used

**Synthetic:**
- `make_blobs` — well-separated globular clusters (ideal for K-Means)
- `make_moons` — two interleaving crescents (challenges K-Means, suits DBSCAN)
- `make_circles` — concentric rings (non-convex, DBSCAN excels)
- Anisotropic blobs — elongated, rotated clusters

**Real-world:**
- **Iris** (150 samples, 4 features) — classic benchmark
- **Wine** (178 samples, 13 features) — moderate dimensionality
- **Credit Card** (8,950 samples, 17 features) — realistic scale
- **Simulated IoT stream** — non-stationary, for BANDIT demos

---

## Visualizations

Each notebook produces:

- **Scatter plots** colored by cluster assignment
- **Centroids / medoids** marked with ★
- **Dendrograms** for hierarchical clustering
- **k-distance plots** for DBSCAN `eps` selection
- **Silhouette plots** for cluster quality assessment
- **BANDIT exploration curves** — cluster count over time
- **Cost convergence plots** for PAM

---

## Contributing

Contributions welcome! Ideas for new additions:

- Gaussian Mixture Models (GMM / EM)
- Spectral Clustering
- HDBSCAN
- Affinity Propagation
- Mini-Batch K-Means at scale

Please open an issue before submitting a PR for major changes.

---

## References

- MacQueen, J. (1967). *Some methods for classification and analysis of multivariate observations.* Proceedings of the 5th Berkeley Symposium.
- Ester, M. et al. (1996). *A density-based algorithm for discovering clusters in large spatial databases with noise.* KDD-96.
- Kaufman, L. & Rousseeuw, P.J. (1990). *Finding Groups in Data: An Introduction to Cluster Analysis.* Wiley.
- Schubert, E. & Rousseeuw, P.J. (2021). *Fast and eager k-medoids clustering.* Information Systems, 101.
- Lattimore, T. & Szepesvári, C. (2020). *Bandit Algorithms.* Cambridge University Press.
- Scikit-learn documentation: https://scikit-learn.org/stable/modules/clustering.html

---

*Built for learning. Designed to be hacked.*
