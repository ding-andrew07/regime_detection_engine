"""K-means regime clustering, as an importable module.

`clustering_analysis.py` answers "do the state variables cluster?" and draws
three charts, but it is a flat script: everything runs at import, nothing is
returned, and the cluster labels exist only inside that process. It also
obtained its input by dynamically exec'ing `state_variables.py`, which re-ran
the entire pipeline — network calls included — to read one in-memory frame.

So the clustering could be looked at but never *used*: `task_overview.md` METHOD 2
asks for cluster centres as regime prototypes and distance-to-centroid as a
classifier, and neither was reachable.

This module supplies the missing API. It reads the cached z-scores, fits K-means,
caches the labels, and exposes them in the same shape as every other regime
detector so they can enter the horse race in `src/research/detectors.py`.

A caveat carried over from the original analysis and worth repeating: the
silhouette score peaks at K=3 but only at about 0.21, and the margin over K=2 and
K=4 is roughly 0.005. That is a partitioned continuum, not well-separated
regimes. Treat the labels as a coarse filter, not as evidence that discrete
macro regimes exist in this data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

CACHE = Path("cache")


def load_config() -> dict:
    with open("config.yaml", "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_zscores() -> pd.DataFrame:
    """Unwinsorized z-scores, from cache.

    Falls back to the winsorized frame with a warning: the two differ only in
    the +/-3 clip, which touches few observations, so clustering on it is a
    reasonable stand-in if the pipeline has not been re-run since this cache was
    introduced.
    """
    path = CACHE / "df_zscored.pkl"
    if path.exists():
        return joblib.load(path).dropna()
    fallback = CACHE / "df_winsorized.pkl"
    if fallback.exists():
        print("  note: cache/df_zscored.pkl not found; using the winsorized frame. "
              "Re-run `python cli.py state-variables` to generate it.")
        return joblib.load(fallback).dropna()
    raise FileNotFoundError(
        "no state-variable cache found. Run `python cli.py state-variables` first.")


def evaluate_k(
    X: np.ndarray,
    k_min: int = 2,
    k_max: int = 6,
    random_state: int = 42,
    n_init: int = 10,
    max_iter: int = 300,
) -> pd.DataFrame:
    """Inertia and silhouette across a range of K."""
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=random_state,
                    n_init=n_init, max_iter=max_iter).fit(X)
        rows.append({
            "k": k,
            "inertia": float(km.inertia_),
            "silhouette": float(silhouette_score(X, km.labels_)),
        })
    return pd.DataFrame(rows)


def fit_clusters(
    zscores: Optional[pd.DataFrame] = None,
    k: Optional[int] = None,
    random_state: int = 42,
    n_init: int = 10,
    max_iter: int = 300,
    cache_labels: bool = True,
) -> Dict[str, object]:
    """Fit K-means and return labels, centres and the K-selection table.

    `k=None` picks the best silhouette over the configured range, which is what
    the original script did.
    """
    cfg = load_config()
    ca = cfg.get("analysis", {}).get("clustering_analysis", {})
    zscores = load_zscores() if zscores is None else zscores.dropna()
    X = zscores.values.astype(float)

    scores = evaluate_k(X, ca.get("k_min", 2), ca.get("k_max", 6),
                        random_state, n_init, max_iter)
    if k is None:
        k = int(scores.loc[scores["silhouette"].idxmax(), "k"])

    km = KMeans(n_clusters=k, random_state=random_state,
                n_init=n_init, max_iter=max_iter).fit(X)

    # Order clusters by mean volatility so the label numbering is stable across
    # refits rather than an arbitrary permutation.
    centres = pd.DataFrame(km.cluster_centers_, columns=zscores.columns)
    key = "Volatility" if "Volatility" in centres.columns else centres.columns[0]
    order = centres[key].sort_values().index.to_list()
    remap = {old: new for new, old in enumerate(order)}
    labels = pd.Series([remap[l] for l in km.labels_], index=zscores.index,
                       name="cluster")
    centres = centres.loc[order].reset_index(drop=True)

    result = {
        "k": k,
        "labels": labels,
        "centres": centres,
        "scores": scores,
        "silhouette": float(scores.loc[scores["k"] == k, "silhouette"].iloc[0]),
    }

    if cache_labels:
        CACHE.mkdir(parents=True, exist_ok=True)
        joblib.dump({"k": k, "labels": labels, "centres": centres},
                    CACHE / "cluster_labels.pkl", compress=3)
    return result


def distance_to_centres(zscores: pd.DataFrame, centres: pd.DataFrame) -> pd.DataFrame:
    """Euclidean distance from each month to every cluster centre.

    This is what `task_overview.md` METHOD 2 asks for: compare the present month
    against a handful of regime prototypes rather than against every historical
    month individually.
    """
    X = zscores.values.astype(float)
    C = centres.values.astype(float)
    d = np.sqrt(((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2))
    return pd.DataFrame(d, index=zscores.index,
                        columns=[f"cluster_{i}" for i in range(C.shape[0])])


def cluster_transition_score(labels: pd.Series) -> pd.Series:
    """A detector-protocol score: 1 when the cluster assignment changes.

    Lets K-means join the detector horse race on the same footing as the others.
    Deliberately crude — the point is to see how a clustering-based detector
    compares on persistence and recall, not to tune it.
    """
    changed = (labels != labels.shift()).astype(float)
    changed.iloc[0] = 0.0
    return changed.rename("cluster_transition")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 200)

    res = fit_clusters()
    print("K selection (silhouette peaks where the margin is small):\n")
    print(res["scores"].round(4).to_string(index=False))
    print(f"\nSelected K = {res['k']} (silhouette {res['silhouette']:.4f})")
    if res["silhouette"] < 0.3:
        print("  Below 0.3: a partitioned continuum rather than separated regimes.")

    print("\nCluster centres (mean z-score per state variable):\n")
    print(res["centres"].round(3).to_string())

    counts = res["labels"].value_counts().sort_index()
    print("\nMonths per cluster:")
    for c, n in counts.items():
        print(f"  cluster {c}: {n}")

    print(f"\nLabels cached to {CACHE / 'cluster_labels.pkl'} "
          f"({res['labels'].index.min().date()} to {res['labels'].index.max().date()})")
