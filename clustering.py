"""K-means, Hierarchical, DBSCAN ve GMM kümeleme algoritmaları ile yardımcı analizler."""

from typing import Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
import streamlit as st

from config import MAX_HIERARCHICAL_ROWS, MAX_SILHOUETTE_ROWS, RANDOM_STATE


def _subsample_indices(n_rows: int, max_rows: int, seed: int = RANDOM_STATE) -> np.ndarray:
    """Belirlenen satır sayısı için deterministik rastgele indeks seçer."""
    if n_rows <= max_rows:
        return np.arange(n_rows)
    return np.sort(np.random.default_rng(seed).choice(n_rows, size=max_rows, replace=False))


def run_kmeans(X: np.ndarray, k: int, seed: int = RANDOM_STATE) -> dict:
    """K-means ile katı kümeleme yapar ve merkezleri döndürür."""
    k = max(2, min(int(k), len(X)))
    model = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = model.fit_predict(X)
    return {
        "labels": labels.astype(int),
        "centers": model.cluster_centers_,
        "probabilities": None,
        "n_clusters": int(len(np.unique(labels))),
        "noise_count": 0,
        "note": "",
    }


def run_hierarchical(
    X: np.ndarray,
    n_clusters: int,
    linkage: str = "ward",
    max_rows: int = MAX_HIERARCHICAL_ROWS,
    seed: int = RANDOM_STATE,
) -> dict:
    """Hierarchical kümelemeyi en fazla max_rows üzerinde çalıştırır, kalanları en yakın merkeze atar."""
    n_clusters = max(2, min(int(n_clusters), min(len(X), max_rows)))
    idx = _subsample_indices(len(X), min(max_rows, len(X)), seed)
    subset = X[idx]
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    sub_labels = model.fit_predict(subset)

    centers = np.array([subset[sub_labels == c].mean(axis=0) for c in range(n_clusters)])
    labels = np.full(len(X), -1, dtype=int)
    labels[idx] = sub_labels

    outside = np.setdiff1d(np.arange(len(X)), idx)
    if len(outside):
        distances = np.linalg.norm(X[outside][:, None, :] - centers[None, :, :], axis=2)
        labels[outside] = np.argmin(distances, axis=1)

    note = (
        f"Hierarchical kümeleme en fazla {max_rows} kayıt üzerinde hesaplandı; "
        f"kalan {len(outside)} kayıt en yakın küme merkezine atandı."
        if len(outside)
        else ""
    )
    return {
        "labels": labels,
        "centers": centers,
        "probabilities": None,
        "n_clusters": int(len(np.unique(labels))),
        "noise_count": 0,
        "note": note,
    }


def suggest_dbscan_params(X: np.ndarray, min_samples: int = 8) -> dict:
    """Ölçeklenmiş veride k-uzaklık eğrisinin %90 yüzdelik değerinden eps önerir."""
    min_samples = max(2, min(int(min_samples), len(X)))
    neighbors = NearestNeighbors(n_neighbors=min_samples)
    neighbors.fit(X)
    distances = neighbors.kneighbors(X, return_distance=True)[0]
    kth_distance = np.sort(distances[:, -1])
    eps = float(np.percentile(kth_distance, 90))
    eps = max(0.05, eps)
    return {
        "eps": round(eps, 3),
        "min_samples": min_samples,
        "method": "k-uzaklık yüzdelik %90",
    }


def run_dbscan(X: np.ndarray, eps: float = 1.2, min_samples: int = 8) -> dict:
    """Yoğunluk tabanlı DBSCAN kümelemesi yapar; gürültü -1 ile işaretlenir."""
    model = DBSCAN(eps=float(eps), min_samples=int(min_samples))
    labels = model.fit_predict(X).astype(int)
    unique = sorted(c for c in np.unique(labels) if c >= 0)
    centers = np.array([X[labels == c].mean(axis=0) for c in unique]) if unique else None
    return {
        "labels": labels,
        "centers": centers,
        "probabilities": None,
        "n_clusters": len(unique),
        "noise_count": int(np.sum(labels == -1)),
        "note": "",
    }


def run_gmm(
    X: np.ndarray,
    n_components: int,
    covariance_type: str = "full",
    seed: int = RANDOM_STATE,
) -> dict:
    """Gauss karışım modeliyle yumuşak (olasılıksal) kümeleme yapar."""
    n_components = max(2, min(int(n_components), len(X)))
    model = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=seed,
        n_init=3,
        reg_covar=1e-5,
    )
    labels = model.fit_predict(X).astype(int)
    probs = model.predict_proba(X)
    centers = model.means_
    return {
        "labels": labels,
        "centers": centers,
        "probabilities": probs,
        "n_clusters": int(len(np.unique(labels))),
        "noise_count": 0,
        "note": "",
    }


def run_algorithm(algorithm: str, X: np.ndarray, params: dict, max_hier_rows: int = MAX_HIERARCHICAL_ROWS) -> dict:
    """Seçilen algoritmayı verilen parametrelerle çalıştırır."""
    if algorithm == "K-means":
        return run_kmeans(X, params.get("k", 5))
    if algorithm == "Hierarchical":
        return run_hierarchical(
            X,
            params.get("n_clusters", 5),
            params.get("linkage", "ward"),
            max_rows=max_hier_rows,
        )
    if algorithm == "DBSCAN":
        return run_dbscan(X, params.get("eps", 1.2), params.get("min_samples", 8))
    if algorithm == "GMM":
        return run_gmm(X, params.get("n_components", 5), params.get("covariance_type", "full"))
    raise ValueError(f"Bilinmeyen algoritma: {algorithm}")


def compute_silhouette(X: np.ndarray, labels: np.ndarray, max_rows: int = MAX_SILHOUETTE_ROWS) -> Tuple[Optional[float], str]:
    """Gürültüyü hariç tutarak silhouette skorunu hesaplar; yetersiz küme de açıklar."""
    valid = labels >= 0
    clean_labels = labels[valid]
    clean_X = X[valid]
    n_clusters = len(np.unique(clean_labels))
    if n_clusters < 2:
        return None, "Silhouette için en az 2 küme gerekir."
    if len(clean_X) > max_rows:
        idx = _subsample_indices(len(clean_X), max_rows)
        clean_X, clean_labels = clean_X[idx], clean_labels[idx]
    _, counts = np.unique(clean_labels, return_counts=True)
    if counts.min() < 2:
        return None, "Kümelerden birinde yalnızca 1 örnek var; silhouette hesaplanamaz."
    try:
        score = float(silhouette_score(clean_X, clean_labels))
    except ValueError as exc:
        return None, f"Silhouette hesaplanamadı: {exc}"
    return score, ""


@st.cache_data(show_spinner=False)
def cached_silhouette(X: np.ndarray, labels: np.ndarray, max_rows: int = MAX_SILHOUETTE_ROWS) -> Tuple[Optional[float], str]:
    """Silhouette skorunu veri ve etiket imzasına göre önbellekler (tekrar hesaplamayı önler)."""
    return compute_silhouette(X, labels, max_rows=max_rows)


def silhouette_for_k(X: np.ndarray, algorithm: str, k: int) -> Optional[float]:
    """K = 2..10 için seçilen algoritmanın silhouette skorunu döndürür."""
    params = {"k": k, "n_clusters": k, "n_components": k}
    result = run_algorithm(algorithm, X, params)
    score, _ = compute_silhouette(X, result["labels"])
    return score


def suggest_mood_names(labels: np.ndarray, df: pd.DataFrame, features: list,
                       feature_labels: Optional[dict] = None) -> dict:
    """Küme ortalamalarına göre otomatik Türkçe küme/ruh hâli adları önerir."""
    names = {}
    used = set()
    labels_map = feature_labels or {}
    has_core = all(col in df.columns for col in ["energy", "valence", "acousticness"])
    core_scales = {}
    if has_core:
        for col in ("energy", "valence", "acousticness"):
            maximum = pd.to_numeric(df[col], errors="coerce").max()
            core_scales[col] = 100.0 if pd.notna(maximum) and maximum > 1.5 else 1.0

    for cluster in sorted(set(int(c) for c in labels)):
        if cluster < 0:
            names[cluster] = "Gürültü (aykırı)"
            continue
        group = df.iloc[np.where(labels == cluster)[0]]
        if has_core:
            energy = float(group["energy"].mean()) / core_scales["energy"]
            valence = float(group["valence"].mean()) / core_scales["valence"]
            acoustic = float(group["acousticness"].mean()) / core_scales["acousticness"]
            if energy >= 0.70 and valence >= 0.65:
                base = "Enerjik ve neşeli"
            elif energy >= 0.70 and valence < 0.35:
                base = "Karanlık ve yoğun"
            elif energy >= 0.70:
                base = "Güçlü ve ritmik"
            elif energy < 0.40 and acoustic >= 0.65:
                base = "Sakin ve akustik"
            elif energy < 0.40 and acoustic >= 0.40:
                base = "Yumuşak ve akustik"
            elif energy < 0.40 and valence < 0.35:
                base = "Melankolik ve yavaş"
            elif energy < 0.40 and valence >= 0.55:
                base = "Huzurlu ve hafif"
            elif energy < 0.40:
                base = "Sakin ve dingin"
            elif valence >= 0.60:
                base = "Neşeli ve parlak"
            elif valence < 0.40:
                base = "Duygusal ve koyu"
            else:
                base = "Dengeli ve orta tempolu"
        else:
            means = group[features].mean()
            overall = df[features].mean()
            spread = df[features].std().replace(0, 1)
            z = (means - overall) / spread
            top = z.sort_values(ascending=False).head(2).index.tolist()
            if top:
                parts = [f"Yüksek {labels_map.get(c, c)}" if z[c] > 0.3 else f"Düşük {labels_map.get(c, c)}" for c in top]
                base = " · ".join(parts)
            else:
                base = f"Küme {cluster + 1}"

        name = base
        if name in used and "tempo" in group.columns:
            bpm = int(round(float(group["tempo"].mean()) / 5.0) * 5)
            name = f"{base} · ~{bpm} BPM"
        suffix = 2
        while name in used:
            name = f"{base} ({suffix})"
            suffix += 1
        used.add(name)
        names[cluster] = name
    return names


def nearest_tracks(
    df: pd.DataFrame,
    X_scaled: np.ndarray,
    row_idx: int,
    n: int = 5,
    item_name: str = "Kayıt",
    group_name: str = "Grup",
) -> pd.DataFrame:
    """Ölçeklenmiş özellik uzayında öklid uzaklığına göre en yakın kayıtları bulur."""
    distances = np.linalg.norm(X_scaled - X_scaled[row_idx], axis=1)
    order = np.argsort(distances)
    order = [i for i in order if i != row_idx][:n]
    result = df.iloc[order][["track_name", "artists"]].copy()
    result = result.rename(columns={"track_name": item_name, "artists": group_name})
    result.insert(0, "uzaklık", np.round(distances[order], 3))
    return result.reset_index(drop=True)


def outlier_tracks(
    df: pd.DataFrame,
    X_scaled: np.ndarray,
    labels: np.ndarray,
    centers: Optional[np.ndarray],
    algorithm: str,
    n: int = 10,
    item_name: str = "Kayıt",
    group_name: str = "Grup",
) -> Tuple[pd.DataFrame, str]:
    """Küme merkezine en uzak kayıtları veya DBSCAN gürültülerini listeler."""
    columns = [item_name, group_name, "küme", "uzaklık"]
    if algorithm == "DBSCAN":
        noise_mask = labels == -1
        if not noise_mask.any():
            return pd.DataFrame(columns=columns), \
                "DBSCAN bu parametrelerde gürültülü kayıt bulamadı. eps değerini küçültmeyi deneyin."
        subset = df.loc[noise_mask, ["track_name", "artists"]].copy()
        subset = subset.rename(columns={"track_name": item_name, "artists": group_name})
        if centers is not None and len(centers):
            dist = np.linalg.norm(X_scaled[noise_mask][:, None, :] - centers[None, :, :], axis=2).min(axis=1)
        else:
            dist = np.linalg.norm(X_scaled[noise_mask] - X_scaled.mean(axis=0), axis=1)
        subset.insert(2, "küme", "Gürültü")
        subset.insert(3, "uzaklık", np.round(dist, 3))
        subset = subset.sort_values("uzaklık", ascending=False).head(n)
        return subset, "DBSCAN gürültüyü doğrudan aykırı değer olarak ayırır."

    if centers is None or len(centers) == 0:
        return pd.DataFrame(columns=columns), \
            "Küme merkezi hesaplanamadı."

    valid = labels >= 0
    unique = sorted(set(int(c) for c in labels[valid]))
    center_map = {c: X_scaled[labels == c].mean(axis=0) for c in unique}
    dist = np.array([
        np.linalg.norm(X_scaled[i] - center_map[c]) if c in center_map else 0.0
        for i, c in enumerate(labels)
    ])
    dist[~valid] = -1
    order = np.argsort(dist)[::-1][:n]
    result = df.iloc[order][["track_name", "artists"]].copy()
    result = result.rename(columns={"track_name": item_name, "artists": group_name})
    result.insert(2, "küme", labels[order])
    result.insert(3, "uzaklık", np.round(dist[order], 3))
    return result, "Her kaydın kendi küme merkezine uzaklığına göre en sıra dışı kayıtlar listelenir."


def cluster_profiles(df: pd.DataFrame, labels: np.ndarray, features: list) -> pd.DataFrame:
    """Kümelerin min-max normalize edilmiş ortalama özellik profilini döndürür."""
    valid = labels >= 0
    work = df.loc[valid, features].copy()
    lo, hi = work.min(), work.max()
    span = (hi - lo).replace(0, 1)
    norm = (work - lo) / span
    norm["küme"] = labels[valid]
    return norm.groupby("küme").mean().reset_index()
