"""Veri okuma, sütun eşleme, temizleme, ölçekleme ve PCA işlemleri."""

from typing import Optional, Tuple
import unicodedata
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import streamlit as st

from config import (
    COLUMN_ALIASES,
    DATA_DIR,
    DEMO_CSV,
    FEATURE_COLUMNS,
    MAX_MAIN_ROWS,
    RANDOM_STATE,
    SAMPLE_CSV,
    TRACKS_CSV,
)
from make_demo_data import generate_demo_data


def _key(value: str) -> str:
    """Sütun adını karşılaştırma için sadeleştirir."""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.casefold().strip().replace(" ", "_").replace("-", "_")


ALIAS_LOOKUP = {_key(alias): canonical for canonical, aliases in COLUMN_ALIASES.items() for alias in aliases}


def map_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Bilinen sütun adı varyantlarını standart adlara eşler."""
    renamed = {}
    for col in df.columns:
        canonical = ALIAS_LOOKUP.get(_key(col))
        if canonical and canonical not in renamed.values():
            renamed[col] = canonical
    return df.rename(columns=renamed), renamed


def load_default_data() -> Tuple[pd.DataFrame, str, bool]:
    """Öncelik sırasına göre tracks.csv, tracks_sample.csv veya demo verisini yükler."""
    for path, label in [(TRACKS_CSV, "data/tracks.csv"), (SAMPLE_CSV, "data/tracks_sample.csv")]:
        if path.exists():
            df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
            df, _ = map_columns(df)
            return df, label, False
    if DEMO_CSV.exists():
        df = pd.read_csv(DEMO_CSV, encoding="utf-8-sig")
        df, _ = map_columns(df)
        return df, "Demo verisi (data/tracks_demo.csv)", True

    df = generate_demo_data()
    return df, "Demo verisi (otomatik üretildi)", True


def prepare_uploaded_data(
    raw_df: pd.DataFrame,
    feature_cols: list,
    name_col: Optional[str] = None,
    artist_col: Optional[str] = None,
) -> pd.DataFrame:
    """Kullanıcının yüklediği CSV'yi seçilen sütunlarla standart formata getirir."""
    df = pd.DataFrame(index=raw_df.index)
    if name_col and name_col in raw_df.columns:
        df["track_name"] = raw_df[name_col].astype(str)
    else:
        df["track_name"] = [f"Satır {i + 1}" for i in range(len(raw_df))]
    if artist_col and artist_col in raw_df.columns:
        df["artists"] = raw_df[artist_col].astype(str)
    else:
        df["artists"] = "Bilinmiyor"
    for col in feature_cols:
        df[col] = pd.to_numeric(raw_df[col], errors="coerce")
    if "energy" in raw_df.columns:
        df["energy"] = pd.to_numeric(raw_df["energy"], errors="coerce")
    if "valence" in raw_df.columns:
        df["valence"] = pd.to_numeric(raw_df["valence"], errors="coerce")
    if "danceability" in raw_df.columns:
        df["danceability"] = pd.to_numeric(raw_df["danceability"], errors="coerce")
    if "acousticness" in raw_df.columns:
        df["acousticness"] = pd.to_numeric(raw_df["acousticness"], errors="coerce")
    return df


def numeric_feature_options(df: pd.DataFrame) -> list:
    """Yüklenen veride kümeleme için uygun sayısal sütunları döndürür."""
    return [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 1]


def clean_data(df: pd.DataFrame, features: list) -> Tuple[pd.DataFrame, int, int]:
    """Eksik değerleri ve yinelenen şarkıları atar; sayısal dönüşüm yapar."""
    work = df.copy()
    for col in features:
        if col not in work.columns:
            work[col] = np.nan
        work[col] = pd.to_numeric(work[col], errors="coerce")

    before = len(work)
    work = work.dropna(subset=list(features))
    missing = before - len(work)

    subset = [c for c in ["track_name", "artists"] + list(features) if c in work.columns]
    work = work.drop_duplicates(subset=subset)
    duplicates = before - missing - len(work)

    if "track_name" not in work.columns:
        work["track_name"] = [f"Şarkı {i + 1}" for i in range(len(work))]
    if "artists" not in work.columns:
        work["artists"] = "Bilinmiyor"
    return work.reset_index(drop=True), missing, duplicates


@st.cache_data(show_spinner=False)
def sample_rows(df: pd.DataFrame, max_rows: int = MAX_MAIN_ROWS, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Hız için veriyi deterministik biçimde örnekler."""
    if len(df) <= max_rows:
        return df.copy()
    return df.sample(n=max_rows, random_state=seed).reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def get_scaler(df: pd.DataFrame, features: tuple) -> StandardScaler:
    """Seçili özellikler için ölçekleyiciyi uyarlar ve önbelleğe alır."""
    scaler = StandardScaler()
    scaler.fit(df[list(features)].to_numpy(dtype=float))
    return scaler


@st.cache_data(show_spinner=False)
def scale_features(df: pd.DataFrame, features: tuple) -> np.ndarray:
    """Seçili özellikleri StandardScaler ile ölçekler."""
    return get_scaler(df, features).transform(df[list(features)].to_numpy(dtype=float))


@st.cache_resource(show_spinner=False)
def fit_pca(X_scaled: np.ndarray, n_components: int = 2) -> PCA:
    """Ölçeklenmiş veriye deterministik PCA modeli uyarlar."""
    n_components = max(1, min(n_components, X_scaled.shape[1], X_scaled.shape[0] - 1))
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    pca.fit(X_scaled)
    return pca


@st.cache_data(show_spinner=False)
def compute_pca(X_scaled: np.ndarray, n_components: int = 2) -> Tuple[np.ndarray, float, np.ndarray]:
    """Ölçeklenmiş veriyi PCA ile boyut indirger ve açıklanan varyansı döndürür."""
    pca = fit_pca(X_scaled, n_components)
    coords = pca.transform(X_scaled)
    return coords, float(pca.explained_variance_ratio_.sum()), pca.explained_variance_ratio_


def available_features(df: pd.DataFrame) -> list:
    """Veride bulunan ve sayısal olan standart özellikleri döndürür."""
    return [col for col in FEATURE_COLUMNS if col in df.columns and pd.api.types.is_numeric_dtype(df[col])]
