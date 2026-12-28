"""1500 satırlık, beş ruh hâli grubu etrafında kümelenen çevrimdışı demo verisi üretir."""

from pathlib import Path
import numpy as np
import pandas as pd

from config import DATA_DIR, FEATURE_COLUMNS, RANDOM_STATE

PROFILES = [
    {
        "mood": "Enerjik ve neşeli",
        "means": dict(danceability=0.80, energy=0.86, valence=0.80, tempo=124, acousticness=0.08,
                      instrumentalness=0.05, speechiness=0.08, liveness=0.12, loudness=-5.5),
        "stds": dict(danceability=0.07, energy=0.06, valence=0.08, tempo=11, acousticness=0.05,
                     instrumentalness=0.05, speechiness=0.04, liveness=0.05, loudness=1.8),
    },
    {
        "mood": "Sakin ve akustik",
        "means": dict(danceability=0.42, energy=0.24, valence=0.52, tempo=82, acousticness=0.84,
                      instrumentalness=0.24, speechiness=0.04, liveness=0.10, loudness=-16.0),
        "stds": dict(danceability=0.09, energy=0.06, valence=0.09, tempo=9, acousticness=0.09,
                     instrumentalness=0.14, speechiness=0.03, liveness=0.05, loudness=2.2),
    },
    {
        "mood": "Karanlık ve yoğun",
        "means": dict(danceability=0.50, energy=0.92, valence=0.18, tempo=142, acousticness=0.04,
                      instrumentalness=0.10, speechiness=0.10, liveness=0.18, loudness=-4.0),
        "stds": dict(danceability=0.08, energy=0.05, valence=0.07, tempo=12, acousticness=0.03,
                     instrumentalness=0.08, speechiness=0.05, liveness=0.06, loudness=1.5),
    },
    {
        "mood": "Melankolik ve yavaş",
        "means": dict(danceability=0.34, energy=0.32, valence=0.22, tempo=72, acousticness=0.56,
                      instrumentalness=0.34, speechiness=0.06, liveness=0.09, loudness=-14.0),
        "stds": dict(danceability=0.08, energy=0.07, valence=0.08, tempo=8, acousticness=0.12,
                     instrumentalness=0.16, speechiness=0.04, liveness=0.05, loudness=2.0),
    },
    {
        "mood": "Ritimli ve elektronik",
        "means": dict(danceability=0.88, energy=0.70, valence=0.62, tempo=118, acousticness=0.05,
                      instrumentalness=0.46, speechiness=0.09, liveness=0.14, loudness=-7.0),
        "stds": dict(danceability=0.06, energy=0.08, valence=0.09, tempo=10, acousticness=0.04,
                     instrumentalness=0.15, speechiness=0.05, liveness=0.05, loudness=2.0),
    },
]

BOUNDS = {
    "danceability": (0.0, 1.0),
    "energy": (0.0, 1.0),
    "valence": (0.0, 1.0),
    "tempo": (55.0, 200.0),
    "acousticness": (0.0, 1.0),
    "instrumentalness": (0.0, 1.0),
    "speechiness": (0.0, 1.0),
    "liveness": (0.0, 1.0),
    "loudness": (-35.0, 0.0),
}

ARTISTS = [
    "Ayla & The Waves", "Gece Yolcuları", "Neon Kız", "Kuzey Rüzgârı", "Mavi Frekans",
    "Eski Plak", "Sokak Işıkları", "Luna Park", "Yıldız Tozu", "Puslu Liman",
    "Kayıp Frekans", "Sessiz Sahil", "Ayna Şehir", "Gümüş Tel", "Güneş Batımı",
]

GENRES = ["pop", "indie", "electronic", "rock", "acoustic", "hip hop", "ambient", "jazz"]


def generate_demo_data(n_rows: int = 1500, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Beş farklı özellik profili etrafında yapay şarkı verisi üretir."""
    rng = np.random.default_rng(random_state)
    groups = []
    n_profiles = len(PROFILES)
    base_per_group = n_rows // n_profiles

    for group_idx, profile in enumerate(PROFILES):
        count = base_per_group + (1 if group_idx < n_rows % n_profiles else 0)
        columns = []
        for feature in FEATURE_COLUMNS:
            values = rng.normal(profile["means"][feature], profile["stds"][feature], count)
            lo, hi = BOUNDS[feature]
            columns.append(np.clip(values, lo, hi))
        groups.append(np.column_stack(columns))

    data = np.vstack(groups)
    df = pd.DataFrame(data, columns=FEATURE_COLUMNS)

    outliers = max(1, int(n_rows * 0.02))
    outlier_idx = rng.choice(n_rows, size=min(outliers, n_rows - 1), replace=False)
    for feature in FEATURE_COLUMNS:
        lo, hi = BOUNDS[feature]
        jitter = rng.uniform(lo, hi, len(outlier_idx))
        df.loc[outlier_idx, feature] = 0.65 * df.loc[outlier_idx, feature] + 0.35 * jitter

    for col in FEATURE_COLUMNS:
        df[col] = df[col].round(3 if col != "tempo" else 1)

    df.insert(0, "artists", rng.choice(ARTISTS, size=n_rows))
    df.insert(0, "track_name", [f"Şarkı {i + 1}" for i in range(n_rows)])
    df["track_genre"] = rng.choice(GENRES, size=n_rows)
    return df


def main() -> None:
    """Demo verisini data/tracks_demo.csv olarak yazar."""
    path = Path(DATA_DIR) / "tracks_demo.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_demo_data()
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"{len(df)} satırlık demo veri yazıldı: {path}")


if __name__ == "__main__":
    main()
