"""data/tracks.csv içinden 5000 satırlık yayınlık örnek (tracks_sample.csv) üretir."""

import pandas as pd

from config import MAX_MAIN_ROWS, RANDOM_STATE, SAMPLE_CSV, TRACKS_CSV


def main() -> None:
    """tracks.csv varsa rastgele 5000 satır seçip tracks_sample.csv olarak yazar."""
    if not TRACKS_CSV.exists():
        print("data/tracks.csv bulunamadı. Önce Kaggle veri setini bu konuma koyun, sonra tekrar çalıştırın.")
        return
    df = pd.read_csv(TRACKS_CSV, encoding="utf-8-sig", low_memory=False)
    sample = df.sample(n=min(MAX_MAIN_ROWS, len(df)), random_state=RANDOM_STATE)
    sample.to_csv(SAMPLE_CSV, index=False, encoding="utf-8-sig")
    print(f"{len(sample):,} satırlık örnek yazıldı: {SAMPLE_CSV}")


if __name__ == "__main__":
    main()
