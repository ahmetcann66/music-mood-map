"""VeriAtlas için sabitler, sütun eşlemesi ve tema ayarları."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRACKS_CSV = DATA_DIR / "tracks.csv"
SAMPLE_CSV = DATA_DIR / "tracks_sample.csv"
DEMO_CSV = DATA_DIR / "tracks_demo.csv"

RANDOM_STATE = 42
MAX_MAIN_ROWS = 5000
MAX_HIERARCHICAL_ROWS = 2000
MAX_LAB_ROWS = 3000
MAX_SILHOUETTE_ROWS = 5000
MAX_DENDROGRAM_ROWS = 100

IDENTITY_COLUMNS = ["track_name", "artists"]
OPTIONAL_COLUMNS = ["track_genre"]

FEATURE_COLUMNS = [
    "danceability",
    "energy",
    "valence",
    "tempo",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "liveness",
    "loudness",
]

FEATURE_LABELS = {
    "danceability": "Dans edilebilirlik",
    "energy": "Enerji",
    "valence": "Neşe (Valence)",
    "tempo": "Tempo (BPM)",
    "acousticness": "Akustiklik",
    "instrumentalness": "Enstrümantallik",
    "speechiness": "Konuşma",
    "liveness": "Canlılık",
    "loudness": "Ses şiddeti (dB)",
}

COLUMN_ALIASES = {
    "track_name": ["track_name", "track", "song", "song_name", "name", "title", "şarkı", "şarkı_adı"],
    "artists": ["artists", "artist", "artist_name", "sanatçı", "sanatci"],
    "track_genre": ["track_genre", "genre", "tür", "tur", "kategori"],
    "danceability": ["danceability", "dans", "dans_edilebilirlik"],
    "energy": ["energy", "enerji"],
    "valence": ["valence", "neshe", "neşe", "mutluluk"],
    "tempo": ["tempo", "bpm"],
    "acousticness": ["acousticness", "akustik", "akustiklik"],
    "instrumentalness": ["instrumentalness", "enstrümantallik", "enstrumantallik"],
    "speechiness": ["speechiness", "konusma", "konuşma"],
    "liveness": ["liveness", "canlilik", "canlılık"],
    "loudness": ["loudness", "ses_siddeti", "ses şiddeti", "db"],
}

ALGORITHMS = {
    "K-means": "K-means",
    "Hierarchical": "Hierarchical",
    "DBSCAN": "DBSCAN",
    "GMM": "GMM",
}

LINKAGE_OPTIONS = ["ward", "complete", "average", "single"]
COVARIANCE_OPTIONS = ["full", "tied", "diag", "spherical"]
CLASSIFIER_NAMES = ["Decision Tree", "Random Forest", "SVM", "Naive Bayes"]

ALGORITHM_DESCRIPTIONS = {
    "K-means": "Veriyi K kümeye ayırır, her noktayı en yakın merkeze atar. K baştan verilir.",
    "Hierarchical": "Kümeleri adım adım birleştirerek bir ağaç (dendrogram) oluşturur.",
    "DBSCAN": "Yoğun bölgeler küme, seyrek bölgeler gürültüdür. K gerekmez.",
    "GMM": "Veriyi Gauss dağılımlarının karışımı olarak görür, noktaları olasılıkla atar.",
}

PALETTE = [
    "#38BDF8",
    "#F472B6",
    "#34D399",
    "#FBBF24",
    "#A78BFA",
    "#FB7185",
    "#2DD4BF",
    "#F97316",
    "#818CF8",
    "#4ADE80",
]
NOISE_COLOR = "#64748B"

THEME = {
    "bg": "#0B1120",
    "surface": "#111C31",
    "surface_2": "#16233B",
    "border": "#233553",
    "text": "#E6EDF7",
    "muted": "#93A4BF",
    "accent": "#38BDF8",
    "accent_2": "#A78BFA",
    "grid": "#1E2C45",
    "plot_bg": "#0E1729",
}

APP_CSS = f"""
<style>
  .stApp {{ background: radial-gradient(1200px 600px at 85% -10%, #172a4a 0%, {THEME['bg']} 55%); color: {THEME['text']}; }}
  .block-container {{ padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1560px; }}
  [data-testid="stSidebar"] {{ background: linear-gradient(180deg, #101A2E 0%, #0C1526 100%); border-right: 1px solid {THEME['border']}; }}
  [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{ color: {THEME['text']}; letter-spacing: .02em; }}
  [data-testid="stSidebar"] [data-testid="stSelectbox"] {{ margin-top: .15rem; }}
  [data-testid="stSidebar"] [data-testid="stButton"] button {{ width: 100%; justify-content: flex-start; }}
  [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{ color: {THEME['text']}; }}
  .sidebar-brand {{ display: flex; align-items: center; gap: 10px; margin: 0 0 14px; padding: 11px 12px;
      border: 1px solid {THEME['border']}; border-radius: 14px; background: #111C31; }}
  .sidebar-brand > span {{ width: 34px; height: 34px; display: grid; place-items: center; border-radius: 10px;
      background: linear-gradient(135deg, #38BDF8, #A78BFA); color: white; font-size: 1.05rem; }}
  .sidebar-brand div {{ display: flex; flex-direction: column; line-height: 1.18; }}
  .sidebar-brand b {{ font-size: .92rem; }}
  .sidebar-brand small {{ color: {THEME['muted']}; font-size: .72rem; margin-top: 3px; }}
  .stTabs [data-baseweb="tab-list"] {{ gap: 6px; background: {THEME['surface']}; padding: 6px; border-radius: 14px; border: 1px solid {THEME['border']}; }}
  .stTabs [data-baseweb="tab"] {{ border-radius: 10px; padding: 10px 18px; color: {THEME['muted']}; font-weight: 600; }}
  .stTabs [aria-selected="true"] {{ background: linear-gradient(135deg, #1E3A5F, #1B2C4B) !important; color: #F8FBFF !important; box-shadow: 0 0 0 1px {THEME['accent']}55; }}
  .stMetric {{ background: {THEME['surface']}; border: 1px solid {THEME['border']}; border-radius: 14px; padding: 14px 16px; }}
  .stMetric label {{ color: {THEME['muted']} !important; font-size: .82rem; }}
  .stMetric [data-testid="stMetricValue"] {{ color: {THEME['text']} !important; font-size: 1.55rem; font-weight: 700; }}
  .mood-title {{ font-size: 2.05rem; font-weight: 800; letter-spacing: -.02em;
      background: linear-gradient(90deg, #7DD3FC 0%, #C4B5FD 55%, #F9A8D4 100%);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: .15rem; }}
  .mood-sub {{ color: {THEME['muted']}; font-size: .95rem; margin-bottom: 1.2rem; }}
  .section-card {{ background: {THEME['surface']}; border: 1px solid {THEME['border']};
      border-radius: 16px; padding: 18px 20px; margin: .6rem 0 1rem; }}
  .section-title {{ font-size: 1.05rem; font-weight: 700; color: #E6EDF7; margin-bottom: .35rem;
      display: flex; align-items: center; gap: .5rem; }}
  .section-title::before {{ content: ""; display: inline-block; width: 4px; height: 18px;
      border-radius: 3px; background: linear-gradient(180deg, {THEME['accent']}, {THEME['accent_2']}); }}
  .info-note {{ background: #12233C; border-left: 3px solid {THEME['accent']}; border-radius: 8px;
      padding: 10px 14px; color: #C7D6EC; font-size: .88rem; margin: .5rem 0; }}
  .warn-note {{ background: #2B1D16; border-left: 3px solid #F59E0B; border-radius: 8px;
      padding: 10px 14px; color: #FDE3B8; font-size: .88rem; margin: .5rem 0; }}
  .chip {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: .76rem;
      font-weight: 600; background: #1C2B45; border: 1px solid #2D4266; color: #B8CBE6; margin: 0 6px 6px 0; }}
  .chip-accent {{ background: #16324F; border-color: {THEME['accent']}66; color: #7DD3FC; }}
  .ds-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; margin: 1rem 0; }}
  .ds-card {{ background: {THEME['surface']}; border: 1px solid {THEME['border']}; border-radius: 14px;
      padding: 16px; color: {THEME['text']}; }}
  .ds-card-icon {{ font-size: 1.6rem; }}
  .ds-card-title {{ font-size: 1rem; font-weight: 700; line-height: 1.35; margin: .65rem 0 .3rem; }}
  .ds-card-desc {{ font-size: .82rem; color: {THEME['muted']}; line-height: 1.4; }}
  .preview-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; margin: 12px 0 10px; }}
  .preview-metric {{ min-width: 0; background: #0E1729; border: 1px solid {THEME['border']}; border-radius: 9px;
      padding: 7px 8px; display: flex; flex-direction: column; gap: 2px; }}
  .preview-metric span {{ color: {THEME['muted']}; font-size: .68rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .preview-metric b {{ color: {THEME['text']}; font-size: .88rem; }}
  .record-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin: .8rem 0 1.2rem; }}
  .record-card {{ background: {THEME['surface']}; border: 1px solid {THEME['border']}; border-radius: 14px;
      padding: 14px 16px; min-height: 145px; box-shadow: 0 10px 24px rgba(2, 8, 23, .12); }}
  .record-card-title {{ font-size: .98rem; font-weight: 750; color: {THEME['text']}; margin-bottom: 3px; }}
  .record-card-sub {{ font-size: .78rem; color: {THEME['muted']}; margin-bottom: 9px; }}
  .record-card-value {{ display: flex; justify-content: space-between; gap: 10px; color: #C7D6EC;
      border-top: 1px solid {THEME['border']}; padding-top: 5px; margin-top: 5px; font-size: .78rem; }}
  .record-grid a, .ds-card a {{ color: {THEME['accent']}; text-decoration: none; }}
  @media (max-width: 768px) {{
    .block-container {{ padding: .8rem .65rem 2rem; }}
    .mood-title {{ font-size: 1.55rem; }}
    .stTabs [data-baseweb="tab"] {{ padding: 8px 10px; font-size: .82rem; }}
    .ds-card {{ padding: 13px; }}
    .record-grid {{ grid-template-columns: 1fr; }}
    [data-testid="stMetric"] {{ padding: 10px; }}
  }}
  div[data-testid="stDataFrame"] {{ border: 1px solid {THEME['border']}; border-radius: 12px; overflow: hidden; }}
  .stButton > button {{ border-radius: 10px; border: 1px solid #2B4266; background: #182844; color: #E6EDF7; font-weight: 600; transition: all .15s; }}
  .stButton > button:hover {{ border-color: {THEME['accent']}; background: #1E3456; }}
  .stDownloadButton > button {{ border-radius: 10px; background: linear-gradient(135deg, #0E7490, #2563EB); color: white; border: none; font-weight: 600; }}
  hr {{ border-color: {THEME['border']} !important; }}
</style>
"""
