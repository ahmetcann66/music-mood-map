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
    "#A78BFA",
    "#34D399",
    "#FBBF24",
    "#F472B6",
    "#FB7185",
    "#2DD4BF",
    "#F97316",
    "#818CF8",
    "#4ADE80",
]
NOISE_COLOR = "#64748B"

FONT_FAMILY = "Inter, 'Source Sans 3', system-ui, -apple-system, 'Segoe UI', sans-serif"

MAIN_TABS = (
    ":material/map: Harita",
    ":material/compare_arrows: Karşılaştırma",
    ":material/psychology: Sınıflandırma",
    ":material/rocket_launch: İyileştirme",
    ":material/science: K-means Laboratuvarı",
    ":material/my_location: Hedef Arama",
    ":material/info: Hakkında",
)

THEME = {
    "bg": "#070B14",
    "surface": "#0F172A",
    "surface_2": "#162036",
    "border": "#243247",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "accent": "#38BDF8",
    "accent_2": "#A78BFA",
    "grid": "rgba(148, 163, 184, 0.09)",
    "plot_bg": "rgba(0, 0, 0, 0)",
}


def format_tr_number(value, max_decimals: int = 2) -> str:
    """Bilimsel gösterim kullanmadan Türkçe sayı biçimi üretir (ör. 1.234.567,89)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number or number in (float("inf"), float("-inf")):
        return "—"
    decimals = max_decimals if abs(number) < 1_000_000 else 0
    text = f"{number:,.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    # Önce İngilizce binlik/ondalık işaretlerini yer değiştirerek Türkçe biçime çevir.
    return text.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def format_stat_value(feature: str, value) -> str:
    """Özellik istatistikleri için yıl sütunlarını binlik noktası olmadan biçimler."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if feature in ("year", "model_year") and abs(number) < 10_000:
        return f"{int(round(number))}"
    return format_tr_number(number, max_decimals=2)


APP_CSS = f"""
<style>
  :root {{
    --atlas-bg: {THEME['bg']};
    --atlas-surface: {THEME['surface']};
    --atlas-surface-2: {THEME['surface_2']};
    --atlas-border: rgba(51, 65, 85, 0.55);
    --atlas-text: {THEME['text']};
    --atlas-muted: {THEME['muted']};
    --atlas-accent: {THEME['accent']};
    --atlas-accent-2: {THEME['accent_2']};
    --atlas-font: {FONT_FAMILY};
  }}

  html, body, .stApp {{
    font-family: var(--atlas-font);
    color: var(--atlas-text);
  }}
  .stApp {{
    background:
      radial-gradient(1100px 520px at 88% -12%, rgba(56, 189, 248, 0.10), rgba(7, 11, 20, 0) 62%),
      radial-gradient(900px 520px at -5% 4%, rgba(167, 139, 250, 0.08), rgba(7, 11, 20, 0) 60%),
      {THEME['bg']};
    background-attachment: fixed;
  }}
  button, input, select, textarea {{
    font-family: var(--atlas-font);
  }}
  [data-testid="stIconMaterial"], [data-testid="stMetricIcon"],
  [data-testid="stExpanderIcon"], [data-testid="stExpanderToggleIcon"] {{
    font-family: 'Material Symbols Rounded' !important;
  }}
  .local-mi {{
    font-family: 'Material Symbols Rounded' !important;
    font-weight: normal; font-style: normal; font-size: 22px; line-height: 1;
    letter-spacing: normal; text-transform: none; display: inline-block;
    white-space: nowrap; word-wrap: normal; direction: ltr;
    -webkit-font-smoothing: antialiased; user-select: none;
    font-variation-settings: 'FILL' 0, 'wght' 500, 'GRAD' 0, 'opsz' 24;
  }}
  .atlas-hero-icon .local-mi {{ font-size: 28px; color: #7DD3FC; }}
  .lc-icon .local-mi {{ font-size: 23px; color: #7DD3FC; }}
  [data-testid="stDecoration"] {{ display: none; }}
  header[data-testid="stHeader"] {{ background: transparent; }}
  .block-container, [data-testid="stMainBlockContainer"] {{
    padding-top: 1.25rem; padding-bottom: 3rem; max-width: 1520px;
    padding-left: clamp(1rem, 3vw, 2.5rem) !important;
    padding-right: clamp(1rem, 3vw, 2.5rem) !important;
  }}

  /* Tipografi ve başlıklar */
  [data-testid="stHeading"] h1 {{
    color: {THEME['text']} !important; letter-spacing: -0.02em; font-weight: 700;
  }}
  [data-testid="stHeading"] h2, [data-testid="stHeading"] h3 {{
    color: {THEME['text']} !important; font-weight: 650; letter-spacing: -0.01em;
  }}
  [data-testid="stHeading"] h3 {{ font-size: 1.06rem !important; margin-bottom: 0.35rem; }}
  [data-testid="stCaptionContainer"], .stCaption {{ color: {THEME['muted']} !important; }}

  /* Kenar çubuğu */
  [data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #0B1220 0%, #080D18 100%);
    border-right: 1px solid rgba(51, 65, 85, 0.45);
  }}
  [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{ color: #CBD5E1; }}
  [data-testid="stSidebar"] .stSidebarContent {{ padding-top: 1rem; }}
  .sidebar-brand {{
    display: flex; align-items: center; gap: 12px; margin: 0 0 6px; padding: 13px 14px;
    border: 1px solid rgba(56, 189, 248, 0.22); border-radius: 14px;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.10), rgba(167, 139, 250, 0.08)), rgba(15, 23, 42, 0.85);
  }}
  .sidebar-brand .brand-mark {{
    width: 38px; height: 38px; display: grid; place-items: center; border-radius: 11px;
    background: linear-gradient(135deg, #38BDF8, #A78BFA); color: #070B14;
    box-shadow: 0 6px 18px rgba(56, 189, 248, 0.28);
  }}
  .sidebar-brand .brand-text {{ display: flex; flex-direction: column; line-height: 1.2; }}
  .sidebar-brand .brand-text b {{ font-size: 1rem; color: #F8FAFC; letter-spacing: -0.01em; }}
  .sidebar-brand .brand-text small {{
    color: {THEME['muted']}; font-size: 0.66rem; margin-top: 4px;
    text-transform: uppercase; letter-spacing: 0.12em; font-weight: 600;
  }}
  .sidebar-section {{
    margin: 1.05rem 0 0.45rem; font-size: 0.7rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.11em; color: #7C8DA6;
  }}
  .source-meta {{
    margin: 0.35rem 0 0.5rem; padding: 10px 12px; border-radius: 11px;
    background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(51, 65, 85, 0.4);
    font-size: 0.78rem; color: #CBD5E1; line-height: 1.45;
  }}
  .source-meta a {{ color: #7DD3FC; text-decoration: none; font-weight: 600; }}
  .source-meta a:hover {{ text-decoration: underline; }}
  .source-meta small {{ color: {THEME['muted']}; display: block; margin-top: 3px; font-size: 0.72rem; }}
  [data-testid="stSidebar"] [data-testid="stButton"] button {{ justify-content: center; }}

  /* Üst hero bandı */
  .atlas-hero {{
    position: relative; overflow: hidden; margin: 0 0 0.95rem; padding: 20px 24px;
    border-radius: 18px; border: 1px solid rgba(56, 189, 248, 0.2);
    background:
      radial-gradient(700px 200px at 95% 0%, rgba(167, 139, 250, 0.14), transparent 70%),
      linear-gradient(135deg, rgba(56, 189, 248, 0.10), rgba(15, 23, 42, 0.88) 55%), rgba(15, 23, 42, 0.92);
    box-shadow: 0 14px 34px rgba(2, 6, 23, 0.32);
    display: flex; align-items: center; justify-content: space-between; gap: 20px; flex-wrap: wrap;
  }}
  .atlas-hero-main {{ display: flex; align-items: center; gap: 16px; min-width: 0; }}
  .atlas-hero-icon {{
    width: 54px; height: 54px; flex-shrink: 0; display: grid; place-items: center;
    border-radius: 15px; font-size: 1.75rem;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.22), rgba(167, 139, 250, 0.22));
    border: 1px solid rgba(56, 189, 248, 0.35);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
  }}
  .atlas-hero-icon.brand-glyph {{
    background: linear-gradient(135deg, #38BDF8, #A78BFA); color: #070B14;
  }}
  .atlas-hero h1 {{
    margin: 0 !important; padding: 0 !important; font-size: 1.65rem !important;
    font-family: var(--atlas-font) !important;
    font-weight: 750 !important; letter-spacing: -0.025em; color: #F8FAFC !important; line-height: 1.2;
  }}
  .atlas-hero-sub {{ margin-top: 5px; color: #A5B4C8; font-size: 0.88rem; line-height: 1.45; max-width: 820px; }}
  .atlas-hero-badges {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  .hero-badge {{
    display: inline-flex; align-items: center; gap: 6px; padding: 6px 11px; border-radius: 999px;
    font-size: 0.76rem; font-weight: 600; color: #CBD5E1;
    background: rgba(15, 23, 42, 0.78); border: 1px solid rgba(71, 85, 105, 0.5);
  }}
  .hero-badge.accent {{ color: #7DD3FC; border-color: rgba(56, 189, 248, 0.35); background: rgba(56, 189, 248, 0.10); }}

  /* Ana sekmeler — Streamlit 1.69 (React Aria) seçicileri */
  [data-testid="stTabs"] {{ margin-top: 0.1rem; }}
  [data-testid="stTabs"] [role="tablist"] {{
    gap: 6px !important; background: rgba(15, 23, 42, 0.85) !important;
    padding: 6px !important; border-radius: 14px !important;
    border: 1px solid rgba(51, 65, 85, 0.55) !important;
    box-shadow: 0 8px 24px rgba(2, 6, 23, 0.28);
    overflow-x: auto; scrollbar-width: none;
  }}
  [data-testid="stTabs"] [role="tablist"]::-webkit-scrollbar {{ display: none; }}
  [data-testid="stTabs"] [role="tab"],
  [data-testid="stTabs"] [data-testid="stTab"] {{
    border-radius: 10px !important; padding: 9px 15px !important;
    color: #94A3B8 !important; font-weight: 600 !important;
    background: transparent !important; border: 1px solid transparent !important;
    box-shadow: none !important; transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease !important;
    white-space: nowrap; flex-shrink: 0; min-height: 40px;
  }}
  [data-testid="stTabs"] [role="tab"] p {{ font-size: 0.88rem !important; font-weight: 600 !important; margin: 0 !important; }}
  [data-testid="stTabs"] [role="tab"]:hover {{
    color: #E2E8F0 !important; background: rgba(56, 189, 248, 0.07) !important;
  }}
  [data-testid="stTabs"] [role="tab"][aria-selected="true"],
  [data-testid="stTabs"] [role="tab"][data-selected="true"] {{
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.20), rgba(167, 139, 250, 0.18)) !important;
    color: #F8FAFC !important; border-color: rgba(56, 189, 248, 0.38) !important;
    box-shadow: 0 4px 14px rgba(56, 189, 248, 0.12) !important;
  }}
  [data-testid="stTabs"] .react-aria-SelectionIndicator {{ display: none !important; }}
  [data-testid="stTabs"] [data-testid="stTabPanel"] {{ padding-top: 1.15rem !important; }}

  /* Metrik kartları */
  [data-testid="stMetric"] {{
    background: linear-gradient(180deg, rgba(22, 32, 54, 0.85), rgba(15, 23, 42, 0.92));
    border: 1px solid rgba(51, 65, 85, 0.55); border-radius: 14px; padding: 14px 16px;
    box-shadow: 0 8px 22px rgba(2, 6, 23, 0.22);
  }}
  .st-key-kpi_strip [data-testid="stHorizontalBlock"] {{ align-items: stretch !important; }}
  .st-key-kpi_strip [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {{ height: 100%; }}
  .st-key-kpi_strip [data-testid="stMetric"] {{ height: 110px !important; min-height: 110px !important; }}
  [data-testid="stMetricLabel"] {{ color: #94A3B8 !important; font-size: 0.8rem; font-weight: 600; }}
  [data-testid="stMetricLabel"] p {{ color: #94A3B8 !important; font-size: 0.8rem; }}
  [data-testid="stMetricIcon"] {{ color: #38BDF8 !important; font-size: 18px !important; }}
  [data-testid="stMetricValue"] {{
    color: #F8FAFC !important; font-size: 1.5rem !important; font-weight: 750 !important;
    letter-spacing: -0.02em; font-variant-numeric: tabular-nums;
  }}
  [data-testid="stMetricDelta"] {{ font-variant-numeric: tabular-nums; font-size: 0.8rem !important; }}

  /* Butonlar */
  [data-testid="stButton"] button, [data-testid="stDownloadButton"] button, [data-testid="stLinkButton"] a {{
    border-radius: 11px; border: 1px solid rgba(71, 85, 105, 0.55);
    background: rgba(30, 41, 59, 0.78); color: #E2E8F0; font-weight: 600; font-size: 0.88rem;
    transition: all 0.16s ease; box-shadow: 0 2px 8px rgba(2, 6, 23, 0.18);
  }}
  [data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover {{
    border-color: rgba(56, 189, 248, 0.6); background: rgba(30, 41, 59, 0.96); color: #FFFFFF;
  }}
  [data-testid="stBaseButton-primary"] {{
    background: linear-gradient(135deg, #0EA5E9, #7C3AED) !important;
    border: 1px solid rgba(56, 189, 248, 0.45) !important; color: #FFFFFF !important;
    box-shadow: 0 6px 20px rgba(14, 165, 233, 0.24) !important;
  }}
  [data-testid="stBaseButton-primary"]:hover {{
    filter: brightness(1.1); border-color: rgba(125, 211, 252, 0.75) !important; color: #FFFFFF !important;
  }}

  /* Kartlar ve kapsayıcılar */
  [data-testid="stVerticalBlock"][class*="st-key-card_"],
  .st-key-about_goal_card {{
    background: rgba(15, 23, 42, 0.84) !important;
    border: 1px solid rgba(51, 65, 85, 0.55) !important;
    border-radius: 15px !important;
    box-shadow: 0 8px 24px rgba(2, 6, 23, 0.22);
  }}
  [data-testid="stExpander"] {{
    border: 1px solid rgba(51, 65, 85, 0.5) !important; border-radius: 12px !important;
    background: rgba(15, 23, 42, 0.65); overflow: hidden;
  }}
  [data-testid="stExpander"] summary {{ padding: 0.7rem 1rem; }}
  [data-testid="stExpander"] summary:hover {{ background: rgba(30, 41, 59, 0.4); }}
  [data-testid="stExpander"] summary p {{ font-weight: 600; color: #E2E8F0; font-size: 0.88rem; }}
  [data-testid="stExpanderIcon"] {{ color: #7DD3FC !important; }}
  div[data-testid="stDataFrame"] {{
    border: 1px solid rgba(51, 65, 85, 0.5); border-radius: 12px; overflow: hidden;
    background: rgba(15, 23, 42, 0.75);
  }}
  [data-testid="stAlert"] {{ border-radius: 12px; border-width: 1px; }}
  hr {{ border-color: rgba(51, 65, 85, 0.4) !important; margin: 1.2rem 0 !important; }}
  [data-testid="stImage"] img {{ border-radius: 12px; }}
  [data-baseweb="select"] > div, [data-testid="stMultiSelect"] div[data-baseweb="select"] > div {{
    border-color: rgba(71, 85, 105, 0.5); background: rgba(15, 23, 42, 0.85);
  }}

  .chip {{
    display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 0.75rem;
    font-weight: 600; background: rgba(30, 41, 59, 0.8); border: 1px solid rgba(71, 85, 105, 0.5);
    color: #CBD5E1; margin: 0 6px 6px 0;
  }}
  .chip-accent {{ background: rgba(56, 189, 248, 0.12); border-color: rgba(56, 189, 248, 0.35); color: #7DD3FC; }}

  /* Açılış sayfası veri kartları */
  .landing-toolbar {{
    display: flex; align-items: center; justify-content: space-between;
    margin: 0.4rem 0 0.85rem; color: #CBD5E1; font-size: 0.88rem; font-weight: 600;
  }}
  .landing-toolbar span.muted {{ color: {THEME['muted']}; font-weight: 500; font-size: 0.8rem; }}
  .st-key-landing_grid [data-testid="stVerticalBlock"][class*="st-key-card_"] {{
    background: linear-gradient(180deg, rgba(20, 29, 48, 0.94), rgba(13, 20, 35, 0.96)) !important;
    border: 1px solid rgba(51, 65, 85, 0.55) !important;
    border-radius: 17px !important;
    padding: 18px 18px 16px !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease;
    display: flex; flex-direction: column;
    height: 100%;
  }}
  .st-key-landing_grid [data-testid="stVerticalBlock"][class*="st-key-card_"]:hover {{
    border-color: rgba(56, 189, 248, 0.48) !important; transform: translateY(-2px);
    box-shadow: 0 16px 36px rgba(2, 6, 23, 0.48), 0 0 0 1px rgba(56, 189, 248, 0.14);
  }}
  .st-key-landing_grid [data-testid="stVerticalBlock"][class*="st-key-card_"] > [data-testid="stElementContainer"]:last-child {{
    margin-top: auto;
  }}
  .lc-head {{ display: flex; align-items: center; gap: 12px; margin-bottom: 10px; }}
  .lc-icon {{
    width: 44px; height: 44px; flex-shrink: 0; display: grid; place-items: center;
    font-size: 1.4rem; border-radius: 12px;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.16), rgba(167, 139, 250, 0.16));
    border: 1px solid rgba(56, 189, 248, 0.25);
  }}
  .lc-title {{ font-size: 1.02rem; font-weight: 700; color: #F8FAFC; line-height: 1.25; letter-spacing: -0.01em; }}
  .lc-kind {{ font-size: 0.72rem; color: #7DD3FC; font-weight: 600; margin-top: 3px; }}
  .lc-desc {{
    font-size: 0.81rem; color: #94A3B8; line-height: 1.45; margin-bottom: 12px;
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical;
    overflow: hidden; min-height: 2.9em;
  }}
  .preview-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 7px; margin: 0 0 12px; }}
  .preview-metric {{
    min-width: 0; background: rgba(8, 13, 24, 0.75); border: 1px solid rgba(51, 65, 85, 0.45);
    border-radius: 10px; padding: 8px 9px; display: flex; flex-direction: column; gap: 3px;
  }}
  .preview-metric span {{
    color: #8CA0BA; font-size: 0.67rem; font-weight: 500;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }}
  .preview-metric b {{
    color: #F1F5F9; font-size: 0.9rem; font-weight: 700;
    font-variant-numeric: tabular-nums; letter-spacing: -0.01em;
  }}
  .lc-foot {{
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    font-size: 0.7rem; color: #8CA0BA; margin: 2px 0 10px; padding-top: 9px;
    border-top: 1px solid rgba(51, 65, 85, 0.35);
  }}
  .lc-foot a {{ color: #7DD3FC; text-decoration: none; font-weight: 600; white-space: nowrap; }}
  .lc-foot a:hover {{ text-decoration: underline; }}
  .st-key-landing_grid [data-testid="stButton"] button {{ margin-top: 0.1rem; }}

  /* Kayıt kartları */
  .record-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(235px, 1fr));
    gap: 12px; margin: 0.7rem 0 1rem;
  }}
  .record-card {{
    background: linear-gradient(180deg, rgba(22, 32, 54, 0.82), rgba(15, 23, 42, 0.92));
    border: 1px solid rgba(51, 65, 85, 0.5); border-radius: 14px;
    padding: 14px 16px; box-shadow: 0 8px 20px rgba(2, 6, 23, 0.2);
    border-top: 2px solid rgba(56, 189, 248, 0.45);
  }}
  .record-card-title {{
    font-size: 0.94rem; font-weight: 700; color: #F8FAFC; margin-bottom: 3px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }}
  .record-card-sub {{
    font-size: 0.76rem; color: #94A3B8; margin-bottom: 10px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }}
  .record-card-value {{
    display: flex; justify-content: space-between; gap: 10px; color: #CBD5E1;
    border-top: 1px solid rgba(51, 65, 85, 0.35); padding-top: 6px; margin-top: 6px; font-size: 0.77rem;
  }}
  .record-card-value b {{ color: #F1F5F9; font-variant-numeric: tabular-nums; }}

  @media (max-width: 900px) {{
    .atlas-hero {{ padding: 16px; }}
    .atlas-hero h1 {{ font-size: 1.4rem !important; }}
  }}
  @media (max-width: 768px) {{
    .block-container, [data-testid="stMainBlockContainer"] {{
      padding-top: 0.8rem !important; padding-bottom: 2rem !important;
      padding-left: 0.8rem !important; padding-right: 0.8rem !important;
    }}
    [data-testid="stTabs"] [role="tab"] {{ padding: 8px 11px !important; min-height: 36px; }}
    [data-testid="stTabs"] [role="tab"] p {{ font-size: 0.8rem !important; }}
    .atlas-hero-icon {{ width: 44px; height: 44px; font-size: 1.4rem; }}
    .record-grid {{ grid-template-columns: 1fr; }}
    .st-key-kpi_strip [data-testid="stHorizontalBlock"] {{ gap: 8px !important; row-gap: 8px !important; }}
    .st-key-kpi_strip [data-testid="stHorizontalBlock"] > * {{
      flex: 1 1 calc(50% - 4px) !important;
      min-width: calc(50% - 4px) !important;
      width: calc(50% - 4px) !important;
    }}
    .st-key-kpi_strip [data-testid="stMetric"] {{
      height: 98px !important; min-height: 98px !important; padding: 10px 12px !important;
    }}
    .st-key-kpi_strip [data-testid="stMetricValue"] {{ font-size: 1.25rem !important; }}
    [data-testid="stMetric"] {{ padding: 11px 12px; }}
    [data-testid="stMetricValue"] {{ font-size: 1.28rem !important; }}
  }}
</style>
"""
