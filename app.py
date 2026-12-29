"""VeriAtlas · Streamlit giriş noktası ve sekmeler."""

from html import escape
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

import classification as cf
import clustering as cl
import data_utils as du
import datasets
import extras
import plots
from config import (
    ALGORITHMS,
    ALGORITHM_DESCRIPTIONS,
    APP_CSS,
    CLASSIFIER_NAMES,
    COVARIANCE_OPTIONS,
    FEATURE_LABELS,
    FONT_FAMILY,
    LINKAGE_OPTIONS,
    MAIN_TABS,
    MAX_DENDROGRAM_ROWS,
    MAX_HIERARCHICAL_ROWS,
    MAX_MAIN_ROWS,
    RANDOM_STATE,
    THEME,
    format_stat_value,
    format_tr_number,
)

st.set_page_config(
    page_title="VeriAtlas · Veri Keşif Platformu",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="auto",
)
st.markdown(APP_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Önbellekli hesaplama katmanı (pahalı işler yalnızca girdi imzası değişince çalışır)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def cached_clustering(X: np.ndarray, algorithm: str, params: tuple, max_hier_rows: int) -> dict:
    """Algoritma sonucunu parametrelerle birlikte önbelleğe alır."""
    param_dict = dict(params)
    return cl.run_algorithm(algorithm, X, param_dict, max_hier_rows=max_hier_rows)


@st.cache_data(show_spinner=False)
def cached_other_models(X_train: np.ndarray, y_train: np.ndarray) -> dict:
    """RF, SVM ve Naive Bayes modellerini önbellekten döndürür (ağaç derinliğinden bağımsız)."""
    return cf.train_other_models(X_train, y_train)


@st.cache_data(show_spinner=False)
def cached_tree_model(X_train: np.ndarray, y_train: np.ndarray, tree_depth: int):
    return cf.train_tree(X_train, y_train, tree_depth)


@st.cache_data(show_spinner=False)
def cached_tree_png(
    X_train: np.ndarray,
    y_train: np.ndarray,
    tree_depth: int,
    features: tuple,
    class_names: tuple,
    visual_depth: int,
) -> bytes:
    """Karar ağacı görselini PNG baytı olarak önbellekler (hızlı render)."""
    model = cached_tree_model(X_train, y_train, tree_depth)
    fig = cf.decision_tree_figure(model, list(features), list(class_names), visual_depth=visual_depth)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=125, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def cached_dendrogram_png(X: np.ndarray, names: tuple, n_clusters: int, linkage: str) -> bytes:
    """Dendrogram görselini PNG baytı olarak önbellekler."""
    n_sub = min(MAX_DENDROGRAM_ROWS, len(X))
    idx = np.sort(np.random.default_rng(RANDOM_STATE).choice(len(X), size=n_sub, replace=False))
    labels_series = pd.Series([names[i] for i in idx])
    fig = plots.dendrogram_figure(X[idx], labels_series, n_clusters, linkage)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def cached_overfitting(X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray, max_depth: int):
    return cf.overfitting_curve(X_train, X_test, y_train, y_test, max_depth)


@st.cache_data(show_spinner=False)
def cached_pca_curve(X: np.ndarray, y: np.ndarray):
    return cf.pca_components_curve(X, y)


@st.cache_data(show_spinner=False)
def cached_feature_curve(X: np.ndarray, y: np.ndarray, features: tuple):
    return cf.feature_selection_curve(X, y, list(features))


@st.cache_data(show_spinner=False)
def cached_grid_search(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray):
    return cf.run_grid_search(X_train, y_train, X_test, y_test)


@st.cache_data(show_spinner=False)
def cached_dbscan_eps(raw_df: pd.DataFrame, features: tuple) -> float:
    """DBSCAN eps önerisini veri + özellik imzasıyla önbellekler."""
    clean_for_dbscan, _, _ = du.clean_data(raw_df, list(features))
    if len(clean_for_dbscan) >= 10:
        dbscan_x = du.scale_features(clean_for_dbscan, tuple(features))
        return float(cl.suggest_dbscan_params(dbscan_x, 8)["eps"])
    return 1.2


@st.cache_data(show_spinner=False)
def landing_preview_metrics(dataset_id: str) -> dict:
    """Açılış kartları için kayıt sayısı ve ilk 3 özelliğin ortalamasını önbellekli hazırlar."""
    preview_df, _, _, preview_labels, _, _ = du.load_dataset(dataset_id)
    spec = datasets.get_spec(dataset_id)
    values = []
    for feature in spec.features[:3]:
        if feature not in preview_df.columns:
            continue
        numeric = pd.to_numeric(preview_df[feature], errors="coerce").dropna()
        if numeric.empty:
            continue
        values.append((str(preview_labels.get(feature, feature)), format_stat_value(feature, numeric.mean())))
    return {"rows": int(len(preview_df)), "values": values[:3]}


# ---------------------------------------------------------------------------
# Üst bölüm, kenar çubuğu ve ortak parçalar
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Marka simgesi (harici font yüklenmese de bozulmayan vektörel logo)
# ---------------------------------------------------------------------------
LOGO_SVG = (
    '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" '
    'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="2.6"/><circle cx="12" cy="4.3" r="2"/>'
    '<circle cx="4.8" cy="18.2" r="2"/><circle cx="19.2" cy="18.2" r="2"/>'
    '<path d="M12 9.4V6.3M9.8 13.8l-3.3 3M14.2 13.8l3.3 3"/></svg>'
)

DATASET_MATERIAL_ICONS = {
    "muzik": "music_note",
    "otomobil": "directions_car",
    "spor": "sports_soccer",
    "finans": "monitoring",
    "gayrimenkul": "home",
    "film": "movie",
    "eticaret": "shopping_bag",
    "saglik": "favorite",
    "hava": "partly_cloudy_day",
    "teknoloji": "devices",
    "sarap": "wine_bar",
}


def _material_icon(name: str) -> str:
    """Streamlit'in yerel Material Symbols fontunu kullanan ligatür ikonu üretir."""
    safe_name = escape(str(name), quote=True)
    return f'<span class="local-mi" aria-hidden="true">{safe_name}</span>'


def _shorten(text: str, limit: int = 30) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def render_header(source_label: str, is_demo: bool, spec=None) -> None:
    """Kompakt SaaS hero bandı: başlık, açıklama ve kaynak rozetleri."""
    title = spec.name if spec else "VeriAtlas"
    desc = spec.description if spec else "Kayıtları seçili özelliklere göre kümele ve sınıflandır"
    icon_name = DATASET_MATERIAL_ICONS.get(spec.id, "explore") if spec else "explore"
    kind = escape(str(spec.source_kind if spec else "Veri"))
    source_short = escape(_shorten(source_label, 34))
    st.markdown(
        f'<div class="atlas-hero">'
        f'<div class="atlas-hero-main">'
        f'<div class="atlas-hero-icon">{_material_icon(icon_name)}</div>'
        f'<div><h1>{escape(str(title))}</h1>'
        f'<div class="atlas-hero-sub">{escape(str(desc))}</div></div>'
        f'</div>'
        f'<div class="atlas-hero-badges">'
        f'<span class="hero-badge accent">{kind}</span>'
        f'<span class="hero-badge" title="{escape(str(source_label), quote=True)}">Kaynak: {source_short}</span>'
        f'<span class="hero-badge">StandardScaler · PCA</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )
    if is_demo:
        st.warning("Demo verisi kullanılıyor · `data/tracks.csv` ekleyin veya kenar çubuğundan CSV yükleyin.")


def render_overview_strip(
    spec,
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    df: pd.DataFrame,
    features: list,
    result: dict,
    variance_ratio: float,
    X: np.ndarray,
    algorithm: str,
    missing: int,
    duplicates: int,
) -> None:
    """Sekme çubuğunun üstünde kompakt KPI şeridi ve açılır veri kalitesi / istatistik kartları."""
    sil, _ = cl.cached_silhouette(X, result["labels"])
    kept_pct = (len(clean_df) / len(raw_df) * 100.0) if len(raw_df) else 0.0
    noise = int(result["noise_count"])

    with st.container(key="kpi_strip"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Analiz kaydı", format_tr_number(len(df), 0),
            delta=f"{len(features)} özellik" if algorithm != "DBSCAN" else None,
            delta_color="off", icon=":material/dataset:",
        )
        c2.metric(
            "Küme sayısı", result["n_clusters"],
            delta=f"{format_tr_number(noise, 0)} gürültü" if algorithm == "DBSCAN" else None,
            delta_color="off", icon=":material/hub:",
        )
        c3.metric("Silhouette", "—" if sil is None else f"{sil:.3f}", icon=":material/analytics:")
        c4.metric("Açıklanan varyans", f"%{variance_ratio * 100:.1f}", icon=":material/pie_chart:")

    q_col, s_col = st.columns(2)
    with q_col:
        with st.expander("Veri kalitesi ve kaynak", icon=":material/verified:", expanded=False):
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Kaynak satırı", format_tr_number(len(raw_df), 0))
            q2.metric("Eksik satır", format_tr_number(missing, 0))
            q3.metric("Yinelenen satır", format_tr_number(duplicates, 0))
            q4.metric("Analiz satırı", format_tr_number(len(clean_df), 0))
            st.caption(
                f"Temizleme sonrası %{kept_pct:.1f} veri analize dahil edildi · "
                f"Algoritma: {algorithm} · Örnekleme sınırı: {format_tr_number(MAX_MAIN_ROWS, 0)}"
            )
    with s_col:
        feature_stats = []
        for feature in features:
            series = pd.to_numeric(clean_df[feature], errors="coerce").dropna()
            if series.empty:
                continue
            feature_stats.append(
                {
                    "Ölçüt": spec.labels.get(feature, feature),
                    "Ortalama": format_stat_value(feature, series.mean()),
                    "Medyan": format_stat_value(feature, series.median()),
                    "Std. sapma": format_stat_value(feature, series.std()),
                }
            )
        with st.expander(f"Özellik istatistikleri · {len(feature_stats)} ölçüt", icon=":material/table_chart:", expanded=False):
            st.caption("Değerler, analiz için kullanılan temizlenmiş kayıtlar üzerinden hesaplanır.")
            if feature_stats:
                st.dataframe(pd.DataFrame(feature_stats), width="stretch", hide_index=True)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_open_meteo(city: str) -> dict:
    """Anahtarsız Open-Meteo API'den seçili şehirdeki güncel hava verisini getirir."""
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "tr", "format": "json"},
        timeout=15,
    )
    geo.raise_for_status()
    results = geo.json().get("results") or []
    if not results:
        raise ValueError("Şehir bulunamadı.")
    place = results[0]
    weather = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
            "timezone": "auto",
        },
        timeout=15,
    )
    weather.raise_for_status()
    return {"place": place, "weather": weather.json()}


def render_live_api_panel(spec) -> None:
    """Alan API bağlantısını yalnızca gerçek anahtarsız kaynağı destekleyen alanlarda gösterir."""
    if spec.id != "hava":
        return
    st.subheader("Canlı hava verisi", icon=":material/cloud:")
    city = st.text_input("Şehir", value="Istanbul", key=f"live_weather_city_{spec.id}")
    if st.button("Canlı veriyi getir", key="live_weather_fetch", icon=":material/refresh:"):
        try:
            result = fetch_open_meteo(city)
            place = result["place"]
            current = result["weather"].get("current", {})
            c1, c2, c3 = st.columns(3)
            c1.metric("Sıcaklık", f"{current.get('temperature_2m', '—')} °C")
            c2.metric("Nem", f"{current.get('relative_humidity_2m', '—')}%")
            c3.metric("Rüzgar", f"{current.get('wind_speed_10m', '—')} km/s")
            st.caption(f"{place.get('name')} · Open-Meteo API · Canlı veri")
        except requests.RequestException as exc:
            st.warning(f"Canlı hava API'sine ulaşılamadı: {exc}")
        except ValueError as exc:
            st.warning(str(exc))


def render_domain_comparison(spec, df: pd.DataFrame) -> None:
    """Veri setine ait alanına özgü gerçek veri karşılaştırmasını gösterir."""
    charts = {
        "muzik": ("energy", "valence", "Enerji", "Neşe"),
        "otomobil": ("mpg", "horsepower", "Yakıt verimliliği", "Beygir gücü"),
        "spor": ("home_goals", "away_goals", "Ev sahibi golü", "Deplasman golü"),
        "finans": ("year", "value", "Yıl", "DJIA değeri"),
        "gayrimenkul": ("lotsize", "price", "Arsa büyüklüğü", "Fiyat"),
        "film": ("votes", "rating", "Oy sayısı", "Puan"),
        "eticaret": ("carat", "price", "Karat", "Fiyat"),
        "saglik": ("health_spending_per_person_ppp", "life_expectancy_years", "Kişi başı sağlık harcaması", "Yaşam beklentisi"),
        "hava": ("avg_temp", "precip", "Ortalama sıcaklık", "Yağış"),
        "teknoloji": ("Date", "AAPL.Close", "Tarih", "Apple kapanış"),
        "sarap": ("alcohol", "quality", "Alkol (%)", "Kalite puanı"),
    }
    if spec.id not in charts:
        return
    x_col, y_col, x_title, y_title = charts[spec.id]
    if x_col not in df.columns or y_col not in df.columns:
        return

    work = df[[x_col, y_col, "track_name", "artists"]].copy()
    work[x_col] = pd.to_numeric(work[x_col], errors="coerce")
    work[y_col] = pd.to_numeric(work[y_col], errors="coerce")
    work = work.dropna(subset=[x_col, y_col]).head(5000)
    if work.empty:
        return

    if spec.id == "finans":
        work = work.sort_values(x_col)
        trace = go.Scatter(
            x=work[x_col],
            y=work[y_col],
            mode="lines",
            line=dict(color="#38BDF8", width=2.2),
            name=y_title,
        )
        fig = go.Figure(trace)
    elif spec.id == "teknoloji":
        tech_df = work.copy()
        tech_df[x_col] = pd.to_datetime(tech_df[x_col], errors="coerce")
        tech_df = tech_df.dropna(subset=[x_col]).sort_values(x_col)
        fig = go.Figure(go.Scatter(
            x=tech_df[x_col],
            y=tech_df[y_col],
            mode="lines",
            line=dict(color="#38BDF8", width=2.2),
            name=y_title,
        ))
    else:
        hover_text = work["track_name"].astype(str).map(escape) + "<br>" + work["artists"].astype(str).map(escape)
        fig = go.Figure(go.Scatter(
            x=work[x_col],
            y=work[y_col],
            mode="markers",
            marker=dict(
                size=6.5,
                color=work[y_col],
                colorscale="Viridis",
                opacity=0.8,
                line=dict(color="#070B14", width=0.4),
            ),
            text=hover_text,
            hovertemplate=f"%{{text}}<br>{escape(x_title)}: %{{x}}<br>{escape(y_title)}: %{{y}}<extra></extra>",
        ))

    fig = plots.theme_fig(fig, height=360, showlegend=False)
    fig.update_layout(
        title=dict(text=f"<b>{escape(str(spec.name))}</b> · alan odaklı karşılaştırma", font=dict(size=14), x=0.01),
        xaxis_title=x_title,
        yaxis_title=y_title,
        margin=dict(l=58, r=32, t=56, b=52),
    )
    st.plotly_chart(fig, width="stretch", key=f"domain_chart_{spec.id}")


def clear_dataset_sensitive_state() -> None:
    """Veri seti değiştirilince önceki filtre, tahmin ve analiz sonuçlarını temizler."""
    st.session_state["main_tabs"] = MAIN_TABS[0]
    for key in (
        "new_song_pca",
        "upload_map",
        "pl_energy",
        "pl_valence",
        "pl_limit",
        "pl_clusters",
        "radar_mode",
        "kmeans_lab_state",
        "grid_search_sig",
    ):
        st.session_state.pop(key, None)
    extras.reset_csv_upload_state()
    for key in list(st.session_state.keys()):
        if key.startswith(
            ("mood_overrides_", "cluster_overrides_", "map_view_", "map3d_", "dbscan_eps_", "dbscan_min_", "best_k_open_")
        ):
            st.session_state.pop(key, None)


def render_sidebar(
    raw_df: pd.DataFrame,
    source_label: str,
    uploaded_features=None,
    feature_labels=None,
    spec_features=None,
    spec=None,
):
    """Ortak özellik ve algoritma ayarlarını kenar çubuğunda toplar."""
    st.sidebar.markdown(
        f'<div class="sidebar-brand"><div class="brand-mark">{LOGO_SVG}</div>'
        '<div class="brand-text"><b>VeriAtlas</b><small>Veri Keşif Platformu</small></div></div>',
        unsafe_allow_html=True,
    )
    dataset_options = {item.id: f"{item.icon} {item.name}" for item in datasets.DATASET_CATALOG}
    active_id = st.session_state.get("active_dataset", "muzik")
    if "dataset_switcher" not in st.session_state:
        st.session_state["dataset_switcher"] = active_id
    selected_id = st.sidebar.selectbox(
        "Veri seti",
        options=list(dataset_options),
        format_func=lambda dataset_id: dataset_options[dataset_id],
        index=None,
        key="dataset_switcher",
        icon=":material/database:",
    )
    if selected_id != active_id:
        st.session_state["active_dataset"] = selected_id
        clear_dataset_sensitive_state()
        st.rerun()

    if spec and spec.source_url:
        url = escape(str(spec.source_url), quote=True)
        st.sidebar.markdown(
            f'<div class="source-meta" title="{escape(str(spec.source_license), quote=True)}">'
            f'<a href="{url}" target="_blank" rel="noopener">{escape(str(spec.source_name))}</a>'
            f'<small>{escape(str(spec.source_kind))} · Erişim: {escape(str(spec.source_accessed or "29.12.2026"))}</small>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.caption(source_label)

    if st.sidebar.button("Tüm veri setleri", icon=":material/arrow_back:", width="stretch", key="back_to_dataset_landing"):
        st.session_state.pop("active_dataset", None)
        clear_dataset_sensitive_state()
        st.rerun()

    st.sidebar.markdown('<div class="sidebar-section">Veri ve özellikler</div>', unsafe_allow_html=True)
    labels = feature_labels or FEATURE_LABELS

    if uploaded_features:
        features = list(uploaded_features)
        st.sidebar.caption(f"Yüklenen CSV · {len(features)} özellik seçili")
    else:
        available_numeric = [
            c for c in raw_df.columns
            if pd.api.types.is_numeric_dtype(raw_df[c])
            and raw_df[c].nunique(dropna=True) > 1
        ]
        candidates = [
            c for c in (spec_features or [])
            if c in available_numeric
        ] or available_numeric
        defaults = candidates[:min(9, len(candidates))]
        features = st.sidebar.multiselect(
            "Özellikler", options=candidates, default=defaults,
            format_func=lambda c: labels.get(c, c),
        )
        if len(features) < 2:
            st.sidebar.error("En az 2 sayısal özellik seçin.")
            st.stop()

    st.sidebar.markdown('<div class="sidebar-section">Kümeleme algoritması</div>', unsafe_allow_html=True)
    algorithm = st.sidebar.selectbox("Kümeleme algoritması", list(ALGORITHMS.keys()), index=0, label_visibility="collapsed")
    st.sidebar.caption(ALGORITHM_DESCRIPTIONS[algorithm])
    params = {}
    if algorithm == "K-means":
        params["k"] = st.sidebar.slider("Küme sayısı (K)", 2, 10, 5)
    elif algorithm == "Hierarchical":
        params["n_clusters"] = st.sidebar.slider("Küme sayısı", 2, 10, 5)
        params["linkage"] = st.sidebar.selectbox("Linkage", LINKAGE_OPTIONS, index=0)
    elif algorithm == "DBSCAN":
        eps_default = cached_dbscan_eps(raw_df, tuple(features))
        st.sidebar.caption("eps önerisi k-uzaklık eğrisine göre hesaplanır.")
        params["eps"] = st.sidebar.slider(
            "eps (ε)",
            0.05,
            3.0,
            float(eps_default),
            0.05,
            key=f"dbscan_eps_{spec.id if spec else 'muzik'}",
        )
        params["min_samples"] = st.sidebar.slider(
            "min_samples",
            2,
            20,
            8,
            key=f"dbscan_min_{spec.id if spec else 'muzik'}",
        )
    elif algorithm == "GMM":
        params["n_components"] = st.sidebar.slider("Bileşen sayısı", 2, 10, 5)
        params["covariance_type"] = st.sidebar.selectbox("Covariance type", COVARIANCE_OPTIONS, index=0)

    st.sidebar.caption("Özellikler `StandardScaler` ile ölçeklenir, PCA ile 2 boyuta indirilir.")
    return features, algorithm, params


def _auto_cluster_names(
    labels: np.ndarray,
    df: pd.DataFrame,
    features: list,
    spec,
    feature_labels=None,
) -> dict:
    spec = spec or datasets.get_spec("muzik")
    if spec.id == "muzik":
        return cl.suggest_mood_names(labels, df, features, feature_labels)
    return {
        int(cluster): (
            "Aykırı kayıt" if cluster < 0 else f"{spec.item_name} kümesi {cluster}"
        )
        for cluster in sorted(set(int(value) for value in labels))
    }


def get_cluster_names(
    labels: np.ndarray,
    df: pd.DataFrame,
    features: list,
    signature: str,
    spec,
    feature_labels=None,
) -> dict:
    """Müzik kümelerine ruh hâli, diğer veri kümelerine alan adı verir."""
    auto = _auto_cluster_names(labels, df, features, spec, feature_labels)
    key = f"cluster_overrides_{signature}"
    overrides = st.session_state.get(key, {})
    return {**auto, **overrides}


def render_cluster_name_editor(
    labels: np.ndarray,
    cluster_names: dict,
    signature: str,
    spec,
    auto_names: dict | None = None,
) -> dict:
    """Küme adlarını kullanıcının veri alanına uygun biçimde düzenlemesine izin verir."""
    spec = spec or datasets.get_spec("muzik")
    key = f"cluster_overrides_{signature}"
    clusters = sorted(set(int(c) for c in labels))
    auto_names = auto_names or {
        c: cluster_names.get(c, f"Küme {c}") for c in clusters
    }
    title = "Küme ruh hâli adlarını düzenle" if spec.id == "muzik" else f"{spec.item_name} kümesi adlarını düzenle"
    caption = (
        "Otomatik öneriler enerji, neşe ve akustiklik ortalamalarına göre üretilir."
        if spec.id == "muzik"
        else f"Etiketler, seçili {spec.item_name.lower()} özelliklerine göre oluşturulur."
    )

    def _reset_names() -> None:
        # Streamlit widget anahtarlarını callback sonrası geri yüklediği için silmek yerine
        # otomatik adı doğrudan session_state üzerinden widget'a atıyoruz.
        for cluster_id in clusters:
            st.session_state[f"{key}_{cluster_id}"] = auto_names.get(cluster_id, f"Küme {cluster_id}")
        st.session_state.pop(key, None)

    with st.expander(title, icon=":material/label:", expanded=False):
        st.caption(caption)
        cols = st.columns(2)
        edits = {}
        for i, c in enumerate(clusters):
            with cols[i % 2]:
                label = "Gürültü (aykırı)" if c < 0 else f"Küme {c}"
                edits[c] = st.text_input(label, value=cluster_names.get(c, label), key=f"{key}_{c}")
        reset_clicked = st.button("Otomatik adlara dön", key=f"reset_{key}", on_click=_reset_names, icon=":material/restart_alt:")

    overrides = {c: v for c, v in edits.items() if v != auto_names.get(c, cluster_names.get(c))}
    if overrides:
        st.session_state[key] = overrides
    else:
        st.session_state.pop(key, None)
    if reset_clicked:
        return {c: auto_names.get(c, cluster_names.get(c)) for c in clusters}
    return {c: overrides.get(c, cluster_names.get(c)) for c in clusters}


def render_record_cards(
    df: pd.DataFrame,
    features: list,
    labels: np.ndarray,
    cluster_names: dict,
    feature_labels: dict,
    item_name: str,
    group_name: str,
) -> None:
    """Aktif veri setinde bulunan gerçek alanlarla güvenli HTML kayıt kartları gösterir."""
    st.subheader(f"{item_name} kartları", icon=":material/cards:")
    st.caption("Kartlar yalnızca veri setinde bulunan gerçek alanları gösterir.")
    sample = df.head(6)
    cards = []
    for pos, (_, row) in enumerate(sample.iterrows()):
        raw_title = row.get("track_name", f"{item_name} {pos + 1}")
        title = escape(str(raw_title))
        sub = escape(str(row.get("artists", "")))
        segment = escape(str(cluster_names.get(int(labels[pos]), f"Küme {int(labels[pos])}")))
        values = []
        for feature in features[:4]:
            if feature not in df.columns:
                continue
            value = row.get(feature)
            if pd.isna(value):
                continue
            if isinstance(value, (float, np.floating)):
                value_text = format_stat_value(feature, float(value))
            else:
                value_text = str(value)
            values.append(
                f'<div class="record-card-value">'
                f'<span>{escape(str(feature_labels.get(feature, feature)))}</span><b>{escape(value_text)}</b>'
                f'</div>'
            )
        cards.append(
            f'<div class="record-card" title="{title}">'
            f'<div class="record-card-title">{title}</div>'
            f'<div class="record-card-sub">{escape(str(group_name))}: {sub} · {segment}</div>'
            f'{"".join(values)}'
            f'</div>'
        )
    st.markdown(
        f'<div class="record-grid">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sekme içerikleri (yalnızca açık sekme yürütülür)
# ---------------------------------------------------------------------------

def tab_map(
    df,
    X,
    pca_coords,
    variance_ratio,
    result,
    algorithm,
    cluster_names,
    features,
    signature,
    feature_labels=None,
    item_name="Kayıt",
    group_name="Grup",
    spec=None,
):
    """Sekme 1: etkileşimli PCA haritası, aidiyet, benzer kayıtlar, radar ve aykırı değerler."""
    labels = result["labels"]
    centers = result["centers"]
    pca_model = du.fit_pca(X, 2)
    centers_2d = pca_model.transform(centers) if centers is not None and len(centers) else None

    if result["note"]:
        st.info(result["note"])
    if algorithm == "DBSCAN" and result["n_clusters"] == 0:
        st.warning("Hiç küme bulunamadı. `eps` değerini artırın veya `min_samples` değerini azaltın.")

    cluster_names = render_cluster_name_editor(
        labels, cluster_names, signature, spec,
        auto_names=_auto_cluster_names(labels, df, features, spec, feature_labels),
    )

    map_view = st.segmented_control(
        "Harita görünümü",
        options=["2B harita", "3B evren"],
        default="2B harita",
        key=f"map_view_{signature}",
    )
    if map_view in (None, "2B harita"):
        st.plotly_chart(
            plots.scatter_map(
                df, pca_coords, labels, algorithm,
                centers_2d=centers_2d,
                probabilities=result["probabilities"],
                cluster_names=cluster_names,
                target_xy=st.session_state.get("new_song_pca"),
                target_label=f"Yeni {item_name.lower()} tahmini",
                variance_ratio=variance_ratio,
                item_name=item_name,
                group_name=group_name,
                height=540,
            ),
            width="stretch",
            key="map_main",
        )
    else:
        numeric_axes = [
            col for col in features
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col])
        ]
        if len(numeric_axes) >= 3:
            axis_defaults = numeric_axes[:3]
            axis_cols = st.columns(3)
            with axis_cols[0]:
                x_col = st.selectbox(
                    "X ekseni",
                    numeric_axes,
                    index=numeric_axes.index(axis_defaults[0]),
                    format_func=lambda col: (feature_labels or {}).get(col, col),
                    key=f"map3d_x_{signature}",
                )
            with axis_cols[1]:
                y_col = st.selectbox(
                    "Y ekseni",
                    numeric_axes,
                    index=numeric_axes.index(axis_defaults[1]),
                    format_func=lambda col: (feature_labels or {}).get(col, col),
                    key=f"map3d_y_{signature}",
                )
            with axis_cols[2]:
                z_col = st.selectbox(
                    "Z ekseni",
                    numeric_axes,
                    index=numeric_axes.index(axis_defaults[2]),
                    format_func=lambda col: (feature_labels or {}).get(col, col),
                    key=f"map3d_z_{signature}",
                )
            max_3d_rows = 3000
            if len(df) > max_3d_rows:
                sample_idx = np.sort(
                    np.random.default_rng(RANDOM_STATE).choice(
                        len(df),
                        size=max_3d_rows,
                        replace=False,
                    )
                )
                plot_df = df.iloc[sample_idx].reset_index(drop=True)
                plot_labels = labels[sample_idx]
                st.caption(
                    f"Performans için 3B görünüm {format_tr_number(max_3d_rows, 0)} deterministik örnekle sınırlıdır."
                )
            else:
                plot_df = df
                plot_labels = labels
            st.plotly_chart(
                plots.scatter_3d_map(
                    plot_df,
                    plot_labels,
                    cluster_names,
                    x_col,
                    y_col,
                    z_col,
                    feature_labels=feature_labels,
                    item_name=item_name,
                    height=580,
                ),
                width="stretch",
                key="map_3d",
            )
        else:
            st.info("3B harita için en az 3 sayısal özellik gerekir.")

    left, right = st.columns([1.15, 1])
    with left:
        st.subheader(f"Seçili {item_name.lower()} · küme aidiyeti", icon=":material/donut_small:")
        options = [f"{row.track_name} — {row.artists}" for row in df.itertuples(index=False)]
        chosen = st.selectbox(
            f"{item_name} seçin", options=range(len(df)), format_func=lambda i: options[i], index=0
        )
        probs = result["probabilities"]
        if algorithm == "GMM" and probs is not None:
            st.plotly_chart(plots.membership_bar(probs[chosen], cluster_names, "GMM", chosen), width="stretch", key="membership_gmm")
            st.caption("GMM: yumuşak atama (olasılık) · K-means: tek kümeye %100 atama.")
        elif algorithm == "K-means":
            hard = np.zeros(max(result["n_clusters"], int(labels[chosen]) + 1))
            hard[int(labels[chosen])] = 1.0
            st.plotly_chart(plots.membership_bar(hard, cluster_names, "K-means", chosen), width="stretch", key="membership_kmeans")
            st.caption("K-means: katı atama · GMM: birden fazla kümeye olasılıklı atama.")
        else:
            st.info(f"{cluster_names.get(int(labels[chosen]), f'Küme {int(labels[chosen])}')} · katı atama (olasılık yok).")

    with right:
        st.subheader(f"Benzer {item_name.lower()} kayıtları", icon=":material/group_work:")
        st.caption(f"Ölçeklenmiş özellik uzayında en yakın 5 kayıt ({group_name} ve uzaklık)")
        similar = cl.nearest_tracks(df, X, chosen, 5, item_name, group_name)
        st.dataframe(similar, width="stretch", hide_index=True)
        st.caption("İpucu: Soldaki listeden farklı bir kayıt seçerek benzerlerini karşılaştırabilirsiniz.")

    st.divider()
    rcol, ocol = st.columns([1, 1])
    with rcol:
        extras.render_radar(
            df, labels, features, cluster_names,
            feature_labels=feature_labels,
        )
    with ocol:
        extras.render_outliers(
            df, X, labels, centers, pca_coords, algorithm, cluster_names, item_name, group_name
        )

    extras.render_best_k_finder(X, algorithm)

    domain_exp_key = f"domain_chart_open_{spec.id if spec else 'default'}"
    domain_exp = st.expander(
        "Alan odaklı karşılaştırma grafiği", icon=":material/insights:",
        on_change="rerun", key=domain_exp_key,
    )
    if st.session_state.get(domain_exp_key, False):
        with domain_exp:
            render_domain_comparison(spec, df)

    render_record_cards(
        df,
        features,
        labels,
        cluster_names,
        feature_labels or {},
        item_name,
        group_name,
    )

    if spec is not None:
        render_live_api_panel(spec)


def tab_comparison(df, X, pca_coords, params, algorithm, max_hier_rows):
    """Sekme 2: dört algoritmanın yan yana karşılaştırması ve dendrogram."""
    all_params = {
        "K-means": {"k": params.get("k", 5)},
        "Hierarchical": {"n_clusters": params.get("n_clusters", 5), "linkage": params.get("linkage", "ward")},
        "DBSCAN": {"eps": params.get("eps", 1.2), "min_samples": params.get("min_samples", 8)},
        "GMM": {"n_components": params.get("n_components", 5), "covariance_type": params.get("covariance_type", "full")},
    }
    results = {}
    pca_model = du.fit_pca(X, 2)
    for name, p in all_params.items():
        res = cached_clustering(X, name, tuple(sorted(p.items())), max_hier_rows)
        res = dict(res)
        res["centers_2d"] = pca_model.transform(res["centers"]) if res["centers"] is not None and len(res["centers"]) else None
        results[name] = res

    st.plotly_chart(plots.comparison_grid(pca_coords, results), width="stretch", key="comparison_grid")

    # Silhouette skorları yalnızca bir kez hesaplanır (önbellekli) ve kart + tabloda paylaşılır.
    silhouettes = {name: cl.cached_silhouette(X, res["labels"])[0] for name, res in results.items()}

    cols = st.columns(4)
    for col, (name, res) in zip(cols, results.items()):
        sil = silhouettes[name]
        with col:
            st.metric(name, f"{res['n_clusters']} küme",
                      delta=f"{res['noise_count']} gürültü" if name == "DBSCAN" else
                      (f"silhouette {sil:.3f}" if sil is not None else None),
                      delta_color="off", icon=":material/bubble_chart:")

    st.subheader("Karşılaştırma tablosu", icon=":material/table:")
    table = pd.DataFrame([
        {"Algoritma": "K-means", "K": "Baştan verilir", "Aykırı": "Duyarlı",
         "Hız": "Çok hızlı", "Şekil": "Yuvarlak", "Atama": "Katı",
         "Silhouette": silhouettes["K-means"]},
        {"Algoritma": "Hierarchical", "K": "Dendrogram kesimi", "Aykırı": "Duyarlı",
         "Hız": "Yavaş", "Şekil": "Linkage’e bağlı", "Atama": "Katı",
         "Silhouette": silhouettes["Hierarchical"]},
        {"Algoritma": "DBSCAN", "K": "Gerekmez (eps, minPts)", "Aykırı": "Gürültü olarak ayırır",
         "Hız": "Orta", "Şekil": "Esnek", "Atama": "Katı + gürültü",
         "Silhouette": silhouettes["DBSCAN"]},
        {"Algoritma": "GMM", "K": "Baştan verilir", "Aykırı": "Orta",
         "Hız": "Orta", "Şekil": "Eliptik", "Atama": "Yumuşak (olasılık)",
         "Silhouette": silhouettes["GMM"]},
    ])
    st.dataframe(table.round(3), width="stretch", hide_index=True)

    st.subheader("Hierarchical · Dendrogram", icon=":material/account_tree:")
    st.caption("100 kayıt örneğinde kümelerin birleşme ağacı; kesikli çizgi küme sayısını gösterir.")
    n_clusters_dendro = min(results["Hierarchical"]["n_clusters"], MAX_DENDROGRAM_ROWS)
    st.image(
        cached_dendrogram_png(
            X,
            tuple(df["track_name"].astype(str)),
            n_clusters_dendro,
            all_params["Hierarchical"]["linkage"],
        ),
        width="stretch",
    )


def tab_classification(df, X, labels, features, cluster_names, algorithm, scaler, spec, feature_labels=None):
    """Sekme 3: dört sınıflandırıcı, metrikler, karar ağacı ve yeni kayıt tahmini."""
    c1, c2 = st.columns(2)
    with c1:
        test_size = st.slider("Test oranı", 0.10, 0.40, 0.20, 0.05, key="cls_test_size")
    with c2:
        tree_depth = st.slider("Decision Tree derinliği", 1, 20, 5, key="cls_tree_depth")

    prep, msg = cf.prepare_classification(df, X, labels, exclude_noise=(algorithm == "DBSCAN"), test_size=test_size)
    if prep is None:
        st.warning(msg)
        return
    if msg:
        st.info(msg)
    classes = prep["classes"]
    class_names = [cluster_names.get(int(c), f"Küme {c}") for c in classes]

    models = {
        "Decision Tree": cached_tree_model(prep["X_train"], prep["y_train"], tree_depth),
        **cached_other_models(prep["X_train"], prep["y_train"]),
    }
    compare_df = cf.compare_models(models, prep["X_test"], prep["y_test"], classes)

    k1, k2, k3 = st.columns(3)
    best_name = compare_df["F1"].idxmax()
    k1.metric("Eğitim / Test", f"{len(prep['X_train'])} / {len(prep['X_test'])}", icon=":material/splitscreen:")
    k2.metric("Sınıf sayısı", len(classes), icon=":material/category:")
    k3.metric("En iyi model (F1)", best_name, f"{compare_df.loc[best_name, 'F1']:.3f}", icon=":material/trophy:")

    st.plotly_chart(plots.metrics_bar(compare_df), width="stretch", key="metrics_bar")
    st.dataframe(compare_df.round(4), width="stretch")

    st.subheader("Confusion Matrix", icon=":material/grid_on:")
    cm_cols = st.columns(2)
    for i, name in enumerate(CLASSIFIER_NAMES):
        cm = cf.evaluate_model(models[name], prep["X_test"], prep["y_test"], classes)["cm"]
        with cm_cols[i % 2]:
            st.plotly_chart(plots.confusion_heatmap(cm, class_names), width="stretch", key=f"cm_{name}")

    st.subheader("Özellik önemi ve karar ağacı", icon=":material/account_tree:")
    imp_cols = st.columns([1, 1.35])
    with imp_cols[0]:
        st.plotly_chart(plots.feature_importance_bar(
            cf.feature_importances(models["Random Forest"], features),
            feature_labels or FEATURE_LABELS,
        ),
                        width="stretch", key="rf_importance")
    with imp_cols[1]:
        st.image(
            cached_tree_png(
                prep["X_train"], prep["y_train"], tree_depth,
                tuple(features), tuple(class_names), min(tree_depth, 4),
            ),
            width="stretch",
        )
        st.caption(
            f"Eğitim: {cf.evaluate_model(models['Decision Tree'], prep['X_train'], prep['y_train'], classes)['accuracy']:.3f} · "
            f"Test: {compare_df.loc['Decision Tree', 'Accuracy']:.3f}"
        )

    st.divider()
    with st.expander("Yeni kayıt tahmini", icon=":material/track_changes:", expanded=True):
        model_name = st.selectbox("Model", CLASSIFIER_NAMES, index=1)
        input_cols = st.columns(3)
        values = []
        for i, feat in enumerate(features):
            series = df[feat]
            lo, hi = float(series.min()), float(series.max())
            default = float(series.mean())
            step = max((hi - lo) / 100, 0.001)
            with input_cols[i % 3]:
                values.append(st.slider((feature_labels or FEATURE_LABELS).get(feat, feat), lo, hi, default, step))

        scaled_values = scaler.transform(np.array(values, dtype=float).reshape(1, -1))[0]
        pred, probs = cf.predict_new_record(models[model_name], scaled_values, classes)
        new_vector = scaled_values.reshape(1, -1)
        st.session_state["new_song_pca"] = tuple(du.fit_pca(X, 2).transform(new_vector)[0].tolist())

        pcol1, pcol2 = st.columns([0.9, 1.3])
        with pcol1:
            st.success(f"**Tahmin:** {cluster_names.get(int(pred), f'Küme {int(pred)}')} · {model_name}")
            st.caption("Tahmin edilen kayıt, Harita sekmesinde ★ işaretiyle gösterilir.")
        with pcol2:
            class_label = "Ruh hâli" if spec.id == "muzik" else f"{spec.item_name} kümesi"
            prob_df = pd.DataFrame({
                class_label: class_names,
                "Olasılık": probs,
                "Küme": classes,
            }).sort_values("Olasılık", ascending=False)
            fig = plots.theme_fig(
                go.Figure(go.Bar(
                    x=prob_df["Olasılık"] * 100, y=prob_df[class_label], orientation="h",
                    marker=dict(color=[plots.cluster_color(int(c)) for c in prob_df["Küme"]]),
                    text=[f"%{v * 100:.1f}" for v in prob_df["Olasılık"]],
                    textposition="outside",
                    hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
                )), height=300, showlegend=False
            )
            fig.update_layout(xaxis_title="Olasılık (%)", xaxis_range=[0, 110], margin=dict(l=150, r=45, t=30, b=45))
            st.plotly_chart(fig, width="stretch", key="prediction_probs")


def tab_improvement(df, X, labels, features, signature: str = ""):
    """Sekme 4: GridSearchCV, özellik seçimi, PCA bileşenleri ve overfitting."""
    prep, msg = cf.prepare_classification(df, X, labels, exclude_noise=True, test_size=0.2)
    if prep is None:
        st.warning(msg)
        return
    if msg:
        st.info(msg)

    # Gürültü (-1) ve 2'den az örnekli kümeler hazırlıkta ayıklandı; eğriler de aynı temiz satırlarla çalışır.
    row_idx = prep["row_indices"]
    X_clean = X[row_idx]
    y_clean = np.asarray(labels)[row_idx]

    st.subheader("1) GridSearchCV · en iyi parametreler", icon=":material/manage_search:")
    st.caption("Random Forest · 5 katlı çapraz doğrulama · önce / sonra")
    if st.button("En iyi parametreleri bul", type="primary", icon=":material/play_arrow:", key="grid_search_btn"):
        st.session_state["grid_search_sig"] = signature or "default"
    if st.session_state.get("grid_search_sig") == (signature or "default"):
        with st.spinner("Çapraz doğrulama çalışıyor..."):
            result = cached_grid_search(prep["X_train"], prep["y_train"], prep["X_test"], prep["y_test"])
        before, after = result["before"], result["after"]
        tuning = pd.DataFrame([
            {"Durum": "Önce", "Parametreler": before["params"],
             "CV doğruluğu": before["cv"], "Test doğruluğu": before["test"]},
            {"Durum": "Sonra", "Parametreler": after["params"],
             "CV doğruluğu": after["cv"], "Test doğruluğu": after["test"]},
        ])
        st.dataframe(tuning.round(4), width="stretch", hide_index=True)
        delta = after["test"] - before["test"]
        st.metric("Test doğruluğu değişimi", f"{after['test']:.4f}", f"{delta:+.4f}")

    st.subheader("2) Özellik seçimi", icon=":material/filter_list:")
    feat_curve = cached_feature_curve(X_clean, y_clean, tuple(features))
    n_feat = st.slider("En önemli özellik sayısı (N)", 1, len(features), min(4, len(features)))
    row = feat_curve.iloc[n_feat - 1]
    st.metric(f"Doğruluk ({n_feat} özellik)", f"{row['doğruluk']:.4f}")
    st.caption(f"Seçilenler: {row['özellikler']}")
    st.plotly_chart(plots.line_plot(
        feat_curve, "özellik_sayısı", [("doğruluk", "Test doğruluğu")],
        "Özellik sayısı → doğruluk", "Özellik sayısı (N)", height=300,
    ), width="stretch", key="feat_curve")

    st.subheader("3) PCA bileşen sayısı", icon=":material/space_dashboard:")
    pca_curve = cached_pca_curve(X_clean, y_clean)
    max_pca = max(1, len(pca_curve))
    n_comp = st.slider("Bileşen sayısı", 1, max_pca, min(2, max_pca))
    prow = pca_curve.iloc[n_comp - 1]
    c1, c2 = st.columns(2)
    c1.metric(f"Doğruluk ({n_comp} bileşen)", f"{prow['doğruluk']:.4f}")
    c2.metric("Açıklanan varyans", f"%{prow['açıklanan_varyans'] * 100:.1f}")
    st.plotly_chart(plots.line_plot(
        pca_curve, "bileşen", [("doğruluk", "Test doğruluğu"), ("açıklanan_varyans", "Açıklanan varyans")],
        "PCA bileşen sayısı → doğruluk ve varyans", "Bileşen sayısı", height=300,
    ), width="stretch", key="pca_curve")

    st.subheader("4) Overfitting / Underfitting", icon=":material/show_chart:")
    over = cached_overfitting(prep["X_train"], prep["X_test"], prep["y_train"], prep["y_test"], 20)
    st.plotly_chart(plots.line_plot(
        over, "derinlik", [("eğitim", "Eğitim doğruluğu"), ("test", "Test doğruluğu")],
        "Ağaç derinliği → eğitim ve test doğruluğu", "Ağaç derinliği", height=320,
    ), width="stretch", key="overfit_curve")


def tab_about(spec=None):
    """Sekme 7: veri kaynağı şeffaflığı, proje özeti ve ders konularıyla eşleşme."""
    if spec:
        st.subheader("Veri kaynak ve şeffaflık", icon=":material/fact_check:")
        provenance = pd.DataFrame([
            ("Veri seti", spec.name),
            ("Kaynak", spec.source_name),
            ("Kaynak türü", spec.source_kind),
            ("Kaynak URL", spec.source_url),
            ("Lisans durumu", spec.source_license),
            ("Erişim tarihi", spec.source_accessed or "29.12.2026"),
        ], columns=["Bilgi", "Değer"])
        st.dataframe(provenance, width="stretch", hide_index=True)

    with st.container(border=True, key="about_goal_card"):
        st.subheader("Projenin amacı", icon=":material/flag:")
        st.write(
            "Veri setindeki kayıtları özelliklerine göre 4 kümeleme algoritmasıyla gruplar, "
            "oluşturulan kümeleri sınıflandırıcılar için etiket olarak kullanır ve sonuçları "
            "PCA haritası ile performans metrikleriyle gösterir. Temel analizler tamamen "
            "çevrimdışı çalışır; yalnızca Hava alanındaki isteğe bağlı canlı hava sorgusu ağ kullanır."
        )

    st.subheader("Kullanılan algoritmalar", icon=":material/psychology:")
    st.dataframe(pd.DataFrame([
        {"Algoritma": name, "Tür": "Kümeleme (denetimsiz)" if name in ALGORITHMS else "Sınıflandırma (denetimli)",
         "Özet": desc}
        for name, desc in ALGORITHM_DESCRIPTIONS.items()
    ] + [
        {"Algoritma": "Decision Tree", "Tür": "Sınıflandırma (denetimli)", "Özet": "Özelliklere göre ardışık karar kurallarıyla ağaç kurar; yorumlanabilir, derinleşince overfitting yapar."},
        {"Algoritma": "Random Forest", "Tür": "Sınıflandırma (denetimli)", "Özet": "Çok sayıda karar ağacını birleştirerek doğruluğu artırır ve overfitting’i azaltır."},
        {"Algoritma": "SVM", "Tür": "Sınıflandırma (denetimli)", "Özet": "Sınıflar arasındaki marjı maksimize eden ayırıcı düzlem bulur; çekirdekle doğrusal olmayan sınırlar çizer."},
        {"Algoritma": "Naive Bayes", "Tür": "Sınıflandırma (denetimli)", "Özet": "Özelliklerin bağımsız olduğu varsayımıyla Bayes olasılığına göre hızlı tahmin yapar."},
    ]), width="stretch", hide_index=True)

    st.subheader("Sunumdaki konularla eşleşme", icon=":material/school:")
    st.dataframe(pd.DataFrame([
        ("Kümeleme algoritması seçici", "Kümeleme algoritmaları"),
        ("Aidiyet yüzdeleri ve K-means karşılaştırması", "GMM’de yumuşak atama"),
        ("DBSCAN gürültü noktaları", "Aykırı değer tespiti"),
        ("Dendrogram", "Hierarchical Clustering"),
        ("DT / RF / SVM / Naive Bayes sekmesi", "Sınıflandırma algoritmaları"),
        ("Confusion Matrix, Accuracy, Precision, Recall, F1", "Performans metrikleri"),
        ("Özellik önemi ve özellik seçimi", "Feature Selection"),
        ("PCA haritası ve bileşen kaydırıcısı", "Dimensionality Reduction"),
        ("Derinlik grafiği (eğitim / test)", "Overfitting ve Underfitting"),
        ("GridSearchCV + çapraz doğrulama", "Hyperparameter Tuning"),
        ("K-means Laboratuvarı", "K-means: iteratif çalışma, centroid temelli"),
        ("Sıra dışı kayıtlar", "DBSCAN: gürültü ve aykırı değer tespiti"),
        ("Radar grafiği ve hedef arama", "Kümelemenin kullanım alanları: segmentasyon"),
        ("Silhouette skoru ve en iyi K", "Ders dışı ek: kümeleme sonucunu ölçme"),
    ], columns=["Uygulamadaki özellik", "Ders konusu"]), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Açılış sayfası (veri alanı seçimi)
# ---------------------------------------------------------------------------

def render_dataset_landing():
    st.markdown(
        '<div class="atlas-hero">'
        '<div class="atlas-hero-main">'
        f'<div class="atlas-hero-icon brand-glyph">{LOGO_SVG.replace("width=\"22\" height=\"22\"", "width=\"30\" height=\"30\"")}</div>'
        '<div><h1>VeriAtlas</h1>'
        '<div class="atlas-hero-sub">Gerçek veri setlerinde kümeleme, sınıflandırma ve boyut indirgeme. '
        'İncelemek istediğiniz veri alanını seçin; tüm analizler o alana göre hazırlansın.</div></div>'
        '</div>'
        '<div class="atlas-hero-badges">'
        f'<span class="hero-badge accent">{len(datasets.DATASET_CATALOG)} veri alanı</span>'
        '<span class="hero-badge">7 analiz sekmesi</span>'
        '<span class="hero-badge">Çevrimdışı hazır veri</span>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="landing-toolbar">'
        '<span>Keşfetmek istediğiniz veri alanını seçin</span>'
        '<span class="muted">Kartlardaki değerler gerçek CSV ortalamalarıdır</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    catalog = list(datasets.DATASET_CATALOG)
    with st.container(key="landing_grid"):
        for row_start in range(0, len(catalog), 3):
            cols = st.columns(3)
            for col, spec in zip(cols, catalog[row_start:row_start + 3]):
                with col:
                    with st.container(border=True, key=f"card_{spec.id}"):
                        try:
                            info = landing_preview_metrics(spec.id)
                            preview_values = info["values"]
                            row_count = info["rows"]
                        except Exception:
                            preview_values = []
                            row_count = 0

                        tiles = "".join(
                            f'<div class="preview-metric" title="{escape(label, quote=True)}">'
                            f'<span>{escape(label)}</span><b>{escape(value)}</b></div>'
                            for label, value in preview_values
                        )
                        if not tiles:
                            tiles = '<div class="preview-metric"><span>Veri önizlemesi</span><b>—</b></div>'

                        url = escape(str(spec.source_url), quote=True)
                        source_title = escape(f"{spec.source_name} · {spec.source_license}", quote=True)
                        foot_left = (
                            f"{format_tr_number(row_count, 0)} kayıt · {len(spec.features)} özellik"
                            if row_count
                            else f"{len(spec.features)} özellik"
                        )
                        st.markdown(
                            f'<div class="lc-head">'
                            f'<div class="lc-icon">{_material_icon(DATASET_MATERIAL_ICONS.get(spec.id, "explore"))}</div>'
                            f'<div><div class="lc-title">{escape(str(spec.name))}</div>'
                            f'<div class="lc-kind">{escape(str(spec.source_kind))}</div></div>'
                            f'</div>'
                            f'<div class="lc-desc">{escape(str(spec.description))}</div>'
                            f'<div class="preview-grid">{tiles}</div>'
                            f'<div class="lc-foot"><span>{escape(foot_left)}</span>'
                            f'<a href="{url}" target="_blank" rel="noopener" title="{source_title}">Kaynak ↗</a></div>',
                            unsafe_allow_html=True,
                        )
                        if st.button(
                            "Keşfet",
                            key=f"open_dataset_{spec.id}",
                            width="stretch",
                            type="primary",
                            icon=":material/arrow_forward:",
                            icon_position="right",
                        ):
                            st.session_state["active_dataset"] = spec.id
                            st.session_state["dataset_switcher"] = spec.id
                            clear_dataset_sensitive_state()
                            st.rerun()


def main():
    if not st.session_state.get("active_dataset"):
        render_dataset_landing()
        st.stop()

    dataset_id = st.session_state["active_dataset"]
    spec = datasets.get_spec(dataset_id)
    raw_df, source_label, is_demo, feature_labels, target_features, target_title = du.load_dataset(dataset_id)
    uploaded_features = None

    if dataset_id == "muzik":
        uploaded = extras.upload_sidebar()
        if uploaded:
            raw_df = du.prepare_uploaded_data(
                uploaded["raw"], uploaded["features"], uploaded["name_col"], uploaded["artist_col"]
            )
            source_label, is_demo, uploaded_features = uploaded["source_label"], False, uploaded["features"]

    features, algorithm, params = render_sidebar(
        raw_df,
        source_label,
        uploaded_features,
        feature_labels,
        spec.features,
        spec,
    )

    clean_df, missing, duplicates = du.clean_data(raw_df, features)
    if len(clean_df) < 10:
        render_header(source_label, is_demo, spec)
        st.error("Temizleme sonrası yeterli kayıt kalmadı. Farklı bir CSV veya özellik seçin.")
        st.stop()

    df = du.sample_rows(clean_df, MAX_MAIN_ROWS)
    X = du.scale_features(df, tuple(features))
    scaler = du.get_scaler(df, tuple(features))
    pca_coords, variance_ratio, _ = du.compute_pca(X, 2)

    param_sig = tuple(sorted(params.items()))
    result = cached_clustering(X, algorithm, param_sig, MAX_HIERARCHICAL_ROWS)
    signature = f"{source_label}|{algorithm}|{param_sig}|{tuple(features)}"
    cluster_names = get_cluster_names(result["labels"], df, features, signature, spec, feature_labels)

    render_header(source_label, is_demo, spec)
    render_overview_strip(spec, raw_df, clean_df, df, features, result, variance_ratio, X, algorithm, missing, duplicates)
    if len(clean_df) > MAX_MAIN_ROWS:
        st.caption(f"Hız için {format_tr_number(len(clean_df), 0)} kayıttan deterministik {format_tr_number(MAX_MAIN_ROWS, 0)} satır örneklendi (random_state=42).")

    tabs = st.tabs(list(MAIN_TABS), key="main_tabs", on_change="rerun")

    if tabs[0].open:
        with tabs[0]:
            tab_map(
                df, X, pca_coords, variance_ratio, result, algorithm,
                cluster_names, features, signature, feature_labels, spec.item_name, spec.group_name, spec,
            )
    if tabs[1].open:
        with tabs[1]:
            tab_comparison(df, X, pca_coords, params, algorithm, MAX_HIERARCHICAL_ROWS)
    if tabs[2].open:
        with tabs[2]:
            tab_classification(
                df, X, result["labels"], features, cluster_names, algorithm, scaler, spec, feature_labels
            )
    if tabs[3].open:
        with tabs[3]:
            tab_improvement(df, X, result["labels"], features, signature)
    if tabs[4].open:
        with tabs[4]:
            extras.render_kmeans_lab(df, pca_coords, variance_ratio, signature)
    if tabs[5].open:
        with tabs[5]:
            extras.render_playlist(
                df, pca_coords, result["labels"], cluster_names, features, scaler,
                du.fit_pca(X, 2),
                target_features=target_features,
                feature_labels=feature_labels,
                target_title=target_title,
                dataset_id=spec.id,
                item_name=spec.item_name,
                group_name=spec.group_name,
            )
    if tabs[6].open:
        with tabs[6]:
            tab_about(spec)


if __name__ == "__main__":
    main()
