"""VeriAtlas · Streamlit giriş noktası ve sekmeler."""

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
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    LINKAGE_OPTIONS,
    MAX_DENDROGRAM_ROWS,
    MAX_HIERARCHICAL_ROWS,
    MAX_MAIN_ROWS,
    RANDOM_STATE,
    THEME,
)

st.set_page_config(
    page_title="VeriAtlas · Veri Keşif Platformu",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(APP_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def cached_clustering(X: np.ndarray, algorithm: str, params: tuple, max_hier_rows: int) -> dict:
    """Algoritma sonucunu parametrelerle birlikte önbelleğe alır."""
    param_dict = dict(params)
    return cl.run_algorithm(algorithm, X, param_dict, max_hier_rows=max_hier_rows)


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


def render_header(source_label: str, is_demo: bool, spec=None) -> None:
    """Üst başlık ve veri kaynağı bilgisi."""
    title = spec.name if spec else "VeriAtlas"
    st.title(title)
    st.caption(f"{spec.description if spec else 'Kayıtları seçili özelliklere göre kümele ve sınıflandır'} · Kaynak: **{source_label}** · Çevrimdışı")
    if is_demo:
        st.warning("Demo verisi kullanılıyor · `data/tracks.csv` ekle veya kenar çubuğundan CSV yükle.")


def render_domain_overview(
    spec,
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    features: list,
) -> None:
    """Aktif veri alanının temel metriklerini ve özellik istatistiklerini gösterir."""
    st.markdown(
        f'<div class="section-title">{spec.icon} {spec.name} keşif özeti</div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Kaynak kayıt", f"{len(raw_df):,}")
    c2.metric("Analiz için kullanılan kayıt", f"{len(clean_df):,}")
    c3.metric("Kullanılan ölçüt", len(features))

    feature_stats = []
    for feature in features:
        series = pd.to_numeric(clean_df[feature], errors="coerce").dropna()
        if series.empty:
            continue
        feature_stats.append(
            {
                "Ölçüt": spec.labels.get(feature, feature),
                "Ortalama": f"{series.mean():.2g}",
                "Medyan": f"{series.median():.2g}",
            }
        )

    if feature_stats:
        with st.expander(f"Özellik istatistikleri · {len(feature_stats)} ölçüt", expanded=False):
            st.caption("Değerler, analiz için kullanılan temizlenmiş örnek üzerinden hesaplanır.")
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
    st.markdown('<div class="section-title">Canlı hava verisi</div>', unsafe_allow_html=True)
    city = st.text_input("Şehir", value="Istanbul", key=f"live_weather_city_{spec.id}")
    if st.button("Canlı veriyi getir", key="live_weather_fetch"):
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
            line=dict(color="#38BDF8", width=2),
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
            line=dict(color="#38BDF8", width=2),
            name=y_title,
        ))
    else:
        fig = go.Figure(go.Scatter(
            x=work[x_col],
            y=work[y_col],
            mode="markers",
            marker=dict(
                size=7,
                color=work[y_col],
                colorscale="Turbo",
                opacity=0.78,
                line=dict(color="#0B1120", width=0.5),
            ),
            text=work["track_name"].astype(str) + "<br>" + work["artists"].astype(str),
            hovertemplate="%{text}<br>" + x_title + ": %{x}<br>" + y_title + ": %{y}<extra></extra>",
        ))

    fig.update_layout(
        title=dict(text=f"<b>{spec.name}</b> · alan odaklı karşılaştırma", font=dict(size=14), x=0.01),
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=420,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=THEME["plot_bg"],
        font=dict(color=THEME["text"], family="Inter, system-ui, -apple-system, sans-serif"),
        margin=dict(l=55, r=30, t=55, b=55),
    )
    st.plotly_chart(fig, width="stretch", key=f"domain_chart_{spec.id}")


def clear_dataset_sensitive_state() -> None:
    """Veri seti değiştirilince önceki filtre ve tahminleri temizler."""
    for key in (
        "new_song_pca",
        "upload_map",
        "pl_energy",
        "pl_valence",
        "pl_limit",
        "pl_clusters",
        "radar_mode",
        "kmeans_lab_state",
    ):
        st.session_state.pop(key, None)
    extras.reset_csv_upload_state()
    for key in list(st.session_state.keys()):
        if key.startswith(("mood_overrides_", "cluster_overrides_", "map_view_", "map3d_", "dbscan_eps_", "dbscan_min_")):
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
        '<div class="sidebar-brand"><span>◉</span><div><b>VeriAtlas</b><small>Veri keşif platformu</small></div></div>',
        unsafe_allow_html=True,
    )
    dataset_options = {spec.id: f"{spec.icon} {spec.name}" for spec in datasets.DATASET_CATALOG}
    active_id = st.session_state.get("active_dataset", "muzik")
    if "dataset_switcher" not in st.session_state:
        st.session_state["dataset_switcher"] = active_id
    selected_id = st.sidebar.selectbox(
        "Veri seti",
        options=list(dataset_options),
        format_func=lambda dataset_id: dataset_options[dataset_id],
        index=None,
        key="dataset_switcher",
    )
    if selected_id != active_id:
        st.session_state["active_dataset"] = selected_id
        clear_dataset_sensitive_state()
        st.rerun()
    st.sidebar.caption(f"{spec.icon if spec else '📊'} {source_label}")
    if spec and spec.source_url:
        st.sidebar.markdown(
            f"[Kaynak ve lisans bilgisi]({spec.source_url})",
            help=spec.source_license,
        )
        st.sidebar.caption(f"Veri erişim tarihi: {spec.source_accessed or '29.12.2026'}")

    if st.sidebar.button("← Tüm veri setleri", width="stretch", key="back_to_dataset_landing"):
        st.session_state.pop("active_dataset", None)
        clear_dataset_sensitive_state()
        st.rerun()

    st.sidebar.markdown("## Veri ve analiz")
    labels = feature_labels or FEATURE_LABELS

    if uploaded_features:
        features = list(uploaded_features)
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

    st.sidebar.divider()
    algorithm = st.sidebar.selectbox("Kümeleme algoritması", list(ALGORITHMS.keys()), index=0)
    st.sidebar.caption(ALGORITHM_DESCRIPTIONS[algorithm])
    params = {}
    if algorithm == "K-means":
        params["k"] = st.sidebar.slider("Küme sayısı (K)", 2, 10, 5)
    elif algorithm == "Hierarchical":
        params["n_clusters"] = st.sidebar.slider("Küme sayısı", 2, 10, 5)
        params["linkage"] = st.sidebar.selectbox("Linkage", LINKAGE_OPTIONS, index=0)
    elif algorithm == "DBSCAN":
        clean_for_dbscan, _, _ = du.clean_data(raw_df, features)
        if len(clean_for_dbscan) >= 10:
            dbscan_x = du.scale_features(clean_for_dbscan, tuple(features))
            dbscan_default = cl.suggest_dbscan_params(dbscan_x, 8)
            eps_default = dbscan_default["eps"]
        else:
            eps_default = 1.2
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


def get_cluster_names(
    labels: np.ndarray,
    df: pd.DataFrame,
    features: list,
    signature: str,
    spec,
    feature_labels=None,
) -> dict:
    """Müzik kümelerine ruh hâli, diğer veri kümelerine alan adı verir."""
    if spec.id == "muzik":
        auto = cl.suggest_mood_names(labels, df, features, feature_labels)
    else:
        auto = {
            int(cluster): (
                "Aykırı kayıt" if cluster < 0 else f"{spec.item_name} kümesi {cluster}"
            )
            for cluster in sorted(set(int(value) for value in labels))
        }
    key = f"cluster_overrides_{signature}"
    overrides = st.session_state.get(key, {})
    return {**auto, **overrides}


def render_cluster_name_editor(labels: np.ndarray, cluster_names: dict, signature: str, spec) -> dict:
    """Küme adlarını kullanıcının veri alanına uygun biçimde düzenlemesine izin verir."""
    spec = spec or datasets.get_spec("muzik")
    key = f"cluster_overrides_{signature}"
    clusters = sorted(set(int(c) for c in labels))
    title = "Küme ruh hâli adlarını düzenle" if spec.id == "muzik" else f"{spec.item_name} kümesi adlarını düzenle"
    caption = (
        "Otomatik öneriler enerji, neşe ve akustiklik ortalamalarına göre üretilir."
        if spec.id == "muzik"
        else f"Etiketler, seçili {spec.item_name.lower()} özelliklerine göre oluşturulur."
    )
    with st.expander(f"🏷️ {title}", expanded=False):
        st.caption(caption)
        cols = st.columns(2)
        edits = {}
        for i, c in enumerate(clusters):
            with cols[i % 2]:
                label = "Gürültü (aykırı)" if c < 0 else f"Küme {c}"
                edits[c] = st.text_input(label, value=cluster_names.get(c, label), key=f"{key}_{c}")
        if st.button("Otomatik adlara dön", key=f"reset_{key}"):
            st.session_state.pop(key, None)
            st.rerun()
        else:
            st.session_state[key] = edits
    return {**cluster_names, **st.session_state.get(key, {})}


def render_record_cards(
    df: pd.DataFrame,
    features: list,
    labels: np.ndarray,
    cluster_names: dict,
    feature_labels: dict,
    item_name: str,
    group_name: str,
) -> None:
    """Aktif veri setinde bulunan gerçek alanlarla küçük kartlar gösterir."""
    st.markdown(f'<div class="section-title">{item_name} kartları</div>', unsafe_allow_html=True)
    st.caption("Kartlar yalnızca veri setinde bulunan alanları gösterir.")
    sample = df.head(6)
    cards = []
    for i, row in sample.iterrows():
        title = str(row.get("track_name", f"{item_name} {i + 1}"))
        sub = str(row.get("artists", ""))
        segment = cluster_names.get(int(labels[i]), f"Küme {int(labels[i])}")
        values = []
        for feature in features[:4]:
            if feature not in df.columns:
                continue
            value = row.get(feature)
            if pd.isna(value):
                continue
            if isinstance(value, (float, np.floating)):
                value_text = f"{float(value):.3g}"
            else:
                value_text = str(value)
            values.append(
                f'<div class="record-card-value">'
                f'<span>{feature_labels.get(feature, feature)}</span><b>{value_text}</b>'
                f'</div>'
            )
        cards.append(
            f'<div class="record-card">'
            f'<div class="record-card-title">{title}</div>'
            f'<div class="record-card-sub">{group_name}: {sub} · {segment}</div>'
            f'{"".join(values)}'
            f'</div>'
        )
    st.markdown(
        f'<div class="record-grid">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )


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

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(item_name, f"{len(df):,}")
    c2.metric("Küme", result["n_clusters"])
    c3.metric("Gürültü", f"{result['noise_count']:,}" if algorithm == "DBSCAN" else "—")
    c4.metric("Açıklanan varyans", f"%{variance_ratio * 100:.1f}")
    with c5:
        extras.render_silhouette_card(X, labels, algorithm)

    if result["note"]:
        st.info(result["note"])
    if algorithm == "DBSCAN" and result["n_clusters"] == 0:
        st.warning("Hiç küme bulunamadı. `eps` artırın veya `min_samples` azaltın.")

    map_view = st.segmented_control(
        "Harita görünümü",
        options=["2B harita", "3B evren"],
        default="2B harita",
        key=f"map_view_{signature}",
    )
    if map_view == "2B harita":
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
                    f"Performans için 3B görünüm {max_3d_rows:,} deterministik örnekle sınırlıdır."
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
                ),
                width="stretch",
                key="map_3d",
            )
        else:
            st.info("3B harita için en az 3 sayısal özellik gerekir.")

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown(f'<div class="section-title">Seçili {item_name.lower()} · küme aidiyeti</div>', unsafe_allow_html=True)
        options = [f"{row.track_name} — {row.artists}" for row in df.itertuples(index=False)]
        chosen = st.selectbox(f"{item_name} seçin", options=range(len(df)), format_func=lambda i: options[i], index=0)
        probs = result["probabilities"]
        if algorithm == "GMM" and probs is not None:
            st.plotly_chart(plots.membership_bar(probs[chosen], cluster_names, "GMM", chosen), width="stretch", key="membership_gmm")
            st.caption("GMM: yumuşak atama (olasılık) · K-means: tek kümeye %100 atama.")
        elif algorithm == "K-means":
            hard = np.zeros(result["n_clusters"])
            hard[int(labels[chosen])] = 1.0
            st.plotly_chart(plots.membership_bar(hard, cluster_names, "K-means", chosen), width="stretch", key="membership_kmeans")
            st.caption("K-means: katı atama · GMM: birden fazla kümeye olasılıklı atama.")
        else:
            st.info(f"{cluster_names.get(int(labels[chosen]), f'Küme {int(labels[chosen])}')} · katı atama (olasılık yok).")

    with right:
        st.markdown(f'<div class="section-title">Benzer {item_name.lower()}ler</div>', unsafe_allow_html=True)
        st.caption(f"Ölçeklenmiş özellik uzayında en yakın 5 {item_name.lower()}")
        similar = cl.nearest_tracks(df, X, chosen, 5, item_name, group_name)
        st.dataframe(similar, width="stretch", hide_index=True)

    render_record_cards(
        df,
        features,
        labels,
        cluster_names,
        feature_labels or {},
        item_name,
        group_name,
    )

    render_cluster_name_editor(labels, cluster_names, signature, spec)

    st.divider()
    st.markdown('<div class="section-title">Ek analizler</div>', unsafe_allow_html=True)
    rcol, ocol = st.columns([1.25, 1])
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

    cols = st.columns(4)
    for col, (name, res) in zip(cols, results.items()):
        with col:
            sil, _ = cl.compute_silhouette(X, res["labels"])
            st.metric(name, f"{res['n_clusters']} küme",
                      delta=f"{res['noise_count']} gürültü" if name == "DBSCAN" else
                      (f"silhouette {sil:.3f}" if sil is not None else None))

    st.markdown('<div class="section-title">Karşılaştırma tablosu</div>', unsafe_allow_html=True)
    silhouettes = {name: cl.compute_silhouette(X, res["labels"])[0] for name, res in results.items()}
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

    st.markdown('<div class="section-title">Hierarchical · Dendrogram</div>', unsafe_allow_html=True)
    st.caption("100 kayıt örneğinde kümelerin birleşme ağacı; kesikli çizgi küme sayısını gösterir.")
    n_sub = min(MAX_DENDROGRAM_ROWS, len(df))
    idx = np.sort(np.random.default_rng(RANDOM_STATE).choice(len(df), size=n_sub, replace=False))
    n_clusters_dendro = min(results["Hierarchical"]["n_clusters"], n_sub)
    st.pyplot(plots.dendrogram_figure(
        X[idx], df.iloc[idx]["track_name"], n_clusters_dendro, all_params["Hierarchical"]["linkage"]
    ), width="stretch")


def tab_classification(df, X, labels, features, cluster_names, algorithm, scaler, spec, feature_labels=None):
    """Sekme 3: dört sınıflandırıcı, metrikler, karar ağacı ve yeni kayıt tahmini."""
    c1, c2 = st.columns([1, 2])
    with c1:
        test_size = st.slider("Test oranı", 0.10, 0.40, 0.20, 0.05)
    with c2:
        tree_depth = st.slider("Decision Tree derinliği", 1, 20, 5)

    prep, msg = cf.prepare_classification(df, X, labels, exclude_noise=(algorithm == "DBSCAN"), test_size=test_size)
    if prep is None:
        st.warning(msg)
        return
    if msg:
        st.info(msg)
    classes = prep["classes"]
    class_names = [cluster_names.get(int(c), f"Küme {c}") for c in classes]

    with st.spinner("Sınıflandırıcılar eğitiliyor..."):
        models = cf.train_models(prep["X_train"], prep["y_train"], tree_depth=tree_depth)
    compare_df = cf.compare_models(models, prep["X_test"], prep["y_test"], classes)

    k1, k2, k3 = st.columns(3)
    best_name = compare_df["F1"].idxmax()
    k1.metric("Eğitim / Test", f"{len(prep['X_train'])} / {len(prep['X_test'])}")
    k2.metric("Sınıf sayısı", len(classes))
    k3.metric("En iyi model (F1)", best_name, f"{compare_df.loc[best_name, 'F1']:.3f}")

    st.plotly_chart(plots.metrics_bar(compare_df), width="stretch", key="metrics_bar")
    st.dataframe(compare_df.round(4), width="stretch")

    st.markdown('<div class="section-title">Confusion Matrix</div>', unsafe_allow_html=True)
    cm_cols = st.columns(2)
    for i, name in enumerate(CLASSIFIER_NAMES):
        cm = cf.evaluate_model(models[name], prep["X_test"], prep["y_test"], classes)["cm"]
        with cm_cols[i % 2]:
            st.plotly_chart(plots.confusion_heatmap(cm, class_names), width="stretch", key=f"cm_{name}")

    st.markdown('<div class="section-title">Özellik önemi ve karar ağacı</div>', unsafe_allow_html=True)
    imp_cols = st.columns([1, 1.35])
    with imp_cols[0]:
        st.plotly_chart(plots.feature_importance_bar(
            cf.feature_importances(models["Random Forest"], features),
            feature_labels or FEATURE_LABELS,
        ),
                        width="stretch", key="rf_importance")
    with imp_cols[1]:
        st.pyplot(cf.decision_tree_figure(models["Decision Tree"], features, class_names, visual_depth=min(tree_depth, 4)),
                  width="stretch")
        st.caption(
            f"Eğitim: {cf.evaluate_model(models['Decision Tree'], prep['X_train'], prep['y_train'], classes)['accuracy']:.3f} · "
            f"Test: {compare_df.loc['Decision Tree', 'Accuracy']:.3f}"
        )

    st.divider()
    with st.expander("🎯 Yeni kayıt tahmini", expanded=True):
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
            st.caption("Tahmin, harita sekmesinde ★ ile gösterilir.")
        with pcol2:
            prob_df = pd.DataFrame({
                ("Ruh hâli" if spec.id == "muzik" else f"{spec.item_name} kümesi"): class_names,
                "Olasılık": probs,
                "Küme": classes,
            }).sort_values("Olasılık", ascending=False)
            class_label = "Ruh hâli" if spec.id == "muzik" else f"{spec.item_name} kümesi"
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


def tab_improvement(df, X, labels, features):
    """Sekme 4: GridSearchCV, özellik seçimi, PCA bileşenleri ve overfitting."""
    prep, msg = cf.prepare_classification(df, X, labels, exclude_noise=True, test_size=0.2)
    if prep is None:
        st.warning(msg)
        return
    if msg:
        st.info(msg)

    st.markdown('<div class="section-title">1) GridSearchCV · en iyi parametreler</div>', unsafe_allow_html=True)
    st.caption("Random Forest · 5 katlı çapraz doğrulama · önce / sonra")
    if st.button("🔍 En iyi parametreleri bul", type="primary"):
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

    st.markdown('<div class="section-title">2) Özellik seçimi</div>', unsafe_allow_html=True)
    feat_curve = cached_feature_curve(X, labels, tuple(features))
    n_feat = st.slider("En önemli özellik sayısı (N)", 1, len(features), min(4, len(features)))
    row = feat_curve.iloc[n_feat - 1]
    st.metric(f"Doğruluk ({n_feat} özellik)", f"{row['doğruluk']:.4f}")
    st.caption(f"Seçilenler: {row['özellikler']}")
    st.plotly_chart(plots.line_plot(
        feat_curve, "özellik_sayısı", [("doğruluk", "Test doğruluğu")],
        "Özellik sayısı → doğruluk", "Özellik sayısı (N)", height=300,
    ), width="stretch", key="feat_curve")

    st.markdown('<div class="section-title">3) PCA bileşen sayısı</div>', unsafe_allow_html=True)
    pca_curve = cached_pca_curve(X, labels)
    n_comp = st.slider("Bileşen sayısı", 1, X.shape[1], min(2, X.shape[1]))
    prow = pca_curve.iloc[n_comp - 1]
    c1, c2 = st.columns(2)
    c1.metric(f"Doğruluk ({n_comp} bileşen)", f"{prow['doğruluk']:.4f}")
    c2.metric("Açıklanan varyans", f"%{prow['açıklanan_varyans'] * 100:.1f}")
    st.plotly_chart(plots.line_plot(
        pca_curve, "bileşen", [("doğruluk", "Test doğruluğu"), ("açıklanan_varyans", "Açıklanan varyans")],
        "PCA bileşen sayısı → doğruluk ve varyans", "Bileşen sayısı", height=300,
    ), width="stretch", key="pca_curve")

    st.markdown('<div class="section-title">4) Overfitting / Underfitting</div>', unsafe_allow_html=True)
    over = cached_overfitting(prep["X_train"], prep["X_test"], prep["y_train"], prep["y_test"], 20)
    st.plotly_chart(plots.line_plot(
        over, "derinlik", [("eğitim", "Eğitim doğruluğu"), ("test", "Test doğruluğu")],
        "Ağaç derinliği → eğitim ve test doğruluğu", "Ağaç derinliği", height=320,
    ), width="stretch", key="overfit_curve")


def tab_about(spec=None):
    """Sekme 5: proje özeti ve ders konularıyla eşleşme tablosu."""
    if spec:
        st.markdown('<div class="section-title">Veri kaynak ve şeffaflık</div>', unsafe_allow_html=True)
        provenance = pd.DataFrame([
            ("Veri seti", spec.name),
            ("Kaynak", spec.source_name),
            ("Kaynak türü", spec.source_kind),
            ("Kaynak URL", spec.source_url),
            ("Lisans durumu", spec.source_license),
            ("Erişim tarihi", spec.source_accessed or "29.12.2026"),
        ], columns=["Bilgi", "Değer"])
        st.dataframe(provenance, width="stretch", hide_index=True)
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Projenin amacı</div>', unsafe_allow_html=True)
    st.write(
        "Veri setindeki kayıtları özelliklerine göre 4 kümeleme algoritmasıyla gruplar, "
        "oluşturulan kümeleri sınıflandırıcılar için etiket olarak kullanır ve sonuçları "
        "PCA haritası ile performans metrikleriyle gösterir. Tamamen çevrimdışı çalışır."
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Kullanılan algoritmalar</div>', unsafe_allow_html=True)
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

    st.markdown('<div class="section-title">Sunumdaki konularla eşleşme</div>', unsafe_allow_html=True)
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
        ("Radar grafiği ve çalma listesi", "Kümelemenin kullanım alanları: segmentasyon"),
        ("Silhouette skoru ve en iyi K", "Ders dışı ek: kümeleme sonucunu ölçme"),
    ], columns=["Uygulamadaki özellik", "Ders konusu"]), width="stretch", hide_index=True)


def render_dataset_landing():
    st.title("VeriAtlas")
    st.caption("İncelemek istediğin veri alanını seç; harita, kümeleme ve sınıflandırma seçimine göre değişsin.")

    for row_start in range(0, len(datasets.DATASET_CATALOG), 2):
        cols = st.columns(2)
        for col, spec in zip(cols, datasets.DATASET_CATALOG[row_start:row_start + 2]):
            with col:
                preview_metrics = ""
                try:
                    preview_df, _, _, preview_labels, _, _ = du.load_dataset(spec.id)
                    preview_values = []
                    for feature in spec.features[:3]:
                        if feature not in preview_df.columns:
                            continue
                        numeric = pd.to_numeric(preview_df[feature], errors="coerce").dropna()
                        if numeric.empty:
                            continue
                        mean_value = float(numeric.mean())
                        preview_values.append(
                            f'<div class="preview-metric">'
                            f'<span>{preview_labels.get(feature, feature)}</span>'
                            f'<b>{mean_value:.2g}</b>'
                            f'</div>'
                        )
                    preview_metrics = "".join(preview_values)
                except Exception:
                    preview_metrics = '<div class="preview-metric"><span>Kaynak durumunu kontrol edin</span></div>'
                st.markdown(
                    f'<div class="ds-card">'
                    f'<div class="ds-card-icon">{spec.icon}</div>'
                    f'<div class="ds-card-title">{spec.name}</div>'
                    f'<div class="ds-card-desc">{spec.description}</div>'
                    f'<div class="preview-grid">{preview_metrics}</div>'
                    f'<div class="chip chip-accent">{spec.source_kind}</div>'
                    f'<div class="chip">{len(spec.features)} özellik</div>'
                    f'<div class="chip">Kaynak: {spec.source_name}</div>'
                    f'<div class="chip">{spec.source_license}</div>'
                    f'<div class="chip"><a href="{spec.source_url}" target="_blank" rel="noopener">Kaynağı aç</a></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if st.button("Keşfet", key=f"open_dataset_{spec.id}", width="stretch"):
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
    render_header(source_label, is_demo, spec)

    clean_df, missing, duplicates = du.clean_data(raw_df, features)
    with st.expander("Veri kalitesi", expanded=bool(missing or duplicates)):
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Kaynak satırı", f"{len(raw_df):,}")
        q2.metric("Eksik satır", f"{missing:,}")
        q3.metric("Yinelenen satır", f"{duplicates:,}")
        q4.metric("Analiz satırı", f"{len(clean_df):,}")
        kept_pct = (len(clean_df) / len(raw_df) * 100.0) if len(raw_df) else 0.0
        st.caption(f"Temizleme sonrası %{kept_pct:.1f} veri analize dahil edildi.")
    if len(clean_df) < 10:
        st.error("Temizleme sonrası yeterli kayıt kalmadı. Farklı bir CSV veya özellik seçin.")
        st.stop()

    df = du.sample_rows(clean_df, MAX_MAIN_ROWS)
    if len(clean_df) > MAX_MAIN_ROWS:
        st.info(f"Hız için {len(clean_df):,} kayıttan rastgele {MAX_MAIN_ROWS:,} satır örneklendi (random_state=42).")

    render_domain_overview(spec, raw_df, df, features)
    render_domain_comparison(spec, df)
    render_live_api_panel(spec)

    X = du.scale_features(df, tuple(features))
    scaler = du.get_scaler(df, tuple(features))
    pca_coords, variance_ratio, _ = du.compute_pca(X, 2)

    param_sig = tuple(sorted(params.items()))
    result = cached_clustering(X, algorithm, param_sig, MAX_HIERARCHICAL_ROWS)
    signature = f"{source_label}|{algorithm}|{param_sig}|{tuple(features)}"
    cluster_names = get_cluster_names(result["labels"], df, features, signature, spec, feature_labels)

    tabs = st.tabs([
        "🗺️ Harita",
        "⚖️ Algoritma Karşılaştırma",
        "🤖 Sınıflandırma",
        "🚀 İyileştirme",
        "🧪 K-means Laboratuvarı",
        "🎯 Hedef Arama",
        "ℹ️ Hakkında",
    ])
    with tabs[0]:
        tab_map(
            df, X, pca_coords, variance_ratio, result, algorithm,
            cluster_names, features, signature, feature_labels, spec.item_name, spec.group_name, spec,
        )
    with tabs[1]:
        tab_comparison(df, X, pca_coords, params, algorithm, MAX_HIERARCHICAL_ROWS)
    with tabs[2]:
        tab_classification(
            df, X, result["labels"], features, cluster_names, algorithm, scaler, spec, feature_labels
        )
    with tabs[3]:
        tab_improvement(df, X, result["labels"], features)
    with tabs[4]:
        extras.render_kmeans_lab(df, pca_coords, variance_ratio, signature)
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
    with tabs[6]:
        tab_about(spec)


if __name__ == "__main__":
    main()
