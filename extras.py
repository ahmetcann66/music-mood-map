"""Ek özellikler: CSV yükleme, K-means Laboratuvarı, hedef arama, radar ve aykırı kayıtlar."""

from html import escape
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import clustering as cl
import data_utils as du
import plots
from config import (
    FEATURE_LABELS,
    MAX_LAB_ROWS,
    PALETTE,
    RANDOM_STATE,
    THEME,
    format_tr_number,
)

CSV_UPLOAD_GENERATION = "csv_upload_generation"


def _read_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Yüklenen CSV baytlarını farklı kodlamalarla okur."""
    from io import BytesIO
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(BytesIO(raw_bytes), encoding=encoding, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError("Dosya kodlaması okunamadı.")


def reset_csv_upload_state() -> None:
    st.session_state[CSV_UPLOAD_GENERATION] = st.session_state.get(CSV_UPLOAD_GENERATION, 0) + 1
    st.session_state.pop("upload_map", None)


def upload_sidebar() -> Optional[dict]:
    """Kenar çubuğunda kullanıcı CSV'sini alır, doğrular ve sütun eşlemesini yönetir."""
    st.sidebar.divider()
    upload_generation = st.session_state.get(CSV_UPLOAD_GENERATION, 0)
    with st.sidebar.expander("Kendi CSV'ni yükle", icon=":material/upload_file:", expanded=False):
        uploader = st.file_uploader(
            "CSV dosyası",
            type=["csv"],
            key=f"csv_uploader_{upload_generation}",
        )
        st.button(
            "Varsayılan veriye dön",
            key="reset_upload",
            width="stretch",
            on_click=reset_csv_upload_state,
        )

    if uploader is None:
        return None

    try:
        raw = _read_csv_bytes(uploader.getvalue())
    except Exception as exc:
        st.sidebar.error(f"CSV okunamadı: {exc}")
        return None

    if len(raw) < 50:
        st.sidebar.error(f"En az 50 satır gerekir (bulunan: {len(raw)}).")
        return None
    numeric = du.numeric_feature_options(raw)
    if len(numeric) < 2:
        st.sidebar.error("En az 2 sayısal sütun gerekir.")
        return None

    key = f"upload_map::{uploader.name}::{len(raw)}::{len(raw.columns)}"
    mapping = st.session_state.get("upload_map")
    if not mapping or mapping.get("key") != key:
        mapping = {"key": key, "features": [c for c in numeric[:9]]}
        st.session_state["upload_map"] = mapping

    with st.sidebar.expander("Sütun eşlemesi", icon=":material/view_column:", expanded=True):
        features = st.multiselect(
            "Sayısal özellikler",
            options=numeric,
            default=[c for c in mapping["features"] if c in numeric] or numeric[:2],
            key=f"upload_features_{upload_generation}",
        )
        text_cols = ["(yok)"] + [c for c in raw.columns if not pd.api.types.is_numeric_dtype(raw[c])]
        name_col = st.selectbox("Kayıt adı sütunu", text_cols, key=f"upload_name_col_{upload_generation}")
        artist_col = st.selectbox("Grup / kategori sütunu", text_cols, key=f"upload_artist_col_{upload_generation}")
        mapping["features"] = features

    if len(features) < 2:
        st.sidebar.error("En az 2 sayısal özellik seçin.")
        return None

    return {
        "raw": raw,
        "features": list(features),
        "name_col": None if name_col == "(yok)" else name_col,
        "artist_col": None if artist_col == "(yok)" else artist_col,
        "source_label": f"Yüklenen dosya: {uploader.name}",
    }


def assign_points(points: np.ndarray, centers: np.ndarray) -> Tuple[np.ndarray, float]:
    """Her noktayı en yakın merkeze atar ve toplam kare uzaklığı (inertia) hesaplar."""
    squared = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(squared, axis=1)
    inertia = float(squared[np.arange(len(points)), labels].sum())
    return labels, inertia


def update_centers(points: np.ndarray, labels: np.ndarray, k: int, seed: int = RANDOM_STATE) -> np.ndarray:
    """Atanmış noktaların ortalamasıyla merkezleri günceller; boş kümeyi yeniden başlatır."""
    centers = np.zeros((k, points.shape[1]), dtype=float)
    for c in range(k):
        mask = labels == c
        if mask.any():
            centers[c] = points[mask].mean(axis=0)
        else:
            centers[c] = points[np.random.default_rng(seed + c).integers(len(points))]
    return centers


def _lab_plot(points: np.ndarray, labels: Optional[np.ndarray], centers: np.ndarray, trails: list) -> go.Figure:
    """K-means adımlarını noktalar, merkezler ve merkez izleriyle çizer."""
    fig = go.Figure()
    if labels is None:
        fig.add_trace(go.Scattergl(
            x=points[:, 0], y=points[:, 1], mode="markers",
            marker=dict(size=6, color=THEME["muted"], opacity=0.55),
            name="Henüz atanmadı", hoverinfo="skip",
        ))
    else:
        for c in sorted(set(int(v) for v in labels)):
            mask = labels == c
            fig.add_trace(go.Scattergl(
                x=points[mask, 0], y=points[mask, 1], mode="markers",
                marker=dict(size=6.5, color=PALETTE[c % len(PALETTE)], opacity=0.8, line=dict(width=0)),
                name=f"Küme {c}", hoverinfo="skip",
            ))

    for c in range(len(centers)):
        color = PALETTE[c % len(PALETTE)]
        if trails:
            tx = [t[c, 0] for t in trails] + [centers[c, 0]]
            ty = [t[c, 1] for t in trails] + [centers[c, 1]]
            fig.add_trace(go.Scatter(
                x=tx, y=ty, mode="lines+markers",
                line=dict(color=color, width=1.4, dash="dot"),
                marker=dict(symbol="circle-open", size=7, color=color, line=dict(width=1.5)),
                showlegend=False, hoverinfo="skip",
            ))
        fig.add_trace(go.Scatter(
            x=[centers[c, 0]], y=[centers[c, 1]], mode="markers",
            marker=dict(symbol="x", size=18, color="#FFFFFF", line=dict(color=color, width=3.5)),
            name="Merkez" if c == 0 else None, showlegend=(c == 0),
            hovertemplate=f"Merkez {c}<extra></extra>",
        ))

    fig.update_layout(
        title=dict(text="<b>K-means adım adım</b> · merkez izleri ve atamalar", font=dict(size=14), x=0.01),
        xaxis_title="PCA 1", yaxis_title="PCA 2",
    )
    return plots.theme_fig(fig, height=520)


def render_kmeans_lab(df: pd.DataFrame, pca_coords: np.ndarray, variance_ratio: float, data_key: str):
    """Sekme: K-means'in ata / güncelle / tekrarla döngüsünü elle adımlayarak gösterir."""
    if len(pca_coords) > MAX_LAB_ROWS:
        idx = np.sort(np.random.default_rng(RANDOM_STATE).choice(len(pca_coords), MAX_LAB_ROWS, replace=False))
        points = pca_coords[idx]
    else:
        points = pca_coords

    st.subheader("K-means Laboratuvarı", icon=":material/science:")
    st.caption("Ata → merkezleri güncelle → tekrarla döngüsünü numpy ile adım adım çalıştırın.")

    c1, c2 = st.columns([1, 2.4])
    with c1:
        k = st.slider("Küme sayısı (K)", 2, 8, 3, key="lab_k")
    with c2:
        st.caption(f"{len(points):,} nokta · açıklanan varyans %{variance_ratio * 100:.1f}")

    state_key = "kmeans_lab_state"
    state = st.session_state.get(state_key)
    if not state or state.get("k") != k or state.get("data_key") != data_key:
        rng = np.random.default_rng(RANDOM_STATE)
        centers = points[rng.choice(len(points), size=k, replace=False)].copy()
        state = {
            "k": k, "data_key": data_key, "centers": centers, "trails": [], "labels": None,
            "inertia": None, "history": [], "round": 0, "converged": False, "assigned": False,
            "seed_counter": 0,
        }
        st.session_state[state_key] = state

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button("Yeni rastgele başlangıç", icon=":material/casino:", key="lab_reset", width="stretch"):
            state["seed_counter"] += 1
            rng = np.random.default_rng(RANDOM_STATE + state["seed_counter"] * 7)
            state["centers"] = points[rng.choice(len(points), size=k, replace=False)].copy()
            state.update(trails=[], labels=None, inertia=None, history=[], round=0, converged=False, assigned=False)
    with b2:
        if st.button("1) Noktaları ata", icon=":material/near_me:", key="lab_assign", width="stretch"):
            if state["converged"]:
                st.info("Merkezler değişmedi, algoritma durdu. Yeni başlangıç için rastgele başlatmayı deneyin.")
            else:
                state["labels"], state["inertia"] = assign_points(points, state["centers"])
                state["assigned"] = True
    with b3:
        if st.button("2) Merkezleri güncelle", icon=":material/center_focus_strong:", key="lab_update", width="stretch"):
            if not state["assigned"]:
                st.warning("Önce **1) Noktaları ata** düğmesine basın.")
            elif state["converged"]:
                st.info("Merkezler değişmedi, algoritma durdu.")
            else:
                old = state["centers"].copy()
                state["trails"].append(old)
                new = update_centers(points, state["labels"], k, seed=RANDOM_STATE + state["round"])
                state["centers"] = new
                state["labels"], state["inertia"] = assign_points(points, new)
                state["history"].append(state["inertia"])
                state["round"] += 1
                state["assigned"] = False
                if np.allclose(old, new):
                    state["converged"] = True
    with b4:
        if st.button("Otomatik çalıştır", icon=":material/play_arrow:", key="lab_auto", type="primary", width="stretch"):
            for _ in range(30):
                labels, _ = assign_points(points, state["centers"])
                old = state["centers"].copy()
                state["trails"].append(old)
                new = update_centers(points, labels, k, seed=RANDOM_STATE + state["round"])
                state["centers"] = new
                state["labels"], inertia = assign_points(points, new)
                state["history"].append(inertia)
                state["inertia"] = inertia
                state["round"] += 1
                if np.allclose(old, new):
                    state["converged"] = True
                    break
            state["assigned"] = False

    m1, m2 = st.columns(2)
    m1.metric("Tur", state["round"], icon=":material/repeat:")
    m2.metric("Inertia", "—" if state["inertia"] is None else format_tr_number(state["inertia"], 1), icon=":material/analytics:")
    if state["converged"]:
        st.success("Merkezler değişmedi, algoritma durdu.")

    lcol, hcol = st.columns([1.6, 1])
    with lcol:
        st.plotly_chart(_lab_plot(points, state["labels"], state["centers"], state["trails"]),
                        width="stretch", key="lab_plot")
    with hcol:
        st.markdown("**İnertia azalması**")
        if state["history"]:
            fig = go.Figure(go.Scatter(
                x=list(range(1, len(state["history"]) + 1)), y=state["history"],
                mode="lines+markers", line=dict(color="#38BDF8", width=2.5), marker=dict(size=8),
                hovertemplate="Tur %{x}<br>Inertia: %{y:,.1f}<extra></extra>",
            ))
            fig.update_layout(title=dict(text="<b>Tur bazında inertia</b>", font=dict(size=12), x=0.01),
                              xaxis_title="Tur", yaxis_title="Inertia")
            st.plotly_chart(plots.theme_fig(fig, height=330, showlegend=False), width="stretch", key="lab_inertia")
        else:
            st.caption("İlk güncellemeden sonra grafik oluşur.")


def render_playlist(
    df: pd.DataFrame,
    pca_coords: np.ndarray,
    labels: np.ndarray,
    cluster_names: dict,
    features: list,
    scaler,
    pca_model,
    target_features: tuple = ("energy", "valence"),
    feature_labels: Optional[dict] = None,
    target_title: str = "Ruh hâli çalma listesi",
    dataset_id: str = "muzik",
    item_name: str = "Kayıt",
    group_name: str = "Grup",
):
    """Sekme: hedef özellik değerlerine en yakın kayıtları listeler ve CSV indirir."""
    feat1, feat2 = target_features
    if not all(c in df.columns for c in (feat1, feat2)):
        st.info(f"Bu bölüm `{feat1}` ve `{feat2}` sütunlarını gerektirir; sütunlar olmadığı için kapatıldı.")
        return

    labels_map = feature_labels or {}
    is_music = (feat1, feat2) == ("energy", "valence")
    st.subheader(str(target_title), icon=":material/my_location:")
    st.caption("Hedef değer çiftine özellik uzayında en yakın kayıtları listeler ve haritada vurgular.")

    def slider_bounds(col: str):
        lo, hi = float(df[col].min()), float(df[col].max())
        return (0.0, 1.0, 0.01) if is_music else (lo, hi, max((hi - lo) / 100, 0.001))

    lo1, hi1, step1 = slider_bounds(feat1)
    lo2, hi2, step2 = slider_bounds(feat2)
    state_prefix = f"playlist_{dataset_id}"
    e1, e2, e3 = st.columns(3)
    with e1:
        t1 = st.slider(
            labels_map.get(feat1, feat1),
            lo1,
            hi1,
            float(df[feat1].mean()),
            step1,
            key=f"{state_prefix}_{feat1}",
        )
    with e2:
        t2 = st.slider(
            labels_map.get(feat2, feat2),
            lo2,
            hi2,
            float(df[feat2].mean()),
            step2,
            key=f"{state_prefix}_{feat2}",
        )
    with e3:
        limit = st.slider("Liste uzunluğu", 10, 50, 15, key=f"{state_prefix}_limit")

    clusters = sorted(set(int(c) for c in labels))
    selected_clusters = st.multiselect(
        "Küme filtresi (boşsa tümü)", options=clusters,
        format_func=lambda c: cluster_names.get(c, f"Küme {c}"),
        key=f"{state_prefix}_clusters",
    )

    mask = np.ones(len(df), dtype=bool) if not selected_clusters else np.isin(labels, selected_clusters)
    idx = np.where(mask)[0]
    span1 = max(hi1 - lo1, 1e-9)
    span2 = max(hi2 - lo2, 1e-9)
    dist = np.hypot(
        (df[feat1].to_numpy()[idx] - t1) / span1,
        (df[feat2].to_numpy()[idx] - t2) / span2,
    )
    top_local = np.argsort(dist)[:limit]
    chosen = idx[top_local]

    result = df.iloc[chosen][["track_name", "artists"]].copy()
    result = result.rename(columns={"track_name": item_name, "artists": group_name})
    result.insert(
        2,
        "Ruh hâli" if is_music else f"{item_name} kümesi",
        [cluster_names.get(int(c), f"Küme {c}") for c in labels[chosen]],
    )
    result[labels_map.get(feat1, feat1)] = df.iloc[chosen][feat1].round(3).tolist()
    result[labels_map.get(feat2, feat2)] = df.iloc[chosen][feat2].round(3).tolist()
    result["uzaklık"] = np.round(dist[top_local], 3)

    vector = np.array(df[features].median().to_numpy(dtype=float), copy=True)
    for col, value in ((feat1, t1), (feat2, t2)):
        if col in features:
            vector[features.index(col)] = value
    target_xy = tuple(pca_model.transform(scaler.transform(vector.reshape(1, -1)))[0].tolist())

    st.plotly_chart(
        plots.scatter_map(
            df, pca_coords, labels, "Hedef",
            cluster_names=cluster_names, highlight_idx=list(chosen),
            target_xy=target_xy, variance_ratio=None, height=430,
            item_name=item_name, group_name=group_name, target_label=f"Hedef {item_name.lower()}",
        ), width="stretch", key=f"playlist_map_{dataset_id}",
    )
    st.dataframe(result, width="stretch", hide_index=True)
    csv_bytes = result.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "CSV indir",
        data=csv_bytes,
        file_name="ruh_hali_calma_listesi.csv" if is_music else f"{dataset_id}_hedef_kayitlar.csv",
        mime="text/csv",
        icon=":material/download:",
        key=f"playlist_download_{dataset_id}",
    )


@st.cache_data(show_spinner=False)
def cached_profile(df: pd.DataFrame, labels: tuple, features: tuple) -> pd.DataFrame:
    return cl.cluster_profiles(df, np.array(labels), list(features))


def render_radar(
    df: pd.DataFrame,
    labels: np.ndarray,
    features: list,
    cluster_names: dict,
    feature_labels: Optional[dict] = None,
):
    """Harita sekmesi altı: kümelerin normalize ortalama özellik profilini radarla gösterir."""
    st.subheader("Küme profili", icon=":material/radar:")
    st.caption("Özellik ortalamaları 0–1’e normalize edilir · gürültü hariç")
    profile = cached_profile(df, tuple(int(c) for c in labels), tuple(features))
    if profile.empty:
        st.info("Radar grafiği için en az bir geçerli küme gerekir.")
        return

    mode = st.radio("Görünüm", ["Hepsi üst üste", "Küme küme ayrı"], horizontal=True, key="radar_mode")
    st.plotly_chart(
        plots.radar_plot(
            profile,
            features,
            cluster_names,
            "overlay" if mode == "Hepsi üst üste" else "separate",
            feature_labels=feature_labels,
        ),
        width="stretch", key="radar_chart",
    )
    chips = "".join(
        f'<span class="chip" style="border-color:{plots.cluster_color(int(c))}66">'
        f'<span style="display:inline-block;width:8px;height:8px;border-radius:50%;'
        f'background:{plots.cluster_color(int(c))};margin-right:6px"></span>'
        f'{escape(str(cluster_names.get(int(c), f"Küme {c}")))}</span>'
        for c in profile["küme"].astype(int).tolist()
    )
    st.markdown(chips, unsafe_allow_html=True)


def render_silhouette_card(X: np.ndarray, labels: np.ndarray, algorithm: str) -> None:
    """Harita sekmesinde seçili algoritmanın silhouette skorunu metrik kartı olarak gösterir."""
    score, note = cl.cached_silhouette(X, labels)
    if score is None:
        st.metric("Silhouette", "—", icon=":material/analytics:")
        st.caption(note)
        return
    st.metric("Silhouette", f"{score:.3f}", icon=":material/analytics:")
    if score >= 0.5:
        comment = "İyi ayrışmış"
    elif score >= 0.25:
        comment = "Kısmen ayrışmış"
    elif score >= 0:
        comment = "İç içe"
    else:
        comment = "Uygun değil"
    st.caption(f"1 iyi, 0 iç içe, negatif kötü · {comment}")


@st.cache_data(show_spinner=False)
def cached_best_k(X: np.ndarray, algorithm: str) -> dict:
    return {k: cl.silhouette_for_k(X, algorithm, k) for k in range(2, 11)}


def render_best_k_finder(X: np.ndarray, algorithm: str):
    """K-means, Hierarchical ve GMM için K = 2..10 silhouette taraması yapar."""
    if algorithm == "DBSCAN":
        st.info("DBSCAN küme sayısını (K) baştan almaz; en iyi K taraması K-means, Hierarchical ve GMM içindir.")
        return
    toggle_key = f"best_k_open_{algorithm}"
    bcol, _ = st.columns([1, 2])
    with bcol:
        if st.button("En iyi K'yı bul (2–10)", key="best_k_btn", icon=":material/query_stats:", width="stretch"):
            st.session_state[toggle_key] = not st.session_state.get(toggle_key, False)
    if st.session_state.get(toggle_key):
        with st.spinner("K = 2..10 taranıyor..."):
            scores = cached_best_k(X, algorithm)
        valid = {k: v for k, v in scores.items() if v is not None}
        if not valid:
            st.warning("Silhouette skoru hesaplanamadı.")
            return
        best_k = max(valid, key=valid.get)
        st.success(f"**Önerilen K = {best_k}** · silhouette = {valid[best_k]:.3f}")
        st.plotly_chart(plots.silhouette_k_plot({algorithm: valid}), width="stretch", key="best_k_chart")


def render_outliers(
    df,
    X_scaled,
    labels,
    centers,
    pca_coords,
    algorithm,
    cluster_names,
    item_name="Kayıt",
    group_name="Grup",
):
    """Harita sekmesi altı: DBSCAN gürültülerini veya merkeze en uzak kayıtları gösterir."""
    st.subheader("Sıra dışı kayıtlar", icon=":material/warning:")
    table, note = cl.outlier_tracks(
        df, X_scaled, labels, centers, algorithm, n=10, item_name=item_name, group_name=group_name
    )
    st.caption(note)
    if table.empty:
        st.info("Gösterilecek sıra dışı kayıt bulunamadı.")
        return
    if "küme" in table.columns:
        table_display = table.copy()
        table_display["küme"] = [
            cluster_names.get(int(c), f"Küme {c}") if isinstance(c, (int, np.integer)) else c
            for c in table_display["küme"]
        ]
    else:
        table_display = table
    st.dataframe(table_display, width="stretch", hide_index=True)
    highlighted = [int(i) for i in table.index if 0 <= int(i) < len(pca_coords)]
    st.plotly_chart(
        plots.scatter_map(
            df, pca_coords, labels, algorithm,
            cluster_names=cluster_names,
            outlier_idx=highlighted,
            variance_ratio=None,
            height=400,
            item_name=item_name,
            group_name=group_name,
        ), width="stretch", key="outliers_map",
    )
