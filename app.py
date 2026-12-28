"""Müzik Ruh Hâli Haritası · Streamlit giriş noktası ve sekmeler."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import classification as cf
import clustering as cl
import data_utils as du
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
    page_title="Müzik Ruh Hâli Haritası",
    page_icon="🎵",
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


def render_header(source_label: str, is_demo: bool) -> None:
    """Üst başlık ve veri kaynağı bilgisi."""
    st.markdown('<div class="mood-title">Müzik Ruh Hâli Haritası</div>', unsafe_allow_html=True)
    st.caption(f"Şarkıları ses özelliklerine göre kümele ve sınıflandır · Kaynak: **{source_label}** · Çevrimdışı")
    if is_demo:
        st.warning("Demo verisi kullanılıyor · `data/tracks.csv` ekle veya kenar çubuğundan CSV yükle.")


def render_sidebar(raw_df: pd.DataFrame, source_label: str, uploaded_features=None):
    """Ortak özellik ve algoritma ayarlarını kenar çubuğunda toplar."""
    st.sidebar.markdown("## ⚙️ Ayarlar")
    st.sidebar.caption(f"{source_label} · {len(raw_df):,} satır")

    if uploaded_features:
        features = list(uploaded_features)
    else:
        candidates = du.available_features(raw_df) or list(FEATURE_COLUMNS)
        defaults = [c for c in FEATURE_COLUMNS if c in candidates] or candidates
        features = st.sidebar.multiselect(
            "Özellikler", options=candidates, default=defaults,
            format_func=lambda c: FEATURE_LABELS.get(c, c),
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
        params["eps"] = st.sidebar.slider("eps (ε)", 0.1, 3.0, 1.2, 0.1)
        params["min_samples"] = st.sidebar.slider("min_samples", 2, 20, 8)
    elif algorithm == "GMM":
        params["n_components"] = st.sidebar.slider("Bileşen sayısı", 2, 10, 5)
        params["covariance_type"] = st.sidebar.selectbox("Covariance type", COVARIANCE_OPTIONS, index=0)

    st.sidebar.caption("Özellikler `StandardScaler` ile ölçeklenir, PCA ile 2 boyuta indirilir.")
    return features, algorithm, params


def get_mood_names(labels: np.ndarray, df: pd.DataFrame, features: list, signature: str) -> dict:
    """Otomatik ruh hâli adlarını kullanıcı düzenlemeleriyle birleştirir."""
    auto = cl.suggest_mood_names(labels, df, features)
    key = f"mood_overrides_{signature}"
    overrides = st.session_state.get(key, {})
    return {**auto, **overrides}


def render_mood_editor(labels: np.ndarray, mood_names: dict, signature: str) -> dict:
    """Küme adlarını kullanıcının düzenlemesine izin verir."""
    key = f"mood_overrides_{signature}"
    clusters = sorted(set(int(c) for c in labels))
    with st.expander("🏷️ Küme ruh hâli adlarını düzenle", expanded=False):
        st.caption("Otomatik öneriler enerji, neşe ve akustiklik ortalamalarına göre üretilir.")
        cols = st.columns(2)
        edits = {}
        for i, c in enumerate(clusters):
            with cols[i % 2]:
                label = "Gürültü (aykırı)" if c < 0 else f"Küme {c}"
                edits[c] = st.text_input(label, value=mood_names.get(c, label), key=f"{key}_{c}")
        if st.button("Otomatik adlara dön", key=f"reset_{key}"):
            st.session_state.pop(key, None)
            st.rerun()
        else:
            st.session_state[key] = edits
    return {**mood_names, **st.session_state.get(key, {})}


def tab_map(df, X, pca_coords, variance_ratio, result, algorithm, mood_names, features, signature):
    """Sekme 1: etkileşimli PCA haritası, aidiyet, benzer şarkılar, radar, silhouette ve sıra dışı şarkılar."""
    labels = result["labels"]
    centers = result["centers"]
    pca_model = du.fit_pca(X, 2)
    centers_2d = pca_model.transform(centers) if centers is not None and len(centers) else None

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Şarkı", f"{len(df):,}")
    c2.metric("Küme", result["n_clusters"])
    c3.metric("Gürültü", f"{result['noise_count']:,}" if algorithm == "DBSCAN" else "—")
    c4.metric("Açıklanan varyans", f"%{variance_ratio * 100:.1f}")
    with c5:
        extras.render_silhouette_card(X, labels, algorithm)

    if result["note"]:
        st.info(result["note"])
    if algorithm == "DBSCAN" and result["n_clusters"] == 0:
        st.warning("Hiç küme bulunamadı. `eps` artırın veya `min_samples` azaltın.")

    st.plotly_chart(
        plots.scatter_map(
            df, pca_coords, labels, algorithm,
            centers_2d=centers_2d,
            probabilities=result["probabilities"],
            mood_names=mood_names,
            target_xy=st.session_state.get("new_song_pca"),
            variance_ratio=variance_ratio,
        ),
        width="stretch",
        key="map_main",
    )

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown('<div class="section-title">Seçili şarkı · küme aidiyeti</div>', unsafe_allow_html=True)
        options = [f"{row.track_name} — {row.artists}" for row in df.itertuples(index=False)]
        chosen = st.selectbox("Şarkı seçin", options=range(len(df)), format_func=lambda i: options[i], index=0)
        probs = result["probabilities"]
        if algorithm == "GMM" and probs is not None:
            st.plotly_chart(plots.membership_bar(probs[chosen], mood_names, "GMM", chosen), width="stretch", key="membership_gmm")
            st.caption("GMM: yumuşak atama (olasılık) · K-means: tek kümeye %100 atama.")
        elif algorithm == "K-means":
            hard = np.zeros(result["n_clusters"])
            hard[int(labels[chosen])] = 1.0
            st.plotly_chart(plots.membership_bar(hard, mood_names, "K-means", chosen), width="stretch", key="membership_kmeans")
            st.caption("K-means: katı atama · GMM: birden fazla kümeye olasılıklı atama.")
        else:
            st.info(f"{mood_names.get(int(labels[chosen]), f'Küme {int(labels[chosen])}')} · katı atama (olasılık yok).")

    with right:
        st.markdown('<div class="section-title">Benzer şarkılar</div>', unsafe_allow_html=True)
        st.caption("Ölçeklenmiş özellik uzayında en yakın 5 şarkı")
        st.dataframe(cl.nearest_tracks(df, X, chosen, 5), width="stretch", hide_index=True)

    render_mood_editor(labels, mood_names, signature)

    st.divider()
    st.markdown('<div class="section-title">Ek analizler</div>', unsafe_allow_html=True)
    rcol, ocol = st.columns([1.25, 1])
    with rcol:
        extras.render_radar(df, labels, features, mood_names)
    with ocol:
        extras.render_outliers(df, X, labels, centers, pca_coords, algorithm, mood_names)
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
    st.caption("100 şarkı örneğinde kümelerin birleşme ağacı; kesikli çizgi küme sayısını gösterir.")
    n_sub = min(MAX_DENDROGRAM_ROWS, len(df))
    idx = np.sort(np.random.default_rng(RANDOM_STATE).choice(len(df), size=n_sub, replace=False))
    n_clusters_dendro = min(results["Hierarchical"]["n_clusters"], n_sub)
    st.pyplot(plots.dendrogram_figure(
        X[idx], df.iloc[idx]["track_name"], n_clusters_dendro, all_params["Hierarchical"]["linkage"]
    ), width="stretch")


def tab_classification(df, X, labels, features, mood_names, algorithm, scaler):
    """Sekme 3: dört sınıflandırıcı, metrikler, karar ağacı ve yeni şarkı tahmini."""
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
    class_names = [mood_names.get(int(c), f"Küme {c}") for c in classes]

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
        st.plotly_chart(plots.feature_importance_bar(cf.feature_importances(models["Random Forest"], features), FEATURE_LABELS),
                        width="stretch", key="rf_importance")
    with imp_cols[1]:
        st.pyplot(cf.decision_tree_figure(models["Decision Tree"], features, class_names, visual_depth=min(tree_depth, 4)),
                  width="stretch")
        st.caption(
            f"Eğitim: {cf.evaluate_model(models['Decision Tree'], prep['X_train'], prep['y_train'], classes)['accuracy']:.3f} · "
            f"Test: {compare_df.loc['Decision Tree', 'Accuracy']:.3f}"
        )

    st.divider()
    with st.expander("🎯 Yeni şarkı tahmini", expanded=True):
        model_name = st.selectbox("Model", CLASSIFIER_NAMES, index=1)
        input_cols = st.columns(3)
        values = []
        for i, feat in enumerate(features):
            series = df[feat]
            lo, hi = float(series.min()), float(series.max())
            default = float(series.mean())
            step = max((hi - lo) / 100, 0.001)
            with input_cols[i % 3]:
                values.append(st.slider(FEATURE_LABELS.get(feat, feat), lo, hi, default, step))

        pred, probs = cf.predict_new_song(models[model_name], np.array(values, dtype=float), classes)
        new_vector = scaler.transform(np.array(values, dtype=float).reshape(1, -1))
        st.session_state["new_song_pca"] = tuple(du.fit_pca(X, 2).transform(new_vector)[0].tolist())

        pcol1, pcol2 = st.columns([0.9, 1.3])
        with pcol1:
            st.success(f"**Tahmin:** {mood_names.get(int(pred), f'Küme {int(pred)}')} · {model_name}")
            st.caption("Harita sekmesinde ★ ile işaretlenir.")
        with pcol2:
            prob_df = pd.DataFrame({
                "Ruh hâli": [mood_names.get(int(c), f"Küme {c}") for c in classes],
                "Olasılık": probs,
                "Küme": classes,
            }).sort_values("Olasılık", ascending=False)
            fig = plots.theme_fig(
                go.Figure(go.Bar(
                    x=prob_df["Olasılık"] * 100, y=prob_df["Ruh hâli"], orientation="h",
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


def tab_about():
    """Sekme 5: proje özeti ve ders konularıyla eşleşme tablosu."""
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Projenin amacı</div>', unsafe_allow_html=True)
    st.write(
        "Şarkıları ses özelliklerine göre 4 kümeleme algoritmasıyla gruplar, kümeleri sınıflandırıcı "
        "için etiket olarak kullanır ve sonuçları PCA haritası ile metriklerle gösterir. "
        "Tamamen çevrimdışı çalışır; ağ isteği yapmaz."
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
        ("Sıra dışı şarkılar", "DBSCAN: gürültü ve aykırı değer tespiti"),
        ("Radar grafiği ve çalma listesi", "Kümelemenin kullanım alanları: segmentasyon"),
        ("Silhouette skoru ve en iyi K", "Ders dışı ek: kümeleme sonucunu ölçme"),
    ], columns=["Uygulamadaki özellik", "Ders konusu"]), width="stretch", hide_index=True)


def main():
    uploaded = extras.upload_sidebar()
    if uploaded:
        raw_df = du.prepare_uploaded_data(
            uploaded["raw"], uploaded["features"], uploaded["name_col"], uploaded["artist_col"]
        )
        source_label, is_demo, uploaded_features = uploaded["source_label"], False, uploaded["features"]
    else:
        raw_df, source_label, is_demo = du.load_default_data()
        uploaded_features = None
    features, algorithm, params = render_sidebar(raw_df, source_label, uploaded_features)
    render_header(source_label, is_demo)

    clean_df, missing, duplicates = du.clean_data(raw_df, features)
    if missing or duplicates:
        st.info(f"Temizleme: {missing} eksik değerli satır ve {duplicates} yinelenen şarkı kaldırıldı.")
    if len(clean_df) < 10:
        st.error("Temizleme sonrası yeterli şarkı kalmadı. Farklı bir CSV veya özellik seçin.")
        st.stop()

    df = du.sample_rows(clean_df, MAX_MAIN_ROWS)
    if len(clean_df) > MAX_MAIN_ROWS:
        st.info(f"Hız için {len(clean_df):,} şarkıdan rastgele {MAX_MAIN_ROWS:,} satır örneklendi (random_state=42).")

    X = du.scale_features(df, tuple(features))
    scaler = du.get_scaler(df, tuple(features))
    pca_coords, variance_ratio, _ = du.compute_pca(X, 2)

    param_sig = tuple(sorted(params.items()))
    result = cached_clustering(X, algorithm, param_sig, MAX_HIERARCHICAL_ROWS)
    signature = f"{source_label}|{algorithm}|{param_sig}|{tuple(features)}"
    mood_names = get_mood_names(result["labels"], df, features, signature)

    tabs = st.tabs([
        "🗺️ Harita",
        "⚖️ Algoritma Karşılaştırma",
        "🤖 Sınıflandırma",
        "🚀 İyileştirme",
        "🧪 K-means Laboratuvarı",
        "🎧 Çalma Listesi",
        "ℹ️ Hakkında",
    ])
    with tabs[0]:
        tab_map(df, X, pca_coords, variance_ratio, result, algorithm, mood_names, features, signature)
    with tabs[1]:
        tab_comparison(df, X, pca_coords, params, algorithm, MAX_HIERARCHICAL_ROWS)
    with tabs[2]:
        tab_classification(df, X, result["labels"], features, mood_names, algorithm, scaler)
    with tabs[3]:
        tab_improvement(df, X, result["labels"], features)
    with tabs[4]:
        extras.render_kmeans_lab(df, pca_coords, variance_ratio, signature)
    with tabs[5]:
        extras.render_playlist(df, pca_coords, result["labels"], mood_names, features, scaler, du.fit_pca(X, 2), signature)
    with tabs[6]:
        tab_about()


if __name__ == "__main__":
    main()
