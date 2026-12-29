"""Tüm Plotly ve matplotlib grafikleri ile koyu tema yardımcıları."""

from html import escape
from typing import Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage

from config import ALGORITHM_DESCRIPTIONS, FEATURE_LABELS, FONT_FAMILY, NOISE_COLOR, PALETTE, THEME


def theme_fig(fig: go.Figure, height: int = 460, showlegend: bool = True) -> go.Figure:
    """Grafikleri uygulamanın koyu temasına uyarlar."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=THEME["plot_bg"],
        font=dict(color=THEME["text"], family=FONT_FAMILY, size=12),
        showlegend=showlegend,
        margin=dict(l=58, r=32, t=58, b=56),
        hoverlabel=dict(bgcolor="#111C31", bordercolor="#38BDF866",
                        font=dict(color="#F8FAFC", size=12, family=FONT_FAMILY)),
        legend=dict(bgcolor="rgba(15,23,42,0.86)", bordercolor="rgba(51,65,85,0.65)", borderwidth=1,
                    font=dict(size=11, color="#CBD5E1"), yanchor="top", y=1.0, xanchor="left", x=1.01),
    )
    fig.update_xaxes(
        gridcolor=THEME["grid"], zerolinecolor="rgba(148,163,184,0.18)", linecolor="rgba(51,65,85,0.65)",
        ticks="outside", tickcolor="rgba(51,65,85,0.65)", tickfont=dict(color="#94A3B8", size=11),
        title_font=dict(color="#94A3B8", size=11),
    )
    fig.update_yaxes(
        gridcolor=THEME["grid"], zerolinecolor="rgba(148,163,184,0.18)", linecolor="rgba(51,65,85,0.65)",
        ticks="outside", tickcolor="rgba(51,65,85,0.65)", tickfont=dict(color="#94A3B8", size=11),
        title_font=dict(color="#94A3B8", size=11),
    )
    return fig


def cluster_color(label: int) -> str:
    """Küme numarasına sabit renk atar; gürültü gri olur."""
    if label is None or label < 0:
        return NOISE_COLOR
    return PALETTE[int(label) % len(PALETTE)]


def _hover_text(
    df: pd.DataFrame,
    labels: np.ndarray,
    cluster_names: dict,
    probabilities=None,
    group_name: str = "Grup",
) -> list:
    """Noktalar için zengin hover metni üretir."""
    texts = []
    for i in range(len(df)):
        label = int(labels[i]) if labels is not None and labels[i] is not None else -1
        cluster_name = cluster_names.get(label, "Atanmadı") if cluster_names else f"Küme {label}"
        parts = [
            f"<b>{escape(str(df['track_name'].iloc[i]))}</b>",
            f"{escape(str(group_name))}: {escape(str(df['artists'].iloc[i]))}",
            f"Küme: {label if label >= 0 else 'Gürültü'} — {escape(str(cluster_name))}",
        ]
        if probabilities is not None:
            top = np.argsort(probabilities[i])[::-1][:3]
            bits = [
                f"{escape(str(cluster_names.get(int(c), f'Küme {c}')))}: %{probabilities[i, c] * 100:.0f}"
                for c in top
            ]
            parts.append("Aidiyet: " + ", ".join(bits))
        texts.append("<br>".join(parts))
    return texts


def scatter_map(
    df: pd.DataFrame,
    pca_coords: np.ndarray,
    labels: Optional[np.ndarray],
    algorithm: str,
    centers_2d: Optional[np.ndarray] = None,
    probabilities: Optional[np.ndarray] = None,
    cluster_names: Optional[dict] = None,
    highlight_idx: Optional[list] = None,
    outlier_idx: Optional[list] = None,
    target_xy: Optional[tuple] = None,
    target_label: Optional[str] = None,
    variance_ratio: Optional[float] = None,
    height: int = 560,
    item_name: str = "Kayıt",
    group_name: str = "Grup",
) -> go.Figure:
    """PCA haritasını kümeler, merkezler ve vurgularla çizer."""
    fig = go.Figure()
    cluster_names = cluster_names or {}
    hover = _hover_text(
        df,
        labels,
        cluster_names,
        probabilities if algorithm == "GMM" else None,
        group_name=group_name,
    )
    labels_arr = None if labels is None else np.asarray(labels)

    if labels_arr is None:
        fig.add_trace(go.Scattergl(
            x=pca_coords[:, 0], y=pca_coords[:, 1], mode="markers",
            marker=dict(size=6.5, color=NOISE_COLOR, opacity=0.75, line=dict(width=0)),
            text=hover, hovertemplate="%{text}<extra></extra>", name="Atanmadı",
        ))
    else:
        for label in sorted(set(int(c) for c in labels_arr)):
            mask = labels_arr == label
            name = "Gürültü (aykırı)" if label < 0 else cluster_names.get(label, f"Küme {label}")
            fig.add_trace(go.Scattergl(
                x=pca_coords[mask, 0], y=pca_coords[mask, 1], mode="markers",
                marker=dict(
                    size=7.5 if label >= 0 else 6,
                    color=cluster_color(label),
                    opacity=0.86 if label >= 0 else 0.55,
                    line=dict(width=0.5, color="#0B1120"),
                ),
                text=[hover[i] for i in np.where(mask)[0]],
                hovertemplate="%{text}<extra></extra>",
                name=name,
            ))

    if centers_2d is not None and len(centers_2d) and algorithm != "DBSCAN":
        fig.add_trace(go.Scatter(
            x=centers_2d[:, 0], y=centers_2d[:, 1], mode="markers",
            marker=dict(symbol="x", size=18, color="#FFFFFF", line=dict(color="#0B1120", width=3)),
            name="Küme merkezi", hovertemplate="Küme merkezi<extra></extra>",
        ))

    if outlier_idx:
        idx = list(outlier_idx)
        fig.add_trace(go.Scatter(
            x=pca_coords[idx, 0], y=pca_coords[idx, 1], mode="markers",
            marker=dict(size=23, color="rgba(0,0,0,0)", line=dict(color="#FDE047", width=2.4)),
            text=[hover[i] for i in idx], hovertemplate="%{text}<extra></extra>",
            name="Sıra dışı kayıt", showlegend=True,
        ))

    if highlight_idx:
        idx = list(highlight_idx)
        fig.add_trace(go.Scatter(
            x=pca_coords[idx, 0], y=pca_coords[idx, 1], mode="markers",
            marker=dict(size=11, color="#FBBF24", line=dict(color="#FFFFFF", width=1.5)),
            text=[hover[i] for i in idx], hovertemplate="%{text}<extra></extra>",
            name="Vurgulanan kayıtlar",
        ))

    if target_xy is not None:
        target_name = target_label or f"Hedef {item_name.lower()}"
        fig.add_trace(go.Scatter(
            x=[target_xy[0]], y=[target_xy[1]], mode="markers",
            marker=dict(symbol="star", size=24, color="#FDE047", line=dict(color="#070B14", width=1.5)),
            name=target_name, hovertemplate=f"{escape(str(target_name))}<extra></extra>",
        ))

    x_title = "PCA 1"
    y_title = "PCA 2"
    if variance_ratio is not None:
        x_title += f"  (%{variance_ratio * 100:.1f} toplam varyans)"
    fig.update_layout(
        title=dict(
            text=f"<b>{escape(str(algorithm))}</b> · PCA {escape(str(item_name).lower())} haritası",
            font=dict(size=15, color="#F8FAFC"),
            x=0.01,
        ),
        xaxis_title=x_title, yaxis_title=y_title,
        legend=dict(orientation="v", yanchor="top", y=1.0, xanchor="left", x=1.01),
    )
    return theme_fig(fig, height=height)


def scatter_3d_map(
    df: pd.DataFrame,
    labels: Optional[np.ndarray],
    cluster_names: Optional[dict],
    x_col: str,
    y_col: str,
    z_col: str,
    feature_labels: Optional[dict] = None,
    item_name: str = "Kayıt",
    height: int = 620,
) -> go.Figure:
    """Aktif veri setinin gerçek sayısal sütunlarıyla etkileşimli 3B harita çizer."""
    fig = go.Figure()
    labels_arr = None if labels is None else np.asarray(labels)
    labels_map = feature_labels or {}
    names = cluster_names or {}

    lx = escape(str(labels_map.get(x_col, x_col)))
    ly = escape(str(labels_map.get(y_col, y_col)))
    lz = escape(str(labels_map.get(z_col, z_col)))
    safe_text = df["track_name"].astype(str).map(escape) + "<br>" + df["artists"].astype(str).map(escape)
    if labels_arr is None:
        fig.add_trace(go.Scatter3d(
            x=df[x_col], y=df[y_col], z=df[z_col],
            mode="markers",
            marker=dict(size=3.5, color=NOISE_COLOR, opacity=0.72),
            text=safe_text,
            hovertemplate="%{text}<br>"
                           f"{lx}: %{{x}}<br>{ly}: %{{y}}<br>{lz}: %{{z}}<extra></extra>",
        ))
    else:
        for label in sorted(set(int(c) for c in labels_arr)):
            mask = labels_arr == label
            segment_name = "Gürültü (aykırı)" if label < 0 else names.get(label, f"Küme {label}")
            fig.add_trace(go.Scatter3d(
                x=df.loc[mask, x_col],
                y=df.loc[mask, y_col],
                z=df.loc[mask, z_col],
                mode="markers",
                marker=dict(
                    size=4.2 if label >= 0 else 3.2,
                    color=cluster_color(label),
                    opacity=0.78 if label >= 0 else 0.42,
                ),
                name=segment_name,
                text=safe_text.to_numpy()[mask],
                hovertemplate="%{text}<br>"
                               f"{lx}: %{{x}}<br>{ly}: %{{y}}<br>{lz}: %{{z}}<br>"
                               f"Segment: {escape(str(segment_name))}<extra></extra>",
            ))

    fig.update_layout(
        title=dict(
            text=f"<b>3B veri evreni</b> · {escape(str(item_name))}",
            font=dict(size=15, color="#F8FAFC"),
            x=0.01,
        ),
        scene=dict(
            bgcolor="rgba(0,0,0,0)",
            xaxis=dict(title=labels_map.get(x_col, x_col), gridcolor="rgba(148,163,184,0.14)",
                       backgroundcolor="rgba(15,23,42,0.35)", color="#CBD5E1"),
            yaxis=dict(title=labels_map.get(y_col, y_col), gridcolor="rgba(148,163,184,0.14)",
                       backgroundcolor="rgba(15,23,42,0.35)", color="#CBD5E1"),
            zaxis=dict(title=labels_map.get(z_col, z_col), gridcolor="rgba(148,163,184,0.14)",
                       backgroundcolor="rgba(15,23,42,0.35)", color="#CBD5E1"),
        ),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=THEME["plot_bg"],
        font=dict(color=THEME["text"], family=FONT_FAMILY, size=12),
        legend=dict(
            bgcolor="rgba(15,23,42,0.88)",
            bordercolor="rgba(51,65,85,0.65)",
            borderwidth=1,
        ),
        margin=dict(l=20, r=20, t=58, b=20),
    )
    return fig


def membership_bar(
    probabilities: np.ndarray,
    cluster_names: dict,
    algorithm: str,
    row_index: int,
) -> go.Figure:
    """Seçili kaydın küme aidiyet yüzdelerini yatay bar olarak çizer."""
    n = len(probabilities)
    values = probabilities * 100
    names = [cluster_names.get(c, f"Küme {c}") for c in range(n)]
    order = np.argsort(values)[::-1]
    colors = [cluster_color(c) for c in order]
    fig = go.Figure(go.Bar(
        x=values[order], y=[names[c] for c in order], orientation="h",
        marker=dict(color=colors, line=dict(color="#0B1120", width=1)),
        text=[f"%{v:.1f}" for v in values[order]], textposition="outside",
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        title=dict(
            text="<b>Yumuşak atama (GMM)</b> · her kümeye aidiyet yüzdesi"
            if algorithm == "GMM" else "<b>Katı atama (K-means)</b> · tek kümeye %100",
            font=dict(size=13), x=0.01,
        ),
        xaxis_title="Aidiyet (%)", xaxis_range=[0, 108],
        margin=dict(l=150, r=45, t=55, b=45),
    )
    return theme_fig(fig, height=max(230, 48 * n + 90), showlegend=False)


def comparison_grid(
    pca_coords: np.ndarray,
    results: dict,
) -> go.Figure:
    """Dört algoritmayı aynı PCA haritasında 2x2 alt grafikte karşılaştırır."""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            f"<b>K-means</b> · {results['K-means']['n_clusters']} küme<br>"
            f"<span style='font-size:10px;color:#93A4BF'>{ALGORITHM_DESCRIPTIONS['K-means']}</span>",
            f"<b>Hierarchical</b> · {results['Hierarchical']['n_clusters']} küme<br>"
            f"<span style='font-size:10px;color:#93A4BF'>{ALGORITHM_DESCRIPTIONS['Hierarchical']}</span>",
            f"<b>DBSCAN</b> · {results['DBSCAN']['n_clusters']} küme, "
            f"{results['DBSCAN']['noise_count']} gürültü<br>"
            f"<span style='font-size:10px;color:#93A4BF'>{ALGORITHM_DESCRIPTIONS['DBSCAN']}</span>",
            f"<b>GMM</b> · {results['GMM']['n_clusters']} küme<br>"
            f"<span style='font-size:10px;color:#93A4BF'>{ALGORITHM_DESCRIPTIONS['GMM']}</span>",
        ],
        horizontal_spacing=0.09, vertical_spacing=0.20,
    )
    positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
    for (name, res), (row, col) in zip(results.items(), positions):
        labels = np.asarray(res["labels"])
        for label in sorted(set(int(c) for c in labels)):
            mask = labels == label
            fig.add_trace(go.Scattergl(
                x=pca_coords[mask, 0], y=pca_coords[mask, 1], mode="markers",
                marker=dict(size=5.5, color=cluster_color(label), opacity=0.82 if label >= 0 else 0.4,
                            line=dict(width=0)),
                showlegend=False, hoverinfo="skip",
            ), row=row, col=col)
        centers = res.get("centers_2d")
        if centers is not None and len(centers) and name != "DBSCAN":
            fig.add_trace(go.Scatter(
                x=centers[:, 0], y=centers[:, 1], mode="markers",
                marker=dict(symbol="x", size=13, color="#FFFFFF", line=dict(color="#0B1120", width=2)),
                showlegend=False, hoverinfo="skip",
            ), row=row, col=col)

    fig.update_annotations(font=dict(size=12, color="#E6EDF7"), xanchor="left", xshift=10, yshift=-6)
    fig.update_layout(title=dict(text="<b>Dört kümeleme algoritması · aynı veri, aynı PCA izdüşümü</b>",
                                 font=dict(size=15), x=0.01))
    return theme_fig(fig, height=700, showlegend=False)


def confusion_heatmap(cm: np.ndarray, class_labels: list) -> go.Figure:
    """Karışıklık matrisini etiketli ısı haritası olarak çizer."""
    fig = go.Figure(go.Heatmap(
        z=cm, x=[str(c) for c in class_labels], y=[str(c) for c in class_labels],
        colorscale=[[0, "#111C31"], [0.5, "#1E4E79"], [1, "#38BDF8"]],
        text=cm, texttemplate="%{text}", textfont=dict(size=11, color="#FFFFFF"),
        showscale=False, hovertemplate="Gerçek: %{y}<br>Tahmin: %{x}<br>Sayı: %{z}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="<b>Confusion Matrix</b>", font=dict(size=13), x=0.01),
        xaxis_title="Tahmin edilen küme", yaxis_title="Gerçek küme",
        xaxis=dict(side="bottom"),
        margin=dict(l=95, r=30, t=55, b=65),
    )
    return theme_fig(fig, height=380, showlegend=False)


def metrics_bar(compare_df: pd.DataFrame) -> go.Figure:
    """Dört modelin dört metriğini gruplu sütun grafiğinde gösterir."""
    fig = go.Figure()
    palette = ["#38BDF8", "#34D399", "#FBBF24", "#A78BFA"]
    for i, col in enumerate(compare_df.columns):
        fig.add_trace(go.Bar(
            name=col, x=compare_df.index.tolist(), y=compare_df[col].tolist(),
            marker=dict(color=palette[i % len(palette)], line=dict(color="#0B1120", width=1)),
            text=[f"{v:.3f}" for v in compare_df[col]], textposition="outside", textfont=dict(size=9),
            hovertemplate="%{x} · " + col + ": %{y:.3f}<extra></extra>",
        ))
    fig.update_layout(
        title=dict(text="<b>Model karşılaştırması</b> · macro ortalama metrikler", font=dict(size=13), x=0.01),
        barmode="group", yaxis_range=[0, 1.12], yaxis_title="Skor",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0),
    )
    return theme_fig(fig, height=380)


def feature_importance_bar(importance_df: pd.DataFrame, feature_labels: dict) -> go.Figure:
    """Random Forest özellik önemlerini yatay sütun grafikle gösterir."""
    names = [feature_labels.get(f, f) for f in importance_df["özellik"]]
    fig = go.Figure(go.Bar(
        x=importance_df["önem"].tolist(), y=names, orientation="h",
        marker=dict(color="#38BDF8", line=dict(color="#0B1120", width=1)),
        text=[f"{v:.3f}" for v in importance_df["önem"]], textposition="outside",
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="<b>Özellik önemi</b> · Random Forest", font=dict(size=13), x=0.01),
        xaxis_title="Önem katsayısı", margin=dict(l=150, r=55, t=55, b=45),
    )
    return theme_fig(fig, height=max(260, 36 * len(names) + 85), showlegend=False)


def radar_plot(
    profile_df: pd.DataFrame,
    features: list,
    cluster_names: dict,
    mode: str = "overlay",
    feature_labels: Optional[dict] = None,
) -> go.Figure:
    """Kümelerin normalize ortalama profilini radar (polar) grafikle çizer."""
    labels = feature_labels or FEATURE_LABELS
    theta = [labels.get(f, f) for f in features] + [labels.get(features[0], features[0])]
    clusters = profile_df["küme"].astype(int).tolist()

    if mode == "overlay" or len(clusters) == 1:
        fig = go.Figure()
        for c in clusters:
            values = profile_df.loc[profile_df["küme"] == c, features].iloc[0].tolist()
            fig.add_trace(go.Scatterpolar(
                r=values + [values[0]], theta=theta, fill="toself",
                name=cluster_names.get(c, f"Küme {c}"),
                line=dict(color=cluster_color(c), width=2.2),
                fillcolor=_hex_alpha(cluster_color(c), 0.14),
                hovertemplate="%{theta}: %{r:.2f}<extra>" + escape(str(cluster_names.get(c, f"Küme {c}"))) + "</extra>",
            ))
        fig.update_layout(title=dict(text="<b>Küme profili radar grafiği</b> · hepsi üst üste", font=dict(size=13), x=0.01))
        fig.update_polars(
            radialaxis=dict(range=[0, 1], gridcolor=THEME["grid"], tickfont=dict(size=9, color=THEME["muted"])),
            angularaxis=dict(gridcolor=THEME["border"], tickfont=dict(size=10)),
            bgcolor="rgba(0,0,0,0)",
        )
        return theme_fig(fig, height=470)

    cols = min(3, len(clusters))
    rows = int(np.ceil(len(clusters) / cols))
    fig = make_subplots(rows=rows, cols=cols, specs=[[{"type": "polar"}] * cols for _ in range(rows)],
                        subplot_titles=[cluster_names.get(c, f"Küme {c}") for c in clusters],
                        horizontal_spacing=0.12, vertical_spacing=0.18)
    for idx, c in enumerate(clusters):
        r, col = idx // cols + 1, idx % cols + 1
        values = profile_df.loc[profile_df["küme"] == c, features].iloc[0].tolist()
        fig.add_trace(go.Scatterpolar(
            r=values + [values[0]], theta=theta, fill="toself",
            name=cluster_names.get(c, f"Küme {c}"),
            line=dict(color=cluster_color(c), width=2.2),
            fillcolor=_hex_alpha(cluster_color(c), 0.18),
            showlegend=False, hovertemplate="%{theta}: %{r:.2f}<extra></extra>",
        ), row=r, col=col)
        fig.update_polars(dict(radialaxis=dict(range=[0, 1], gridcolor=THEME["grid"], tickfont=dict(size=8)),
                               angularaxis=dict(tickfont=dict(size=9))), row=r, col=col)
    fig.update_annotations(font=dict(size=11, color="#E6EDF7"))
    fig.update_layout(title=dict(text="<b>Küme profili radar grafiği</b> · küme küme", font=dict(size=13), x=0.01))
    return theme_fig(fig, height=max(400, 330 * rows), showlegend=False)


def _hex_alpha(color: str, alpha: float) -> str:
    color = color.lstrip("#")
    r, g, b = (int(color[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def silhouette_k_plot(scores_by_algo: dict) -> go.Figure:
    """K = 2..10 için silhouette skorlarını algoritmalara göre çizger."""
    fig = go.Figure()
    colors = {"K-means": "#38BDF8", "Hierarchical": "#A78BFA", "GMM": "#34D399"}
    for algo, scores in scores_by_algo.items():
        ks = sorted(scores)
        fig.add_trace(go.Scatter(
            x=ks, y=[scores[k] for k in ks], mode="lines+markers",
            name=algo, line=dict(color=colors.get(algo, "#FBBF24"), width=2.6),
            marker=dict(size=8),
            hovertemplate=f"{algo}<br>K=%{{x}}<br>Silhouette: %{{y:.3f}}<extra></extra>",
        ))
    fig.update_layout(
        title=dict(text="<b>En iyi K analizi</b> · silhouette skoru", font=dict(size=13), x=0.01),
        xaxis_title="Küme sayısı (K)", yaxis_title="Silhouette skoru",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0),
    )
    return theme_fig(fig, height=380)


def line_plot(
    df: pd.DataFrame,
    x: str,
    series: list,
    title: str,
    x_title: str,
    y_title: str = "Doğruluk",
    height: int = 360,
) -> go.Figure:
    """Genel amaçlı çok serili çizgi grafiği."""
    fig = go.Figure()
    colors = ["#34D399", "#38BDF8", "#FBBF24", "#A78BFA"]
    for i, (col, name) in enumerate(series):
        fig.add_trace(go.Scatter(
            x=df[x], y=df[col], mode="lines+markers", name=name,
            line=dict(color=colors[i % len(colors)], width=2.5), marker=dict(size=6),
            hovertemplate=f"{name}<br>{x_title}: %{{x}}<br>{y_title}: %{{y:.3f}}<extra></extra>",
        ))
    fig.update_layout(title=dict(text=f"<b>{title}</b>", font=dict(size=13), x=0.01),
                      xaxis_title=x_title, yaxis_title=y_title,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0))
    return theme_fig(fig, height=height)


def dendrogram_figure(X_subset: np.ndarray, labels_subset: pd.Series, n_clusters: int, linkage_method: str):
    """En fazla 100 kayıtlık örnek için koyu temalı dendrogram çizer."""
    Z = scipy_linkage(X_subset, method=linkage_method)
    cut = Z[-(n_clusters - 1), 2] if n_clusters > 1 and len(Z) >= n_clusters - 1 else None
    fig, ax = plt.subplots(figsize=(13, 4.2), facecolor="#0F172A")
    ax.set_facecolor("#0F172A")
    dendrogram(
        Z, labels=[str(v)[:22] for v in labels_subset.tolist()],
        color_threshold=cut, above_threshold_color="#7C8DA6",
        leaf_font_size=7, ax=ax,
    )
    if cut is not None:
        ax.axhline(cut, color="#38BDF8", linestyle="--", linewidth=1.4, label=f"{n_clusters} küme kesimi")
        ax.legend(loc="upper right", facecolor="#162036", edgecolor="#334155", labelcolor="#F1F5F9", fontsize=8)
    ax.tick_params(colors="#94A3B8")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.set_title("Hierarchical Clustering · Dendrogram (örnek)", color="#F1F5F9", fontsize=11)
    plt.xticks(rotation=60, ha="right", color="#94A3B8")
    fig.tight_layout()
    return fig
