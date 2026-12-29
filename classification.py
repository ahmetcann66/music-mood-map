"""Sınıflandırıcılar, performans metrikleri, GridSearchCV ve iyileştirme analizleri."""

from itertools import combinations
from typing import Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.svm import SVC

from config import CLASSIFIER_NAMES, RANDOM_STATE


def prepare_classification(
    df: pd.DataFrame,
    X: np.ndarray,
    labels: np.ndarray,
    exclude_noise: bool = True,
    test_size: float = 0.2,
    stratify: bool = True,
) -> Tuple[Optional[dict], str]:
    """Eğitim/test bölmesi hazırlar; az örnekli sınıfları güvenle ayıklar."""
    mask = (labels >= 0) if exclude_noise else np.ones(len(labels), dtype=bool)
    indices = np.where(mask)[0]
    y_all = labels[indices].astype(int)

    unique, counts = np.unique(y_all, return_counts=True)
    rare = unique[counts < 2]
    if len(rare):
        keep = ~np.isin(y_all, rare)
        indices = indices[keep]
        y_all = y_all[keep]
        unique = np.unique(y_all)

    if len(unique) < 2:
        return None, "Sınıflandırma için en az 2 küme ve her kümede en az 2 kayıt gerekir."
    if len(indices) < 10:
        return None, "Sınıflandırma için yeterli sayıda kayıt yok (en az 10 örnek gerekir)."

    X_all = X[indices]
    test_count = int(np.ceil(len(indices) * test_size))
    use_stratify = stratify and test_count >= len(unique) and counts.min() >= 2
    idx_train, idx_test = train_test_split(
        np.arange(len(indices)),
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y_all if use_stratify else None,
    )
    message = ""
    if len(rare):
        message = f"{len(rare)} küme 2'den az örnek içerdiği için sınıflandırmadan çıkarıldı."
    return {
        "X_train": X_all[idx_train],
        "X_test": X_all[idx_test],
        "y_train": y_all[idx_train],
        "y_test": y_all[idx_test],
        "row_indices": indices,
        "train_rows": indices[idx_train],
        "test_rows": indices[idx_test],
        "classes": np.unique(y_all),
        "stratified": use_stratify,
        "message": message,
    }, message


def train_models(X_train: np.ndarray, y_train: np.ndarray, tree_depth: Optional[int] = None) -> dict:
    """Dört sınıflandırıcıyı eğitir."""
    return _fit_models(X_train, y_train, tree_depth)


def _fit_models(X_train: np.ndarray, y_train: np.ndarray, tree_depth: Optional[int]) -> dict:
    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=tree_depth, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=1),
        "SVM": SVC(kernel="rbf", random_state=RANDOM_STATE, cache_size=500),
        "Naive Bayes": GaussianNB(),
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, classes: np.ndarray) -> dict:
    """Tek model için metrikleri, karışıklık matrisini ve olasılıkları hesaplar."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=list(classes))
    try:
        probs = model.predict_proba(X_test)
    except AttributeError:
        probs = None
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "cm": cm,
        "probabilities": probs,
    }


def compare_models(models: dict, X_test: np.ndarray, y_test: np.ndarray, classes: np.ndarray) -> pd.DataFrame:
    """Dört modelin metriklerini tek tabloda toplar."""
    rows = {}
    for name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test, classes)
        rows[name] = {
            "Accuracy": metrics["accuracy"],
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1": metrics["f1"],
        }
    return pd.DataFrame.from_dict(rows, orient="index")[["Accuracy", "Precision", "Recall", "F1"]]


def feature_importances(model, features: list) -> pd.DataFrame:
    """Random Forest özellik önemlerini azalan sırada döndürür."""
    values = model.feature_importances_
    df = pd.DataFrame({"özellik": list(features), "önem": values})
    return df.sort_values("önem", ascending=False).reset_index(drop=True)


def run_grid_search(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Random Forest için 5 katlı çapraz doğrulamalı GridSearchCV çalıştırır."""
    base = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1)
    cv_before = float(cross_val_score(base, X_train, y_train, cv=5, n_jobs=1).mean())
    base.fit(X_train, y_train)
    test_before = float(accuracy_score(y_test, base.predict(X_test)))

    grid = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        {"n_estimators": [50, 100, 200], "max_depth": [3, 5, 10, None]},
        cv=5,
        scoring="accuracy",
        n_jobs=1,
    )
    grid.fit(X_train, y_train)
    best = grid.best_estimator_
    return {
        "before": {
            "params": "n_estimators=100, max_depth=None",
            "cv": cv_before,
            "test": test_before,
        },
        "after": {
            "params": ", ".join(f"{k}={v}" for k, v in grid.best_params_.items()),
            "cv": float(grid.best_score_),
            "test": float(accuracy_score(y_test, best.predict(X_test))),
        },
        "best_model": best,
    }


def overfitting_curve(
    X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray, max_depth: int = 20
) -> pd.DataFrame:
    """Decision Tree derinliğine göre eğitim ve test doğruluğunu hesaplar."""
    rows = []
    for depth in range(1, max_depth + 1):
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        model.fit(X_train, y_train)
        rows.append({
            "derinlik": depth,
            "eğitim": float(accuracy_score(y_train, model.predict(X_train))),
            "test": float(accuracy_score(y_test, model.predict(X_test))),
        })
    return pd.DataFrame(rows)


def pca_components_curve(X: np.ndarray, y: np.ndarray, test_size: float = 0.2) -> pd.DataFrame:
    """PCA bileşen sayısına göre sınıflandırma doğruluğunu hesaplar."""
    idx_train, idx_test = train_test_split(
        np.arange(len(y)), test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    rows = []
    for n_comp in range(1, X.shape[1] + 1):
        pca = PCA(n_components=n_comp, random_state=RANDOM_STATE)
        Xt = pca.fit_transform(X)
        model = RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE, n_jobs=1)
        model.fit(Xt[idx_train], y[idx_train])
        rows.append({
            "bileşen": n_comp,
            "doğruluk": float(accuracy_score(y[idx_test], model.predict(Xt[idx_test]))),
            "açıklanan_varyans": float(pca.explained_variance_ratio_.sum()),
        })
    return pd.DataFrame(rows)


def feature_selection_curve(X: np.ndarray, y: np.ndarray, features: list, test_size: float = 0.2) -> pd.DataFrame:
    """RF önem sırasına göre ilk N özellikle eğitilen modelin doğruluğunu hesaplar."""
    idx_train, idx_test = train_test_split(
        np.arange(len(y)), test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    rank_model = RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE, n_jobs=1)
    rank_model.fit(X[idx_train], y[idx_train])
    order = np.argsort(rank_model.feature_importances_)[::-1]

    rows = []
    for n_feat in range(1, X.shape[1] + 1):
        cols = order[:n_feat]
        model = rank_model if n_feat == X.shape[1] else RandomForestClassifier(
            n_estimators=50, random_state=RANDOM_STATE, n_jobs=1
        )
        if n_feat < X.shape[1]:
            model.fit(X[idx_train][:, cols], y[idx_train])
        rows.append({
            "özellik_sayısı": n_feat,
            "doğruluk": float(accuracy_score(y[idx_test], model.predict(X[idx_test][:, cols]))),
            "özellikler": ", ".join(str(features[i]) for i in cols),
        })
    return pd.DataFrame(rows)


def decision_tree_figure(model, features: list, class_names: list, visual_depth: int = 4):
    """Karar ağacını okunabilir derinlikte matplotlib figürü olarak çizer."""
    labels = [f"K{c}" if not isinstance(c, str) else c for c in class_names]
    short_features = [str(f)[:14] for f in features]
    fig, ax = plt.subplots(figsize=(14, 7), facecolor="#111C31")
    ax.set_facecolor("#111C31")
    plot_tree(
        model,
        feature_names=short_features,
        class_names=labels,
        filled=True,
        rounded=True,
        fontsize=7,
        max_depth=visual_depth,
        ax=ax,
    )
    ax.set_title(f"Karar Ağacı (görsel: ilk {visual_depth} derinlik)", color="#E6EDF7", fontsize=11, pad=10)
    fig.tight_layout()
    return fig


def predict_new_record(model, values: np.ndarray, classes: np.ndarray) -> Tuple[int, np.ndarray]:
    """Yeni kaydın özellik vektörüyle küme tahmini ve sınıf olasılıklarını döndürür."""
    x = values.reshape(1, -1)
    pred = int(model.predict(x)[0])
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(x)[0]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(x)[0]
        if scores.ndim == 0:
            probs = np.array([1 - float(scores), float(scores)])
        elif scores.ndim == 1 and len(model.classes_) == 2:
            probs = np.array([1 - float(scores[0]), float(scores[0])])
        else:
            votes = np.zeros(len(model.classes_))
            for (i, j), score in zip(combinations(range(len(model.classes_)), 2), scores):
                votes[i if score > 0 else j] += max(abs(float(score)), 0.01)
            probs = votes / votes.sum()
    else:
        probs = np.zeros(len(model.classes_))
        probs[np.where(model.classes_ == pred)[0][0]] = 1.0
    ordered = np.array([
        probs[np.where(model.classes_ == c)[0][0]] if c in model.classes_ else 0.0
        for c in classes
    ])
    return pred, ordered
