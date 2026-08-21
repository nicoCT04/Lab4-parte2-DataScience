"""Exercises 5-9: evaluation, spatial/temporal validation and explanation."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold

import dataset as ds

OUT_DIR = ds.OUT_DIR
BLOCK_SIZE = 1000
RANDOM_STATE = 42
LAKE_LABELS = {"amatitlan": "Amatitlán", "atitlan": "Atitlán"}


def estimator(model):
    """Return the fitted estimator whether input is GridSearchCV or estimator."""
    return model.best_estimator_ if hasattr(model, "best_estimator_") else model


def metric_row(name, y_true, probability, threshold=0.5, **extra):
    prediction = (np.asarray(probability) >= threshold).astype("int8")
    row = {
        "model": name,
        "accuracy": accuracy_score(y_true, prediction),
        "precision": precision_score(y_true, prediction, zero_division=0),
        "recall": recall_score(y_true, prediction, zero_division=0),
        "f1": f1_score(y_true, prediction, zero_division=0),
        "f2": fbeta_score(y_true, prediction, beta=2, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probability) if len(np.unique(y_true)) > 1 else np.nan,
        "pr_auc": average_precision_score(y_true, probability) if len(np.unique(y_true)) > 1 else np.nan,
        "tn": confusion_matrix(y_true, prediction, labels=[0, 1])[0, 0],
        "fp": confusion_matrix(y_true, prediction, labels=[0, 1])[0, 1],
        "fn": confusion_matrix(y_true, prediction, labels=[0, 1])[1, 0],
        "tp": confusion_matrix(y_true, prediction, labels=[0, 1])[1, 1],
    }
    row.update(extra)
    return row


def evaluate_random(models, X_test, y_test):
    rows = []
    for name, model in models.items():
        probability = estimator(model).predict_proba(X_test)[:, 1]
        rows.append(metric_row(name, y_test, probability, validation="Aleatoria 70/30"))
    return pd.DataFrame(rows).sort_values("f2", ascending=False).reset_index(drop=True)


def plot_confusion_matrices(models, X_test, y_test, out_path=None):
    fig, axes = plt.subplots(1, len(models), figsize=(15, 4.2))
    for ax, (name, model) in zip(axes, models.items()):
        pred = estimator(model).predict(X_test)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, f"{value:,}", ha="center", va="center",
                    color="white" if value > cm.max() / 2 else "black")
        ax.set(title=name, xlabel="Predicción", ylabel="Clase real",
               xticks=[0, 1], yticks=[0, 1])
    fig.suptitle("Matrices de confusión — prueba aleatoria")
    fig.tight_layout()
    path = Path(out_path or OUT_DIR / "ej5_matrices_confusion.png")
    fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


def choose_best(random_metrics):
    """Prioritize F2: missing a bloom is costlier than a false alarm."""
    return random_metrics.sort_values(["f2", "recall", "roc_auc"], ascending=False).iloc[0]["model"]


def add_spatial_blocks(df, block_size=BLOCK_SIZE):
    result = df.copy()
    origins = result.groupby("lake")[["x_utm", "y_utm"]].min()
    x0 = result["lake"].map(origins["x_utm"])
    y0 = result["lake"].map(origins["y_utm"])
    result["block_x"] = np.floor((result["x_utm"] - x0) / block_size).astype("int16")
    result["block_y"] = np.floor((result["y_utm"] - y0) / block_size).astype("int16")
    result["spatial_block"] = (result["lake"] + "_" + result["block_x"].astype(str) +
                               "_" + result["block_y"].astype(str))
    return result


def block_summary(blocked):
    return (blocked.groupby(["lake", "spatial_block"], as_index=False)
            .size().rename(columns={"size": "observations"}))


def plot_blocks(blocked, out_path=None):
    lakes = sorted(blocked["lake"].unique())
    fig, axes = plt.subplots(1, len(lakes), figsize=(14, 6))
    for ax, lake in zip(axes, lakes):
        group = blocked[blocked["lake"] == lake]
        codes = pd.Categorical(group["spatial_block"]).codes
        ax.scatter(group["x_utm"], group["y_utm"], c=codes, cmap="tab20",
                   s=3, alpha=.55, rasterized=True)
        for x in np.arange(group.x_utm.min(), group.x_utm.max() + BLOCK_SIZE, BLOCK_SIZE):
            ax.axvline(x, color="black", lw=.25, alpha=.25)
        for y in np.arange(group.y_utm.min(), group.y_utm.max() + BLOCK_SIZE, BLOCK_SIZE):
            ax.axhline(y, color="black", lw=.25, alpha=.25)
        ax.set(title=f"{LAKE_LABELS[lake]}: {group.spatial_block.nunique()} bloques",
               xlabel="UTM Este (m)", ylabel="UTM Norte (m)", aspect="equal")
    fig.suptitle("Bloques espaciales de 1 km × 1 km (EPSG:32615)")
    fig.tight_layout()
    path = Path(out_path or OUT_DIR / "ej6_bloques_espaciales.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def spatial_validation(models, blocked, n_splits=5):
    X, y = ds.predictor_matrix(blocked)
    groups = blocked["spatial_block"]
    splitter = GroupKFold(n_splits=n_splits)
    rows = []
    for name, model in models.items():
        probability = np.full(len(blocked), np.nan)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups), 1):
            fitted = clone(estimator(model)).fit(X.iloc[train_idx], y.iloc[train_idx])
            probability[test_idx] = fitted.predict_proba(X.iloc[test_idx])[:, 1]
        rows.append(metric_row(name, y, probability, validation="GroupKFold espacial"))
    return pd.DataFrame(rows).sort_values("f2", ascending=False).reset_index(drop=True)


def temporal_split(df, test_dates_per_lake=3):
    test_mask = pd.Series(False, index=df.index)
    held_out = {}
    for lake, group in df.groupby("lake"):
        dates = sorted(group["date"].unique())
        selected = dates[-test_dates_per_lake:]
        held_out[lake] = [pd.Timestamp(date) for date in selected]
        test_mask.loc[group.index] = group["date"].isin(selected)
    return df.index[~test_mask], df.index[test_mask], held_out


def temporal_validation(models, df, test_dates_per_lake=3):
    train_idx, test_idx, held_out = temporal_split(df, test_dates_per_lake)
    X, y = ds.predictor_matrix(df)
    rows = []
    for name, model in models.items():
        fitted = clone(estimator(model)).fit(X.loc[train_idx], y.loc[train_idx])
        probability = fitted.predict_proba(X.loc[test_idx])[:, 1]
        rows.append(metric_row(name, y.loc[test_idx], probability,
                               validation="Temporal (últimas 3 fechas)"))
    return pd.DataFrame(rows).sort_values("f2", ascending=False).reset_index(drop=True), held_out


def cross_lake_validation(model, model_name, df):
    X, y = ds.predictor_matrix(df)
    rows = []
    experiments = [("atitlan", "amatitlan"), ("amatitlan", "atitlan")]
    for train_lake, test_lake in experiments:
        train = df["lake"] == train_lake
        test = df["lake"] == test_lake
        fitted = clone(estimator(model)).fit(X.loc[train], y.loc[train])
        probability = fitted.predict_proba(X.loc[test])[:, 1]
        rows.append(metric_row(model_name, y.loc[test], probability,
                               train_lake=train_lake, test_lake=test_lake,
                               train_positive_rate=y.loc[train].mean(),
                               test_positive_rate=y.loc[test].mean()))
    return pd.DataFrame(rows)


def explain_model(model, X_test, y_test, out_dir=OUT_DIR, sample_size=350):
    fitted = estimator(model)
    importance = permutation_importance(
        fitted, X_test, y_test, scoring="f1", n_repeats=10,
        random_state=RANDOM_STATE, n_jobs=-1)
    importance_table = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std,
    }).sort_values("importance_mean", ascending=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ordered = importance_table.sort_values("importance_mean")
    ax.barh(ordered.feature, ordered.importance_mean, xerr=ordered.importance_std,
            color="#287271", alpha=.85)
    ax.set(title="Importancia global por permutación", xlabel="Reducción de F1")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "ej8_importancia_global.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    background = shap.sample(X_test, min(100, len(X_test)), random_state=RANDOM_STATE)
    sample = shap.sample(X_test, min(sample_size, len(X_test)), random_state=RANDOM_STATE + 1)
    explainer = shap.Explainer(lambda values: fitted.predict_proba(pd.DataFrame(
        values, columns=X_test.columns))[:, 1], background, feature_names=list(X_test.columns),
        algorithm="permutation")
    explanation = explainer(sample, max_evals=2 * X_test.shape[1] + 1, silent=True)
    plt.close("all")
    shap.summary_plot(explanation.values, sample, show=False, plot_size=(8, 5))
    plt.tight_layout()
    plt.savefig(Path(out_dir) / "ej8_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    directions = []
    for i, feature in enumerate(X_test.columns):
        values = sample[feature].to_numpy()
        impacts = explanation.values[:, i]
        correlation = np.corrcoef(values, impacts)[0, 1]
        directions.append({"feature": feature, "mean_abs_shap": np.abs(impacts).mean(),
                           "value_shap_correlation": correlation,
                           "high_values_effect": ("aumentan probabilidad" if correlation > 0
                                                  else "reducen probabilidad")})
    direction_table = pd.DataFrame(directions).sort_values("mean_abs_shap", ascending=False)
    importance_table.to_csv(Path(out_dir) / "ej8_importancia.csv", index=False)
    direction_table.to_csv(Path(out_dir) / "ej8_shap_direcciones.csv", index=False)
    return importance_table, direction_table


def predictive_maps(model, df, out_dir=OUT_DIR):
    X, y = ds.predictor_matrix(df)
    mapped = add_spatial_blocks(df)
    # Out-of-fold probabilities: each pixel is predicted by a model that did
    # not see any observation from its 1-km spatial block.
    probability = np.full(len(mapped), np.nan)
    splitter = GroupKFold(n_splits=5)
    for train_idx, test_idx in splitter.split(X, y, mapped["spatial_block"]):
        fitted = clone(estimator(model)).fit(X.iloc[train_idx], y.iloc[train_idx])
        probability[test_idx] = fitted.predict_proba(X.iloc[test_idx])[:, 1]
    mapped["probability"] = probability
    mapped["prediction"] = (mapped["probability"] >= .5).astype("int8")
    mapped["error"] = np.select(
        [(y == 0) & (mapped.prediction == 0), (y == 1) & (mapped.prediction == 1),
         (y == 0) & (mapped.prediction == 1), (y == 1) & (mapped.prediction == 0)],
        [0, 1, 2, 3])
    block_errors = (mapped.groupby(["lake", "spatial_block"])
                    .agg(observations=("error", "size"), error_rate=("error", lambda x: (x >= 2).mean()),
                         false_positive_rate=("error", lambda x: (x == 2).mean()),
                         false_negative_rate=("error", lambda x: (x == 3).mean()))
                    .reset_index())
    block_errors.to_csv(Path(out_dir) / "ej9_errores_por_bloque.csv", index=False)

    probability_cmap = ListedColormap(["#313695", "#74add1", "#fdae61", "#a50026"])
    probability_norm = BoundaryNorm([0, .25, .5, .75, 1.0001], probability_cmap.N)
    error_cmap = ListedColormap(["#d9d9d9", "#1a9850", "#fdae61", "#d73027"])
    for lake, lake_data in mapped.groupby("lake"):
        peak_date = lake_data.groupby("date")["high_bloom"].mean().idxmax()
        group = lake_data[lake_data["date"] == peak_date]
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), layout="constrained")
        p = axes[0].scatter(group.x_utm, group.y_utm, c=group.probability,
                            cmap=probability_cmap, norm=probability_norm, s=8)
        axes[0].set_title("Probabilidad predicha")
        axes[1].scatter(group.x_utm, group.y_utm, c=group.high_bloom,
                        cmap=ListedColormap(["#d9d9d9", "#7b3294"]), vmin=0, vmax=1, s=8)
        axes[1].set_title("Referencia: índice Parte I")
        axes[1].legend(handles=[Patch(color="#d9d9d9", label="Baja"),
                                Patch(color="#7b3294", label="Alta")], loc="best")
        axes[2].scatter(group.x_utm, group.y_utm, c=group.error,
                        cmap=error_cmap, vmin=0, vmax=3, s=8)
        axes[2].set_title("Aciertos y errores")
        axes[2].legend(handles=[Patch(color="#d9d9d9", label="TN"),
                                Patch(color="#1a9850", label="TP"),
                                Patch(color="#fdae61", label="FP"),
                                Patch(color="#d73027", label="FN")], loc="best", ncol=2)
        for ax in axes:
            ax.set(xlabel="UTM Este", ylabel="UTM Norte", aspect="equal")
        fig.colorbar(p, ax=axes, ticks=[.125, .375, .625, .875], shrink=.8,
                     label="Muy baja | Baja | Alta | Muy alta")
        fig.suptitle(f"Mapa predictivo — {LAKE_LABELS[lake]} — {peak_date.date()}")
        fig.savefig(Path(out_dir) / f"ej9_mapa_{lake}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    mapped[["lake", "date", "x_utm", "y_utm", "probability", "prediction",
            "high_bloom", "error"]].to_csv(Path(out_dir) / "ej9_predicciones.csv", index=False)
    return mapped, block_errors
