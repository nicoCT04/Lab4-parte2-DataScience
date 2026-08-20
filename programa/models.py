"""Ej 4: classification models for high cyanobacteria presence.

Three models required by the lab: Logistic Regression, Random Forest and
Gradient Boosting. All share a single, deterministic 70/30 stratified split so
comparisons (and the partner's Ej 5 evaluation) use exactly the same test set.

The split is reproducible from the seed alone, so `split(df)` returns the same
train/test partition on any machine without needing to serialize it.
"""

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

import dataset as ds

RANDOM_STATE = 42
TEST_SIZE = 0.30
CV_FOLDS = 3
SCORING = "roc_auc"      # threshold-independent; robust under class imbalance


def split(df, test_size=TEST_SIZE):
    """Deterministic stratified 70/30 split -> X_train, X_test, y_train, y_test."""
    X, y = ds.predictor_matrix(df)
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)


def model_specs():
    """name -> (estimator, param_grid). Grids kept small and interpretable.

    class_weight='balanced' is used everywhere to counter the strong class
    imbalance measured in Ej 2. Logistic Regression is wrapped with a
    StandardScaler because it is sensitive to feature scale; the tree-based
    models are not.
    """
    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                   random_state=RANDOM_STATE)),
    ])
    logreg_grid = {"clf__C": [0.1, 1.0, 10.0]}

    rf = RandomForestClassifier(class_weight="balanced", n_jobs=-1,
                                random_state=RANDOM_STATE)
    rf_grid = {
        "n_estimators": [200],
        "max_depth": [None, 12],
        "min_samples_leaf": [1, 5],
    }

    gb = HistGradientBoostingClassifier(max_iter=200, class_weight="balanced",
                                        random_state=RANDOM_STATE)
    gb_grid = {
        "learning_rate": [0.05, 0.1],
        "max_depth": [None, 6],
    }

    return {
        "Regresión Logística": (logreg, logreg_grid),
        "Random Forest": (rf, rf_grid),
        "Gradient Boosting": (gb, gb_grid),
    }


def tune(estimator, param_grid, X_train, y_train):
    """GridSearchCV over param_grid; selects by ROC-AUC on stratified CV."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(estimator, param_grid, scoring=SCORING, cv=cv,
                          n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    return search


def fit_all(df):
    """Tune and fit the three models on the shared split.

    Returns (models, X_train, X_test, y_train, y_test) where models maps
    name -> fitted best estimator.
    """
    X_train, X_test, y_train, y_test = split(df)
    models = {}
    for name, (est, grid) in model_specs().items():
        search = tune(est, grid, X_train, y_train)
        models[name] = search
    return models, X_train, X_test, y_train, y_test


if __name__ == "__main__":
    df = ds.add_target(ds.build_dataset())
    models, X_tr, X_te, y_tr, y_te = fit_all(df)
    for name, s in models.items():
        print(f"{name:22s} CV ROC-AUC={s.best_score_:.4f}  best={s.best_params_}")
