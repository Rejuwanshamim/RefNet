"""Baseline classifiers with light, inner-CV hyper-parameter tuning.

Every baseline receives the same feature matrix (lab + other columns). Models that cannot
handle missing values get median imputation + missing-indicator columns (+ scaling where
appropriate). Gradient-boosting models use their native missing-value handling.
"""
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")


def _imp_scale(est):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                         StandardScaler(), est)


def _tuned(est, grid, seed):
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    return GridSearchCV(est, grid, scoring="roc_auc", cv=cv, n_jobs=1, error_score=0.5)


def make_baseline(name, seed=0, pos_frac=0.5):
    if name == "LR":
        return _tuned(_imp_scale(LogisticRegression(max_iter=5000)),
                      {"logisticregression__C": [0.01, 0.1, 1, 10]}, seed)
    if name == "SVM":
        return _tuned(_imp_scale(SVC(probability=True, random_state=seed)),
                      {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01]}, seed)
    if name == "kNN":
        return _tuned(_imp_scale(KNeighborsClassifier()),
                      {"kneighborsclassifier__n_neighbors": [5, 15, 31],
                       "kneighborsclassifier__weights": ["distance"]}, seed)
    if name == "MLP":
        return _tuned(_imp_scale(MLPClassifier(max_iter=600, early_stopping=False, random_state=seed)),
                      {"mlpclassifier__hidden_layer_sizes": [(64,), (64, 32)],
                       "mlpclassifier__alpha": [1e-3, 1e-1, 1.0]}, seed)
    if name == "RF":
        return _tuned(make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                    RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1)),
                      {"randomforestclassifier__min_samples_leaf": [1, 5],
                       "randomforestclassifier__max_features": ["sqrt", 0.5]}, seed)
    if name == "ET":
        return _tuned(make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                    ExtraTreesClassifier(n_estimators=300, random_state=seed, n_jobs=1)),
                      {"extratreesclassifier__min_samples_leaf": [1, 5]}, seed)
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return _tuned(XGBClassifier(n_estimators=300, subsample=0.8, colsample_bytree=0.8, n_jobs=1,
                                    random_state=seed, verbosity=0, eval_metric="logloss"),
                      {"max_depth": [2, 4], "learning_rate": [0.03, 0.1]}, seed)
    if name == "LightGBM":
        from lightgbm import LGBMClassifier
        return _tuned(LGBMClassifier(n_estimators=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                     random_state=seed, n_jobs=1, verbose=-1),
                      {"num_leaves": [7, 15], "learning_rate": [0.03, 0.1], "min_child_samples": [10]}, seed)
    if name == "CatBoost":
        from catboost import CatBoostClassifier
        return _tuned(CatBoostClassifier(iterations=300, random_seed=seed, verbose=0, thread_count=1),
                      {"depth": [4, 6], "learning_rate": [0.03, 0.1]}, seed)
    if name == "EBM":
        from interpret.glassbox import ExplainableBoostingClassifier
        from sklearn.feature_selection import VarianceThreshold
        # median imputation + indicators, then constant columns (rare flags absent from a fold) are dropped
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                             VarianceThreshold(0.0),
                             ExplainableBoostingClassifier(random_state=seed, n_jobs=1, outer_bags=4,
                                                           interactions=5, max_rounds=2000))
    raise ValueError(name)


class TabNetWrapper:
    """TabNet (Arik & Pfister) with median imputation; early stopping on the validation split."""

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y, Xv, yv):
        from pytorch_tabnet.tab_model import TabNetClassifier
        self.imp_ = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                  StandardScaler()).fit(X)
        self.m_ = TabNetClassifier(n_d=8, n_a=8, n_steps=3, seed=self.seed, verbose=0)
        self.m_.fit(self.imp_.transform(X).astype(np.float32), y,
                    eval_set=[(self.imp_.transform(Xv).astype(np.float32), yv)], eval_metric=["logloss"],
                    max_epochs=200, patience=30, batch_size=64, virtual_batch_size=32)
        return self

    def predict_proba(self, X):
        return self.m_.predict_proba(self.imp_.transform(X).astype(np.float32))


SKLEARN_BASELINES = ["LR", "SVM", "kNN", "MLP", "RF", "ET", "XGBoost", "LightGBM", "CatBoost", "EBM"]
