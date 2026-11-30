"""Modelagem base, ensembles, PyTorch MLP CUDA e curvas de viés-variância (Fase 2)."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from src.device import DEVICE, RANDOM_SEED, get_n_jobs, print_device_info, set_global_seed
from src.preprocessing import (
    CATEGORICAL_FEATURES,
    CONTINUOUS_FEATURES,
    DATA_PATH,
    FIGURES_DIR,
    METRICS_DIR,
    ORDINAL_FEATURES,
    build_preprocessor,
    get_cv_splitter,
    load_and_clean_data,
    split_dev_test,
)
from sklearn.compose import ColumnTransformer
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


class _MLPNet(nn.Module):
    """Rede neural MLP com BatchNorm e Dropout para classificação binária."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: tuple[int, ...] = (64, 32),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = in_features
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PyTorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """Wrapper compatível com scikit-learn para MLP em PyTorch (CUDA/CPU)."""

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (64, 32),
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        dropout: float = 0.15,
        batch_size: int = 256,
        max_epochs: int = 60,
        patience: int = 8,
        val_fraction: float = 0.10,
        device: str = DEVICE,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.hidden_dims = hidden_dims
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.device = device
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> PyTorchMLPClassifier:
        set_global_seed(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)

        self.classes_ = np.array([0, 1], dtype=int)
        self.n_features_in_ = X_arr.shape[1]

        X_tr, X_val, y_tr, y_val = train_test_split(
            X_arr,
            y_arr,
            test_size=self.val_fraction,
            stratify=y_arr.astype(int),
            random_state=self.random_state,
        )

        torch_device = torch.device(self.device)
        train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
        generator = torch.Generator()
        generator.manual_seed(self.random_state)
        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
            drop_last=False,
        )

        X_tr_t = torch.from_numpy(X_tr).to(torch_device)
        y_tr_t = torch.from_numpy(y_tr).to(torch_device)
        X_val_t = torch.from_numpy(X_val).to(torch_device)
        y_val_t = torch.from_numpy(y_val).to(torch_device)
        y_tr_int = y_tr.astype(int)
        y_val_int = y_val.astype(int)

        model = _MLPNet(
            in_features=self.n_features_in_,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(torch_device)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = 0
        no_improve = 0
        history: list[dict[str, float | int]] = []

        for epoch in range(1, self.max_epochs + 1):
            model.train()
            for xb, yb in train_loader:
                if len(xb) < 2:
                    continue
                xb = xb.to(torch_device, non_blocking=True)
                yb = yb.to(torch_device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                tr_logits = model(X_tr_t)
                tr_loss = float(criterion(tr_logits, y_tr_t).item())
                tr_probs = torch.sigmoid(tr_logits).cpu().numpy()
                tr_pr_auc = float(average_precision_score(y_tr_int, tr_probs))

                val_logits = model(X_val_t)
                val_loss = float(criterion(val_logits, y_val_t).item())
                val_probs = torch.sigmoid(val_logits).cpu().numpy()
                val_pr_auc = float(average_precision_score(y_val_int, val_probs))

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": tr_loss,
                    "val_loss": val_loss,
                    "train_pr_auc": tr_pr_auc,
                    "val_pr_auc": val_pr_auc,
                }
            )

            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.to(torch_device)
        model.eval()

        self.model_ = model
        self.best_epoch_ = best_epoch
        self.best_val_loss_ = best_val_loss
        self.history_ = history
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["model_", "classes_", "n_features_in_"])
        X_arr = np.asarray(X, dtype=np.float32)
        torch_device = torch.device(self.device)

        self.model_.eval()
        probs_list: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(X_arr), 2048):
                xb = torch.from_numpy(X_arr[start : start + 2048]).to(torch_device)
                logits = self.model_(xb)
                probs = torch.sigmoid(logits).cpu().numpy()
                probs_list.append(probs)

        pos_probs = np.concatenate(probs_list, axis=0)
        pos_probs = np.clip(pos_probs, 1e-7, 1.0 - 1e-7)
        return np.column_stack([1.0 - pos_probs, pos_probs]).astype(np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)


def _make_pipeline(estimator: BaseEstimator) -> Pipeline:
    """Encapsula pré-processador e estimador em um Pipeline sem vazamento."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ]
    )


def _sync_if_cuda(is_gpu: bool) -> None:
    if is_gpu and DEVICE == "cuda":
        torch.cuda.synchronize()


def build_default_model_pipelines() -> dict[str, tuple[Pipeline, bool]]:
    """Retorna pipelines com hiperparâmetros padrão (sem otimização) e flag is_gpu."""
    return {
        "LogReg_L2": (
            _make_pipeline(
                LogisticRegression(l1_ratio=0.0, max_iter=1000, random_state=RANDOM_SEED)
            ),
            False,
        ),
        "LogReg_L1": (
            _make_pipeline(
                LogisticRegression(
                    l1_ratio=1.0,
                    solver="saga",
                    max_iter=2000,
                    random_state=RANDOM_SEED,
                )
            ),
            False,
        ),
        "CART_Podada": (
            _make_pipeline(DecisionTreeClassifier(random_state=RANDOM_SEED)),
            False,
        ),
        "LinearSVC_Calibrado": (
            _make_pipeline(
                CalibratedClassifierCV(
                    estimator=LinearSVC(random_state=RANDOM_SEED, max_iter=3000),
                    method="sigmoid",
                    cv=5,
                )
            ),
            False,
        ),
        "MLP_PyTorch": (
            _make_pipeline(
                PyTorchMLPClassifier(
                    hidden_dims=(64, 32),
                    lr=1e-3,
                    weight_decay=1e-4,
                    dropout=0.15,
                    batch_size=256,
                    max_epochs=60,
                    patience=8,
                    device=DEVICE,
                    random_state=RANDOM_SEED,
                )
            ),
            True,
        ),
        "RandomForest": (
            _make_pipeline(RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=1)),
            False,
        ),
        "XGBoost": (
            _make_pipeline(
                XGBClassifier(
                    tree_method="hist",
                    device=DEVICE,
                    eval_metric="aucpr",
                    random_state=RANDOM_SEED,
                )
            ),
            True,
        ),
    }


def _extract_search_metadata(
    search: GridSearchCV | RandomizedSearchCV,
    model_name: str,
    n_splits: int = 5,
) -> tuple[list[float], float, float, pd.DataFrame]:
    """Extrai pontuações por fold, PR-AUC de treino e DataFrame completo do cv_results_."""
    cv_df = pd.DataFrame(search.cv_results_).copy()
    best_idx = int(search.best_index_)
    fold_scores = [float(cv_df.loc[best_idx, f"split{k}_test_score"]) for k in range(n_splits)]
    std_score = float(cv_df.loc[best_idx, "std_test_score"])
    train_score = (
        float(cv_df.loc[best_idx, "mean_train_score"])
        if "mean_train_score" in cv_df.columns
        else float("nan")
    )

    cv_df.insert(0, "modelo", model_name)
    cv_df.insert(1, "trial", np.arange(1, len(cv_df) + 1))
    cv_df["params_json"] = cv_df["params"].apply(lambda p: json.dumps(p, ensure_ascii=False, sort_keys=True))
    return fold_scores, std_score, train_score, cv_df


def train_and_select_models(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    save_dir: Path | str = METRICS_DIR,
) -> dict[str, dict[str, Any]]:
    """Otimiza todas as famílias de modelos via CV estratificado em X_dev."""
    set_global_seed(RANDOM_SEED)
    cv = get_cv_splitter(n_splits=5, random_state=RANDOM_SEED)
    cpu_jobs = get_n_jobs(is_gpu_estimator=False)
    gpu_jobs = get_n_jobs(is_gpu_estimator=True)

    results: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    search_frames: list[pd.DataFrame] = []

    print("=" * 72)
    print("FASE 2 — OTIMIZAÇÃO DE MODELOS (5-FOLD CV, SCORING = PR-AUC)")
    print("=" * 72)

    # 1. Família 1: Regressão Logística L2 (CPU)
    t0 = time.perf_counter()
    lr_l2_search = GridSearchCV(
        estimator=_make_pipeline(
            LogisticRegression(l1_ratio=0.0, max_iter=1000, random_state=RANDOM_SEED)
        ),
        param_grid={"model__C": [0.001, 0.01, 0.1, 1.0, 10.0]},
        scoring="average_precision",
        cv=cv,
        return_train_score=True,
        n_jobs=cpu_jobs,
        refit=True,
    )
    lr_l2_search.fit(X_dev, y_dev)
    t_lr_l2 = time.perf_counter() - t0
    lr_l2_folds, lr_l2_std, lr_l2_train, lr_l2_cv_df = _extract_search_metadata(lr_l2_search, "LogReg_L2")
    search_frames.append(lr_l2_cv_df)
    results["LogReg_L2"] = {
        "family": "Linear (GLM)",
        "estimator": lr_l2_search.best_estimator_,
        "best_params": lr_l2_search.best_params_,
        "train_pr_auc": lr_l2_train,
        "cv_pr_auc": float(lr_l2_search.best_score_),
        "cv_pr_auc_std": lr_l2_std,
        "cv_fold_scores": lr_l2_folds,
        "cv_results": lr_l2_cv_df,
        "device": "CPU",
        "search_time_s": t_lr_l2,
    }
    print(
        f"[1/8] LogReg L2 (CPU)           | CV PR-AUC = {lr_l2_search.best_score_:.4f} ± {lr_l2_std:.4f} "
        f"(Treino={lr_l2_train:.4f}) | params={lr_l2_search.best_params_} | {t_lr_l2:.1f}s"
    )

    # 2. Família 1: Regressão Logística L1 (CPU)
    t0 = time.perf_counter()
    lr_l1_search = GridSearchCV(
        estimator=_make_pipeline(
            LogisticRegression(
                l1_ratio=1.0,
                solver="saga",
                max_iter=2000,
                random_state=RANDOM_SEED,
            )
        ),
        param_grid={"model__C": [0.01, 0.1, 1.0, 10.0]},
        scoring="average_precision",
        cv=cv,
        return_train_score=True,
        n_jobs=cpu_jobs,
        refit=True,
    )
    lr_l1_search.fit(X_dev, y_dev)
    t_lr_l1 = time.perf_counter() - t0
    lr_l1_folds, lr_l1_std, lr_l1_train, lr_l1_cv_df = _extract_search_metadata(lr_l1_search, "LogReg_L1")
    search_frames.append(lr_l1_cv_df)
    results["LogReg_L1"] = {
        "family": "Linear (GLM)",
        "estimator": lr_l1_search.best_estimator_,
        "best_params": lr_l1_search.best_params_,
        "train_pr_auc": lr_l1_train,
        "cv_pr_auc": float(lr_l1_search.best_score_),
        "cv_pr_auc_std": lr_l1_std,
        "cv_fold_scores": lr_l1_folds,
        "cv_results": lr_l1_cv_df,
        "device": "CPU",
        "search_time_s": t_lr_l1,
    }
    print(
        f"[2/8] LogReg L1 (CPU)           | CV PR-AUC = {lr_l1_search.best_score_:.4f} ± {lr_l1_std:.4f} "
        f"(Treino={lr_l1_train:.4f}) | params={lr_l1_search.best_params_} | {t_lr_l1:.1f}s"
    )

    # 3. Família 2: Árvore CART sem poda (CPU — registro explícito de overfitting)
    t0 = time.perf_counter()
    cart_unpruned_pipe = _make_pipeline(
        DecisionTreeClassifier(max_depth=None, random_state=RANDOM_SEED)
    )
    cart_cv = cross_validate(
        cart_unpruned_pipe,
        X_dev,
        y_dev,
        cv=cv,
        scoring=["average_precision", "neg_log_loss"],
        return_train_score=True,
        n_jobs=cpu_jobs,
    )
    cart_unpruned_pipe.fit(X_dev, y_dev)
    t_cart_unpruned = time.perf_counter() - t0
    train_pr = float(np.mean(cart_cv["train_average_precision"]))
    val_pr = float(np.mean(cart_cv["test_average_precision"]))
    val_pr_std = float(np.std(cart_cv["test_average_precision"]))
    cart_unpruned_folds = [float(s) for s in cart_cv["test_average_precision"]]
    train_ll = float(-np.mean(cart_cv["train_neg_log_loss"]))
    val_ll = float(-np.mean(cart_cv["test_neg_log_loss"]))
    results["CART_Sem_Poda"] = {
        "family": "Árvore (CART)",
        "estimator": cart_unpruned_pipe,
        "best_params": {"model__max_depth": None},
        "cv_pr_auc": val_pr,
        "cv_pr_auc_std": val_pr_std,
        "cv_fold_scores": cart_unpruned_folds,
        "train_pr_auc": train_pr,
        "train_log_loss": train_ll,
        "val_log_loss": val_ll,
        "device": "CPU",
        "search_time_s": t_cart_unpruned,
    }
    print(
        f"[3/8] CART Sem Poda (CPU)       | CV PR-AUC = {val_pr:.4f} ± {val_pr_std:.4f} "
        f"(Treino={train_pr:.4f}, Gap={train_pr - val_pr:.4f}, Val LogLoss={val_ll:.4f}) "
        f"| {t_cart_unpruned:.1f}s"
    )

    # 4. Família 2: Árvore CART podada (CPU)
    t0 = time.perf_counter()
    cart_pruned_search = GridSearchCV(
        estimator=_make_pipeline(DecisionTreeClassifier(random_state=RANDOM_SEED)),
        param_grid={
            "model__max_depth": [3, 5, 8, 12, 16],
            "model__min_samples_leaf": [10, 50, 100, 150],
        },
        scoring="average_precision",
        cv=cv,
        return_train_score=True,
        n_jobs=cpu_jobs,
        refit=True,
    )
    cart_pruned_search.fit(X_dev, y_dev)
    t_cart_pruned = time.perf_counter() - t0
    cart_p_folds, cart_p_std, cart_p_train, cart_p_cv_df = _extract_search_metadata(
        cart_pruned_search, "CART_Podada"
    )
    search_frames.append(cart_p_cv_df)
    results["CART_Podada"] = {
        "family": "Árvore (CART)",
        "estimator": cart_pruned_search.best_estimator_,
        "best_params": cart_pruned_search.best_params_,
        "train_pr_auc": cart_p_train,
        "cv_pr_auc": float(cart_pruned_search.best_score_),
        "cv_pr_auc_std": cart_p_std,
        "cv_fold_scores": cart_p_folds,
        "cv_results": cart_p_cv_df,
        "device": "CPU",
        "search_time_s": t_cart_pruned,
    }
    print(
        f"[4/8] CART Podada (CPU)         | CV PR-AUC = {cart_pruned_search.best_score_:.4f} ± {cart_p_std:.4f} "
        f"(Treino={cart_p_train:.4f}) | params={cart_pruned_search.best_params_} | {t_cart_pruned:.1f}s"
    )

    # 5. Família 3: LinearSVC calibrado via Platt Scaling (CPU)
    t0 = time.perf_counter()
    svc_search = GridSearchCV(
        estimator=_make_pipeline(
            CalibratedClassifierCV(
                estimator=LinearSVC(random_state=RANDOM_SEED, max_iter=3000),
                method="sigmoid",
                cv=5,
            )
        ),
        param_grid={"model__estimator__C": [0.01, 0.1, 1.0, 10.0]},
        scoring="average_precision",
        cv=cv,
        return_train_score=True,
        n_jobs=cpu_jobs,
        refit=True,
    )
    svc_search.fit(X_dev, y_dev)
    t_svc = time.perf_counter() - t0
    svc_folds, svc_std, svc_train, svc_cv_df = _extract_search_metadata(svc_search, "LinearSVC_Calibrado")
    search_frames.append(svc_cv_df)
    results["LinearSVC_Calibrado"] = {
        "family": "Margem Máxima (SVM)",
        "estimator": svc_search.best_estimator_,
        "best_params": svc_search.best_params_,
        "train_pr_auc": svc_train,
        "cv_pr_auc": float(svc_search.best_score_),
        "cv_pr_auc_std": svc_std,
        "cv_fold_scores": svc_folds,
        "cv_results": svc_cv_df,
        "device": "CPU",
        "search_time_s": t_svc,
    }
    print(
        f"[5/8] LinearSVC Calibrado (CPU) | CV PR-AUC = {svc_search.best_score_:.4f} ± {svc_std:.4f} "
        f"(Treino={svc_train:.4f}) | params={svc_search.best_params_} | {t_svc:.1f}s"
    )

    # 6. Família 4: MLP em PyTorch CUDA (GPU com fallback CPU)
    _sync_if_cuda(True)
    t0 = time.perf_counter()
    mlp_search = GridSearchCV(
        estimator=_make_pipeline(
            PyTorchMLPClassifier(
                hidden_dims=(64, 32),
                batch_size=256,
                max_epochs=60,
                patience=8,
                device=DEVICE,
                random_state=RANDOM_SEED,
            )
        ),
        param_grid={
            "model__lr": [1e-3, 3e-3],
            "model__weight_decay": [1e-4, 1e-3],
            "model__dropout": [0.1, 0.2],
        },
        scoring="average_precision",
        cv=cv,
        return_train_score=True,
        n_jobs=gpu_jobs,
        refit=True,
    )
    mlp_search.fit(X_dev, y_dev)
    _sync_if_cuda(True)
    t_mlp = time.perf_counter() - t0
    mlp_folds, mlp_std, mlp_train, mlp_cv_df = _extract_search_metadata(mlp_search, "MLP_PyTorch")
    search_frames.append(mlp_cv_df)
    mlp_best_model: PyTorchMLPClassifier = mlp_search.best_estimator_.named_steps["model"]
    results["MLP_PyTorch"] = {
        "family": "Rede Neural (MLP)",
        "estimator": mlp_search.best_estimator_,
        "best_params": mlp_search.best_params_,
        "train_pr_auc": mlp_train,
        "cv_pr_auc": float(mlp_search.best_score_),
        "cv_pr_auc_std": mlp_std,
        "cv_fold_scores": mlp_folds,
        "cv_results": mlp_cv_df,
        "mlp_history": list(mlp_best_model.history_),
        "mlp_best_epoch": int(mlp_best_model.best_epoch_),
        "device": DEVICE.upper(),
        "search_time_s": t_mlp,
    }
    print(
        f"[6/8] MLP PyTorch ({DEVICE.upper():4s})        | CV PR-AUC = {mlp_search.best_score_:.4f} ± {mlp_std:.4f} "
        f"(Treino={mlp_train:.4f}) | best_epoch={mlp_best_model.best_epoch_} | params={mlp_search.best_params_} | {t_mlp:.1f}s"
    )

    # 7. Ensemble Bagging: Random Forest (CPU)
    t0 = time.perf_counter()
    rf_search = GridSearchCV(
        estimator=_make_pipeline(
            RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=1)
        ),
        param_grid={
            "model__n_estimators": [100, 300],
            "model__max_depth": [6, 10, 15, None],
            "model__max_features": ["sqrt", 0.5],
        },
        scoring="average_precision",
        cv=cv,
        return_train_score=True,
        n_jobs=cpu_jobs,
        refit=True,
    )
    rf_search.fit(X_dev, y_dev)
    t_rf = time.perf_counter() - t0
    rf_folds, rf_std, rf_train, rf_cv_df = _extract_search_metadata(rf_search, "RandomForest")
    search_frames.append(rf_cv_df)
    results["RandomForest"] = {
        "family": "Ensemble (Bagging)",
        "estimator": rf_search.best_estimator_,
        "best_params": rf_search.best_params_,
        "train_pr_auc": rf_train,
        "cv_pr_auc": float(rf_search.best_score_),
        "cv_pr_auc_std": rf_std,
        "cv_fold_scores": rf_folds,
        "cv_results": rf_cv_df,
        "device": "CPU",
        "search_time_s": t_rf,
    }
    print(
        f"[7/8] RandomForest (CPU)        | CV PR-AUC = {rf_search.best_score_:.4f} ± {rf_std:.4f} "
        f"(Treino={rf_train:.4f}) | params={rf_search.best_params_} | {t_rf:.1f}s"
    )

    # 8. Ensemble Boosting: XGBoost (CUDA GPU com fallback CPU)
    _sync_if_cuda(True)
    t0 = time.perf_counter()
    xgb_search = RandomizedSearchCV(
        estimator=_make_pipeline(
            XGBClassifier(
                tree_method="hist",
                device=DEVICE,
                eval_metric="aucpr",
                random_state=RANDOM_SEED,
            )
        ),
        param_distributions={
            "model__n_estimators": [100, 300, 500, 700],
            "model__learning_rate": [0.005, 0.01, 0.05, 0.1],
            "model__max_depth": [3, 5, 7],
            "model__subsample": [0.8, 1.0],
        },
        n_iter=28,
        scoring="average_precision",
        cv=cv,
        return_train_score=True,
        n_jobs=gpu_jobs,
        random_state=RANDOM_SEED,
        refit=True,
    )
    xgb_search.fit(X_dev, y_dev)
    _sync_if_cuda(True)
    t_xgb = time.perf_counter() - t0
    xgb_folds, xgb_std, xgb_train, xgb_cv_df = _extract_search_metadata(xgb_search, "XGBoost")
    search_frames.append(xgb_cv_df)
    results["XGBoost"] = {
        "family": "Ensemble (Boosting)",
        "estimator": xgb_search.best_estimator_,
        "best_params": xgb_search.best_params_,
        "train_pr_auc": xgb_train,
        "cv_pr_auc": float(xgb_search.best_score_),
        "cv_pr_auc_std": xgb_std,
        "cv_fold_scores": xgb_folds,
        "cv_results": xgb_cv_df,
        "device": DEVICE.upper(),
        "search_time_s": t_xgb,
    }
    print(
        f"[8/8] XGBoost ({DEVICE.upper():4s})            | CV PR-AUC = {xgb_search.best_score_:.4f} ± {xgb_std:.4f} "
        f"(Treino={xgb_train:.4f}) | params={xgb_search.best_params_} | {t_xgb:.1f}s"
    )

    fold_rows: list[dict[str, Any]] = []
    for model_name, info in results.items():
        summary_rows.append(
            {
                "modelo": model_name,
                "familia": info["family"],
                "dispositivo": info["device"],
                "train_pr_auc": round(float(info.get("train_pr_auc", float("nan"))), 6),
                "cv_pr_auc": round(info["cv_pr_auc"], 6),
                "cv_pr_auc_std": round(info["cv_pr_auc_std"], 6),
                "tempo_busca_s": round(info["search_time_s"], 2),
                "melhores_hiperparametros": json.dumps(info["best_params"], ensure_ascii=False),
            }
        )
        fold_row: dict[str, Any] = {
            "modelo": model_name,
            "familia": info["family"],
        }
        for idx, score in enumerate(info["cv_fold_scores"], start=1):
            fold_row[f"fold_{idx}"] = round(score, 6)
        fold_row["media"] = round(info["cv_pr_auc"], 6)
        fold_row["desvio_padrao"] = round(info["cv_pr_auc_std"], 6)
        fold_rows.append(fold_row)

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(summary_rows).sort_values("cv_pr_auc", ascending=False)
    csv_path = save_dir / "cv_model_selection.csv"
    json_path = save_dir / "cv_model_selection.json"
    folds_path = save_dir / "cv_folds_scores.csv"
    search_path = save_dir / "hyperparameter_search.csv"
    mlp_hist_path = save_dir / "mlp_training_history.csv"

    summary_df.to_csv(csv_path, index=False)

    folds_df = pd.DataFrame(fold_rows).sort_values("media", ascending=False)
    folds_df.to_csv(folds_path, index=False)

    all_search_df = pd.concat(search_frames, ignore_index=True)
    if "params" in all_search_df.columns:
        all_search_df = all_search_df.drop(columns=["params"])
    all_search_df.to_csv(search_path, index=False)

    mlp_hist_df = pd.DataFrame(results["MLP_PyTorch"]["mlp_history"])
    mlp_hist_df["best_epoch"] = results["MLP_PyTorch"]["mlp_best_epoch"]
    mlp_hist_df.to_csv(mlp_hist_path, index=False)

    excluded_keys = {"estimator", "cv_results"}
    json_payload = {
        name: {k: v for k, v in info.items() if k not in excluded_keys}
        for name, info in results.items()
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2, ensure_ascii=False)

    print("-" * 72)
    print(f"[Salvo] {csv_path}")
    print(f"[Salvo] {json_path}")
    print(f"[Salvo] {folds_path}")
    print(f"[Salvo] {search_path}")
    print(f"[Salvo] {mlp_hist_path}")
    return results


def plot_bias_variance_curves(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    save_path: Path | str = FIGURES_DIR / "fig2_vies_variancia_curvas.png",
) -> Path:
    """Gera curvas de Treino vs. Validação (PR-AUC e Log-Loss) variando max_depth."""
    set_global_seed(RANDOM_SEED)
    cv = get_cv_splitter(n_splits=5, random_state=RANDOM_SEED)
    cpu_jobs = get_n_jobs(is_gpu_estimator=False)
    gpu_jobs = get_n_jobs(is_gpu_estimator=True)
    depths = [2, 3, 4, 6, 8, 10, 14, 20]

    model_specs = [
        ("Árvore CART", "#d95f02", cpu_jobs),
        ("Random Forest (Bagging)", "#1b9e77", cpu_jobs),
        (f"XGBoost ({DEVICE.upper()})", "#2b5c8f", gpu_jobs),
    ]

    curves: dict[str, dict[str, list[float]]] = {}
    print("\n[Figura 2] Calculando curvas de Viés-Variância (max_depth)...")

    for label, _, n_jobs in model_specs:
        curves[label] = {
            "train_pr": [],
            "val_pr": [],
            "train_ll": [],
            "val_ll": [],
        }
        for depth in depths:
            if label == "Árvore CART":
                est = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_SEED)
            elif label.startswith("Random Forest"):
                est = RandomForestClassifier(
                    n_estimators=150,
                    max_depth=depth,
                    max_features="sqrt",
                    random_state=RANDOM_SEED,
                    n_jobs=1,
                )
            else:
                est = XGBClassifier(
                    n_estimators=150,
                    learning_rate=0.05,
                    max_depth=depth,
                    subsample=0.8,
                    tree_method="hist",
                    device=DEVICE,
                    eval_metric="aucpr",
                    random_state=RANDOM_SEED,
                )

            pipe = _make_pipeline(est)
            cv_res = cross_validate(
                pipe,
                X_dev,
                y_dev,
                cv=cv,
                scoring=["average_precision", "neg_log_loss"],
                return_train_score=True,
                n_jobs=n_jobs,
            )
            curves[label]["train_pr"].append(float(np.mean(cv_res["train_average_precision"])))
            curves[label]["val_pr"].append(float(np.mean(cv_res["test_average_precision"])))
            curves[label]["train_ll"].append(float(-np.mean(cv_res["train_neg_log_loss"])))
            curves[label]["val_ll"].append(float(-np.mean(cv_res["test_neg_log_loss"])))

    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for label, color, _ in model_specs:
        c = curves[label]
        axes[0].plot(
            depths, c["val_pr"], marker="o", linewidth=2.2, color=color, label=f"{label} — Validação"
        )
        axes[0].plot(
            depths,
            c["train_pr"],
            marker="o",
            markersize=4,
            linewidth=1.5,
            linestyle="--",
            alpha=0.75,
            color=color,
            label=f"{label} — Treino",
        )

        axes[1].plot(
            depths, c["val_ll"], marker="o", linewidth=2.2, color=color, label=f"{label} — Validação"
        )
        axes[1].plot(
            depths,
            c["train_ll"],
            marker="o",
            markersize=4,
            linewidth=1.5,
            linestyle="--",
            alpha=0.75,
            color=color,
            label=f"{label} — Treino",
        )

    axes[0].set_title("(a) PR-AUC vs. Profundidade Máxima (max_depth)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Profundidade Máxima (max_depth)", fontsize=12)
    axes[0].set_ylabel("PR-AUC (Average Precision)", fontsize=12)
    axes[0].set_xticks(depths)
    axes[0].legend(fontsize=9.5, loc="center right")

    axes[1].set_title("(b) Log-Loss vs. Profundidade Máxima (max_depth)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Profundidade Máxima (max_depth)", fontsize=12)
    axes[1].set_ylabel("Log-Loss (menor é melhor)", fontsize=12)
    axes[1].set_xticks(depths)
    axes[1].set_ylim(0.0, 2.0)
    axes[1].legend(fontsize=9.5, loc="upper left")

    fig.suptitle(
        "Dilema Viés-Variância: CART vs. Random Forest vs. XGBoost (5-Fold CV em X_dev)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Salvo] {save_path}")
    return save_path


def plot_boosting_sensitivity(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    max_depth: int = 5,
    save_path: Path | str = FIGURES_DIR / "fig3_sensibilidade_boosting.png",
) -> Path:
    """Gera curvas de sensibilidade do XGBoost variando M em [50, 500] e eta em {0.01, 0.05, 0.1}."""
    set_global_seed(RANDOM_SEED)
    cv = get_cv_splitter(n_splits=5, random_state=RANDOM_SEED)
    m_values = list(range(50, 501, 50))
    etas = [0.01, 0.05, 0.1]
    colors = {0.01: "#2b5c8f", 0.05: "#1b9e77", 0.1: "#d95f02"}

    print(
        f"\n[Figura 3] Calculando sensibilidade do XGBoost (max_depth={max_depth}, "
        "M em [50, 500], eta em {0.01, 0.05, 0.1})..."
    )
    metrics_by_eta: dict[float, dict[str, np.ndarray]] = {}

    for eta in etas:
        val_pr_folds = np.zeros((5, len(m_values)), dtype=np.float64)
        train_pr_folds = np.zeros((5, len(m_values)), dtype=np.float64)
        val_ll_folds = np.zeros((5, len(m_values)), dtype=np.float64)
        train_ll_folds = np.zeros((5, len(m_values)), dtype=np.float64)

        for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(X_dev, y_dev)):
            X_tr_raw = X_dev.iloc[tr_idx]
            y_tr = y_dev.iloc[tr_idx].to_numpy()
            X_va_raw = X_dev.iloc[va_idx]
            y_va = y_dev.iloc[va_idx].to_numpy()

            prep = build_preprocessor()
            X_tr = prep.fit_transform(X_tr_raw)
            X_va = prep.transform(X_va_raw)

            clf = XGBClassifier(
                n_estimators=max(m_values),
                learning_rate=eta,
                max_depth=max_depth,
                subsample=0.8,
                tree_method="hist",
                device=DEVICE,
                eval_metric="aucpr",
                random_state=RANDOM_SEED,
            )
            clf.fit(X_tr, y_tr)

            for m_idx, m in enumerate(m_values):
                p_va = clf.predict_proba(X_va, iteration_range=(0, m))[:, 1]
                p_tr = clf.predict_proba(X_tr, iteration_range=(0, m))[:, 1]
                val_pr_folds[fold_idx, m_idx] = average_precision_score(y_va, p_va)
                train_pr_folds[fold_idx, m_idx] = average_precision_score(y_tr, p_tr)
                val_ll_folds[fold_idx, m_idx] = log_loss(y_va, p_va)
                train_ll_folds[fold_idx, m_idx] = log_loss(y_tr, p_tr)

        metrics_by_eta[eta] = {
            "val_pr_mean": val_pr_folds.mean(axis=0),
            "val_pr_std": val_pr_folds.std(axis=0),
            "train_pr_mean": train_pr_folds.mean(axis=0),
            "val_ll_mean": val_ll_folds.mean(axis=0),
            "val_ll_std": val_ll_folds.std(axis=0),
            "train_ll_mean": train_ll_folds.mean(axis=0),
        }

    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for eta in etas:
        m_data = metrics_by_eta[eta]
        col = colors[eta]

        # PR-AUC
        axes[0].plot(
            m_values, m_data["val_pr_mean"], marker="o", linewidth=2.2, color=col,
            label=f"η = {eta} (Validação)"
        )
        axes[0].fill_between(
            m_values,
            m_data["val_pr_mean"] - m_data["val_pr_std"],
            m_data["val_pr_mean"] + m_data["val_pr_std"],
            color=col,
            alpha=0.12,
        )
        axes[0].plot(
            m_values, m_data["train_pr_mean"], linestyle="--", linewidth=1.4, alpha=0.7, color=col,
            label=f"η = {eta} (Treino)"
        )

        # Log-Loss
        axes[1].plot(
            m_values, m_data["val_ll_mean"], marker="o", linewidth=2.2, color=col,
            label=f"η = {eta} (Validação)"
        )
        axes[1].fill_between(
            m_values,
            m_data["val_ll_mean"] - m_data["val_ll_std"],
            m_data["val_ll_mean"] + m_data["val_ll_std"],
            color=col,
            alpha=0.12,
        )
        axes[1].plot(
            m_values, m_data["train_ll_mean"], linestyle="--", linewidth=1.4, alpha=0.7, color=col,
            label=f"η = {eta} (Treino)"
        )

    axes[0].set_title("(a) PR-AUC vs. Número de Árvores (M)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Número de Árvores (M)", fontsize=12)
    axes[0].set_ylabel("PR-AUC (Average Precision)", fontsize=12)
    axes[0].set_xticks(m_values)
    axes[0].legend(fontsize=9.5, loc="lower right")

    axes[1].set_title("(b) Log-Loss vs. Número de Árvores (M)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Número de Árvores (M)", fontsize=12)
    axes[1].set_ylabel("Log-Loss (menor é melhor)", fontsize=12)
    axes[1].set_xticks(m_values)
    axes[1].legend(fontsize=9.5, loc="upper right")

    fig.suptitle(
        f"Sensibilidade do XGBoost ({DEVICE.upper()}, max_depth={max_depth}): "
        f"Taxa de Aprendizado (η) vs. Número de Árvores (M)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Salvo] {save_path}")
    return save_path


def _signed_log1p(X: np.ndarray) -> np.ndarray:
    """Transformação logarítmica com sinal para variáveis monetárias com valores negativos."""
    X_arr = np.asarray(X, dtype=np.float64)
    return (np.sign(X_arr) * np.log1p(np.abs(X_arr))).astype(np.float32)


def _to_float32_local(X: np.ndarray) -> np.ndarray:
    return np.asarray(X, dtype=np.float32)


def run_variance_and_rho_analysis(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    n_bootstrap: int = 20,
    save_dir: Path | str = METRICS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mede diretamente correlação par a par (rho) via max_features e variância via bootstrap."""
    set_global_seed(RANDOM_SEED)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    cv = get_cv_splitter(n_splits=5, random_state=RANDOM_SEED)
    cpu_jobs = get_n_jobs(is_gpu_estimator=False)

    # Parte 1: Efeito de max_features na correlação par a par (rho) entre árvores no Random Forest
    print("\n[Diagnóstico Mecanístico] Variando max_features para estimar correlação par a par (rho)...")
    X_tr_int, X_va_int, y_tr_int, y_va_int = train_test_split(
        X_dev, y_dev, test_size=0.20, stratify=y_dev, random_state=RANDOM_SEED
    )
    prep_int = build_preprocessor()
    X_tr_p = prep_int.fit_transform(X_tr_int)
    X_va_p = prep_int.transform(X_va_int)
    y_tr_arr = y_tr_int.to_numpy().astype(int)
    y_va_arr = y_va_int.to_numpy().astype(int)

    rho_rows: list[dict[str, Any]] = []
    mf_specs: list[tuple[str, Any]] = [
        ("0.10 (2 atribs.)", 0.10),
        ("sqrt (5 atribs.)", "sqrt"),
        ("0.50 (13 atribs.)", 0.50),
        ("0.75 (19 atribs.)", 0.75),
        ("1.00 (Bagging puro)", 1.0),
    ]
    for label, mf in mf_specs:
        pipe_rf = _make_pipeline(
            RandomForestClassifier(
                n_estimators=150,
                max_depth=10,
                max_features=mf,
                random_state=RANDOM_SEED,
                n_jobs=1,
            )
        )
        cv_res = cross_validate(
            pipe_rf,
            X_dev,
            y_dev,
            cv=cv,
            scoring=["average_precision", "neg_log_loss"],
            n_jobs=cpu_jobs,
        )
        # Estima correlação média par a par (rho) entre árvores no holdout interno
        rf_fit = RandomForestClassifier(
            n_estimators=60,
            max_depth=10,
            max_features=mf,
            random_state=RANDOM_SEED,
            n_jobs=cpu_jobs,
        )
        rf_fit.fit(X_tr_p, y_tr_arr)
        tree_preds = np.column_stack([t.predict_proba(X_va_p)[:, 1] for t in rf_fit.estimators_])
        corr_mat = np.corrcoef(tree_preds, rowvar=False)
        triu_idx = np.triu_indices_from(corr_mat, k=1)
        mean_rho = float(np.nanmean(corr_mat[triu_idx]))
        mean_tree_var = float(np.mean(np.var(tree_preds, axis=0)))
        ens_pred = tree_preds.mean(axis=1)
        ens_var = float(np.var(ens_pred))

        rho_rows.append(
            {
                "max_features": label,
                "cv_pr_auc": round(float(np.mean(cv_res["test_average_precision"])), 4),
                "cv_log_loss": round(float(-np.mean(cv_res["test_neg_log_loss"])), 4),
                "mean_pairwise_rho": round(mean_rho, 4),
                "mean_tree_var": round(mean_tree_var, 5),
                "ensemble_pred_var": round(ens_var, 5),
            }
        )
        print(
            f"  • RF max_features={label:20s} | CV PR-AUC={rho_rows[-1]['cv_pr_auc']:.4f} "
            f"| CV LogLoss={rho_rows[-1]['cv_log_loss']:.4f} | rho={mean_rho:.4f}"
        )

    rho_df = pd.DataFrame(rho_rows)
    rho_path = save_dir / "rf_rho_analysis.csv"
    rho_df.to_csv(rho_path, index=False)
    print(f"[Salvo] {rho_path}")

    # Parte 2: Decomposição direta de variância preditiva via B reamostras bootstrap em X_dev
    print(f"\n[Diagnóstico Mecanístico] Decomposição direta de variância via B={n_bootstrap} bootstraps...")
    rng = np.random.default_rng(RANDOM_SEED)
    n_tr = len(X_tr_p)
    boot_indices = [rng.integers(0, n_tr, size=n_tr) for _ in range(n_bootstrap)]

    model_factories = {
        "LogReg_L2": lambda s: LogisticRegression(C=0.1, l1_ratio=0.0, max_iter=1000, random_state=s),
        "CART_Sem_Poda": lambda s: DecisionTreeClassifier(max_depth=None, random_state=s),
        "CART_Podada": lambda s: DecisionTreeClassifier(max_depth=12, min_samples_leaf=100, random_state=s),
        "Bagging_Puro (mf=1.0)": lambda s: RandomForestClassifier(
            n_estimators=100, max_depth=10, max_features=1.0, random_state=s, n_jobs=cpu_jobs
        ),
        "RandomForest (mf=sqrt)": lambda s: RandomForestClassifier(
            n_estimators=100, max_depth=10, max_features="sqrt", random_state=s, n_jobs=cpu_jobs
        ),
        "XGBoost": lambda s: XGBClassifier(
            n_estimators=300,
            learning_rate=0.01,
            max_depth=7,
            subsample=0.8,
            tree_method="hist",
            device=DEVICE,
            eval_metric="aucpr",
            random_state=s,
        ),
    }

    var_rows: list[dict[str, Any]] = []
    for name, factory in model_factories.items():
        preds_mat = np.empty((n_bootstrap, len(X_va_p)), dtype=np.float64)
        for b, idx in enumerate(boot_indices):
            est = factory(RANDOM_SEED + b)
            est.fit(X_tr_p[idx], y_tr_arr[idx])
            preds_mat[b] = est.predict_proba(X_va_p)[:, 1]

        mean_pred = preds_mat.mean(axis=0)
        mean_brier = float(np.mean((preds_mat - y_va_arr[None, :]) ** 2))
        bias_noise_sq = float(np.mean((mean_pred - y_va_arr) ** 2))
        pred_variance = float(np.mean(np.var(preds_mat, axis=0)))
        var_share_pct = (pred_variance / mean_brier * 100.0) if mean_brier > 0 else 0.0

        var_rows.append(
            {
                "modelo": name,
                "brier_medio": round(mean_brier, 5),
                "erro_media_bias_ruido": round(bias_noise_sq, 5),
                "variancia_preditiva": round(pred_variance, 5),
                "fracao_variancia_pct": round(var_share_pct, 2),
            }
        )
        print(
            f"  • {name:24s} | Brier={mean_brier:.5f} | Bias²+Ruído={bias_noise_sq:.5f} "
            f"| Var(p̂)={pred_variance:.5f} ({var_share_pct:.2f}%)"
        )

    var_df = pd.DataFrame(var_rows)
    var_path = save_dir / "bootstrap_variance_decomp.csv"
    var_df.to_csv(var_path, index=False)
    print(f"[Salvo] {var_path}")
    return rho_df, var_df


def run_linear_encoding_ablation(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save_dir: Path | str = METRICS_DIR,
) -> pd.DataFrame:
    """Ablação de representação para LogReg_L2: PAY_x ordinal vs. one-hot e signed-log monetário."""
    set_global_seed(RANDOM_SEED)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    cv = get_cv_splitter(n_splits=5, random_state=RANDOM_SEED)
    cpu_jobs = get_n_jobs(is_gpu_estimator=False)

    monetary_cols = [c for c in CONTINUOUS_FEATURES if c != "AGE"]
    age_col = ["AGE"]

    prep_onehot = Pipeline(
        steps=[
            (
                "ct",
                ColumnTransformer(
                    transformers=[
                        ("continuous", StandardScaler(), CONTINUOUS_FEATURES),
                        (
                            "categorical_and_pay",
                            OneHotEncoder(
                                drop="first",
                                handle_unknown="ignore",
                                sparse_output=False,
                                dtype=np.float32,
                            ),
                            CATEGORICAL_FEATURES + ORDINAL_FEATURES,
                        ),
                    ],
                    remainder="drop",
                    sparse_threshold=0.0,
                ),
            ),
            ("to_f32", FunctionTransformer(_to_float32_local)),
        ]
    )

    prep_onehot_log = Pipeline(
        steps=[
            (
                "ct",
                ColumnTransformer(
                    transformers=[
                        (
                            "monetary",
                            Pipeline(
                                steps=[
                                    ("slog", FunctionTransformer(_signed_log1p)),
                                    ("scaler", StandardScaler()),
                                ]
                            ),
                            monetary_cols,
                        ),
                        ("age", StandardScaler(), age_col),
                        (
                            "categorical_and_pay",
                            OneHotEncoder(
                                drop="first",
                                handle_unknown="ignore",
                                sparse_output=False,
                                dtype=np.float32,
                            ),
                            CATEGORICAL_FEATURES + ORDINAL_FEATURES,
                        ),
                    ],
                    remainder="drop",
                    sparse_threshold=0.0,
                ),
            ),
            ("to_f32", FunctionTransformer(_to_float32_local)),
        ]
    )

    variants = [
        ("LogReg_L2 (Baseline PAY Ordinal)", build_preprocessor()),
        ("LogReg_L2 (PAY One-Hot)", prep_onehot),
        ("LogReg_L2 (PAY One-Hot + SignedLog1p)", prep_onehot_log),
    ]

    print("\n[Ablação de Representação Linear] Comparando codificação de PAY_x e escala monetária...")
    y_test_arr = y_test.to_numpy().astype(int)
    tau_bayes = 1.0 / 6.0
    rows: list[dict[str, Any]] = []

    for label, prep in variants:
        pipe = Pipeline(
            steps=[
                ("preprocessor", prep),
                ("model", LogisticRegression(l1_ratio=0.0, max_iter=1500, random_state=RANDOM_SEED)),
            ]
        )
        search = GridSearchCV(
            estimator=pipe,
            param_grid={"model__C": [0.001, 0.01, 0.1, 1.0, 10.0]},
            scoring="average_precision",
            cv=cv,
            n_jobs=cpu_jobs,
            refit=True,
        )
        search.fit(X_dev, y_dev)
        best_pipe = search.best_estimator_
        n_feats = int(best_pipe.named_steps["preprocessor"].transform(X_dev.iloc[:5]).shape[1])

        y_prob = np.clip(best_pipe.predict_proba(X_test)[:, 1], 1e-7, 1.0 - 1e-7)
        y_pred_b = (y_prob >= tau_bayes).astype(int)
        _, fp, fn, _ = confusion_matrix(y_test_arr, y_pred_b).ravel()
        cost_bayes = int(5 * fn + 1 * fp)

        row = {
            "variante": label,
            "dimensao_d_linha": n_feats,
            "melhor_C": search.best_params_["model__C"],
            "cv_pr_auc": round(float(search.best_score_), 4),
            "test_pr_auc": round(float(average_precision_score(y_test_arr, y_prob)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test_arr, y_prob)), 4),
            "test_log_loss": round(float(log_loss(y_test_arr, y_prob)), 4),
            "test_brier": round(float(brier_score_loss(y_test_arr, y_prob)), 4),
            "custo_bayes_tau_1_6": cost_bayes,
        }
        rows.append(row)
        print(
            f"  • {label:38s} (d'={n_feats:2d}, C={row['melhor_C']}) | "
            f"CV PR-AUC={row['cv_pr_auc']:.4f} | Teste PR-AUC={row['test_pr_auc']:.4f} | "
            f"ROC-AUC={row['test_roc_auc']:.4f} | LogLoss={row['test_log_loss']:.4f} | "
            f"Custo(τ*)={cost_bayes}"
        )

    ablation_df = pd.DataFrame(rows)
    ablation_path = save_dir / "ablation_linear_encoding.csv"
    ablation_df.to_csv(ablation_path, index=False)
    print(f"[Salvo] {ablation_path}")
    return ablation_df


def run_phase2() -> dict[str, dict[str, Any]]:
    """Executa toda a Fase 2: busca de hiperparâmetros e gráficos de viés-variância/boosting."""
    print_device_info()
    df = load_and_clean_data(DATA_PATH)
    X_dev, X_test, y_dev, y_test = split_dev_test(df)

    results = train_and_select_models(X_dev, y_dev)
    best_xgb_depth = int(results["XGBoost"]["best_params"].get("model__max_depth", 5))
    plot_bias_variance_curves(X_dev, y_dev)
    plot_boosting_sensitivity(X_dev, y_dev, max_depth=best_xgb_depth)
    run_variance_and_rho_analysis(X_dev, y_dev)
    run_linear_encoding_ablation(X_dev, y_dev, X_test, y_test)
    return results


if __name__ == "__main__":
    run_phase2()
