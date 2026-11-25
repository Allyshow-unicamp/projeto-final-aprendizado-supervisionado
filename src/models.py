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
    DATA_PATH,
    FIGURES_DIR,
    METRICS_DIR,
    build_preprocessor,
    get_cv_splitter,
    load_and_clean_data,
    split_dev_test,
)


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

        X_val_t = torch.from_numpy(X_val).to(torch_device)
        y_val_t = torch.from_numpy(y_val).to(torch_device)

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
                val_logits = model(X_val_t)
                val_loss = float(criterion(val_logits, y_val_t).item())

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
        n_jobs=cpu_jobs,
        refit=True,
    )
    lr_l2_search.fit(X_dev, y_dev)
    t_lr_l2 = time.perf_counter() - t0
    results["LogReg_L2"] = {
        "family": "Linear (GLM)",
        "estimator": lr_l2_search.best_estimator_,
        "best_params": lr_l2_search.best_params_,
        "cv_pr_auc": float(lr_l2_search.best_score_),
        "device": "CPU",
        "search_time_s": t_lr_l2,
    }
    print(
        f"[1/8] LogReg L2 (CPU)           | CV PR-AUC = {lr_l2_search.best_score_:.4f} "
        f"| params={lr_l2_search.best_params_} | {t_lr_l2:.1f}s"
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
        n_jobs=cpu_jobs,
        refit=True,
    )
    lr_l1_search.fit(X_dev, y_dev)
    t_lr_l1 = time.perf_counter() - t0
    results["LogReg_L1"] = {
        "family": "Linear (GLM)",
        "estimator": lr_l1_search.best_estimator_,
        "best_params": lr_l1_search.best_params_,
        "cv_pr_auc": float(lr_l1_search.best_score_),
        "device": "CPU",
        "search_time_s": t_lr_l1,
    }
    print(
        f"[2/8] LogReg L1 (CPU)           | CV PR-AUC = {lr_l1_search.best_score_:.4f} "
        f"| params={lr_l1_search.best_params_} | {t_lr_l1:.1f}s"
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
    train_ll = float(-np.mean(cart_cv["train_neg_log_loss"]))
    val_ll = float(-np.mean(cart_cv["test_neg_log_loss"]))
    results["CART_Sem_Poda"] = {
        "family": "Árvore (CART)",
        "estimator": cart_unpruned_pipe,
        "best_params": {"model__max_depth": None},
        "cv_pr_auc": val_pr,
        "train_pr_auc": train_pr,
        "train_log_loss": train_ll,
        "val_log_loss": val_ll,
        "device": "CPU",
        "search_time_s": t_cart_unpruned,
    }
    print(
        f"[3/8] CART Sem Poda (CPU)       | CV PR-AUC = {val_pr:.4f} "
        f"(Treino={train_pr:.4f}, Gap={train_pr - val_pr:.4f}, Val LogLoss={val_ll:.4f}) "
        f"| {t_cart_unpruned:.1f}s"
    )

    # 4. Família 2: Árvore CART podada (CPU)
    t0 = time.perf_counter()
    cart_pruned_search = GridSearchCV(
        estimator=_make_pipeline(DecisionTreeClassifier(random_state=RANDOM_SEED)),
        param_grid={
            "model__max_depth": [3, 5, 8, 12],
            "model__min_samples_leaf": [10, 50, 100],
        },
        scoring="average_precision",
        cv=cv,
        n_jobs=cpu_jobs,
        refit=True,
    )
    cart_pruned_search.fit(X_dev, y_dev)
    t_cart_pruned = time.perf_counter() - t0
    results["CART_Podada"] = {
        "family": "Árvore (CART)",
        "estimator": cart_pruned_search.best_estimator_,
        "best_params": cart_pruned_search.best_params_,
        "cv_pr_auc": float(cart_pruned_search.best_score_),
        "device": "CPU",
        "search_time_s": t_cart_pruned,
    }
    print(
        f"[4/8] CART Podada (CPU)         | CV PR-AUC = {cart_pruned_search.best_score_:.4f} "
        f"| params={cart_pruned_search.best_params_} | {t_cart_pruned:.1f}s"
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
        n_jobs=cpu_jobs,
        refit=True,
    )
    svc_search.fit(X_dev, y_dev)
    t_svc = time.perf_counter() - t0
    results["LinearSVC_Calibrado"] = {
        "family": "Margem Máxima (SVM)",
        "estimator": svc_search.best_estimator_,
        "best_params": svc_search.best_params_,
        "cv_pr_auc": float(svc_search.best_score_),
        "device": "CPU",
        "search_time_s": t_svc,
    }
    print(
        f"[5/8] LinearSVC Calibrado (CPU) | CV PR-AUC = {svc_search.best_score_:.4f} "
        f"| params={svc_search.best_params_} | {t_svc:.1f}s"
    )

    # 6. Família 3: MLP em PyTorch CUDA (GPU com fallback CPU)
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
        n_jobs=gpu_jobs,
        refit=True,
    )
    mlp_search.fit(X_dev, y_dev)
    _sync_if_cuda(True)
    t_mlp = time.perf_counter() - t0
    results["MLP_PyTorch"] = {
        "family": "Rede Neural (MLP)",
        "estimator": mlp_search.best_estimator_,
        "best_params": mlp_search.best_params_,
        "cv_pr_auc": float(mlp_search.best_score_),
        "device": DEVICE.upper(),
        "search_time_s": t_mlp,
    }
    print(
        f"[6/8] MLP PyTorch ({DEVICE.upper():4s})        | CV PR-AUC = {mlp_search.best_score_:.4f} "
        f"| params={mlp_search.best_params_} | {t_mlp:.1f}s"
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
        n_jobs=cpu_jobs,
        refit=True,
    )
    rf_search.fit(X_dev, y_dev)
    t_rf = time.perf_counter() - t0
    results["RandomForest"] = {
        "family": "Ensemble (Bagging)",
        "estimator": rf_search.best_estimator_,
        "best_params": rf_search.best_params_,
        "cv_pr_auc": float(rf_search.best_score_),
        "device": "CPU",
        "search_time_s": t_rf,
    }
    print(
        f"[7/8] RandomForest (CPU)        | CV PR-AUC = {rf_search.best_score_:.4f} "
        f"| params={rf_search.best_params_} | {t_rf:.1f}s"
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
            "model__n_estimators": [100, 300, 500],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__max_depth": [3, 5, 7],
            "model__subsample": [0.8, 1.0],
        },
        n_iter=24,
        scoring="average_precision",
        cv=cv,
        n_jobs=gpu_jobs,
        random_state=RANDOM_SEED,
        refit=True,
    )
    xgb_search.fit(X_dev, y_dev)
    _sync_if_cuda(True)
    t_xgb = time.perf_counter() - t0
    results["XGBoost"] = {
        "family": "Ensemble (Boosting)",
        "estimator": xgb_search.best_estimator_,
        "best_params": xgb_search.best_params_,
        "cv_pr_auc": float(xgb_search.best_score_),
        "device": DEVICE.upper(),
        "search_time_s": t_xgb,
    }
    print(
        f"[8/8] XGBoost ({DEVICE.upper():4s})            | CV PR-AUC = {xgb_search.best_score_:.4f} "
        f"| params={xgb_search.best_params_} | {t_xgb:.1f}s"
    )

    for model_name, info in results.items():
        summary_rows.append(
            {
                "modelo": model_name,
                "familia": info["family"],
                "dispositivo": info["device"],
                "cv_pr_auc": round(info["cv_pr_auc"], 6),
                "tempo_busca_s": round(info["search_time_s"], 2),
                "melhores_hiperparametros": json.dumps(info["best_params"], ensure_ascii=False),
            }
        )

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(summary_rows).sort_values("cv_pr_auc", ascending=False)
    csv_path = save_dir / "cv_model_selection.csv"
    json_path = save_dir / "cv_model_selection.json"
    summary_df.to_csv(csv_path, index=False)

    json_payload = {
        name: {k: v for k, v in info.items() if k != "estimator"}
        for name, info in results.items()
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2, ensure_ascii=False)

    print("-" * 72)
    print(f"[Salvo] {csv_path}")
    print(f"[Salvo] {json_path}")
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
    save_path: Path | str = FIGURES_DIR / "fig3_sensibilidade_boosting.png",
) -> Path:
    """Gera curvas de sensibilidade do XGBoost variando M em [50, 500] e eta em {0.01, 0.05, 0.1}."""
    set_global_seed(RANDOM_SEED)
    cv = get_cv_splitter(n_splits=5, random_state=RANDOM_SEED)
    m_values = list(range(50, 501, 50))
    etas = [0.01, 0.05, 0.1]
    colors = {0.01: "#2b5c8f", 0.05: "#1b9e77", 0.1: "#d95f02"}

    print("\n[Figura 3] Calculando sensibilidade do XGBoost (M em [50, 500], eta em {0.01, 0.05, 0.1})...")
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
                max_depth=5,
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
        f"Sensibilidade do XGBoost ({DEVICE.upper()}): Taxa de Aprendizado (η) vs. Número de Árvores (M)",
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


def run_phase2() -> dict[str, dict[str, Any]]:
    """Executa toda a Fase 2: busca de hiperparâmetros e gráficos de viés-variância/boosting."""
    print_device_info()
    df = load_and_clean_data(DATA_PATH)
    X_dev, _, y_dev, _ = split_dev_test(df)

    results = train_and_select_models(X_dev, y_dev)
    plot_bias_variance_curves(X_dev, y_dev)
    plot_boosting_sensitivity(X_dev, y_dev)
    return results


if __name__ == "__main__":
    run_phase2()
