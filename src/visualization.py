"""Visualizações complementares de treinamento, folds, otimização e fronteira de Pareto."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.model_selection import cross_validate, learning_curve

from src.device import DEVICE, RANDOM_SEED, get_n_jobs, print_device_info, set_global_seed
from src.models import build_default_model_pipelines, train_and_select_models
from src.preprocessing import (
    DATA_PATH,
    FIGURES_DIR,
    METRICS_DIR,
    get_cv_splitter,
    load_and_clean_data,
    split_dev_test,
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "XGBoost": "XGBoost",
    "RandomForest": "Random Forest",
    "MLP_PyTorch": "MLP PyTorch",
    "CART_Podada": "CART Podada",
    "LogReg_L2": "LogReg L2",
    "LogReg_L1": "LogReg L1",
    "LinearSVC_Calibrado": "LinearSVC Calib.",
    "CART_Sem_Poda": "CART Sem Poda",
}

FAMILY_COLORS: dict[str, str] = {
    "Ensemble (Boosting)": "#2b5c8f",
    "Ensemble (Bagging)": "#1b9e77",
    "Rede Neural (MLP)": "#7570b3",
    "Árvore (CART)": "#d95f02",
    "Linear (GLM)": "#e7298a",
    "Margem Máxima (SVM)": "#66a61e",
}


def _display_name(model_name: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)


def _compute_pareto_mask(costs: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Identifica pontos na fronteira de Pareto (minimizar custo, maximizar score)."""
    n = len(costs)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (
                costs[j] <= costs[i]
                and scores[j] >= scores[i]
                and (costs[j] < costs[i] or scores[j] > scores[i])
            ):
                is_pareto[i] = False
                break
    return is_pareto


def plot_mlp_training_curves(
    mlp_history: pd.DataFrame | list[dict[str, Any]] | None = None,
    best_epoch: int | None = None,
    metrics_dir: Path | str = METRICS_DIR,
    save_path: Path | str = FIGURES_DIR / "fig8_treinamento_mlp_epocas.png",
) -> Path:
    """Gera Fig. 8: curvas por época da MLP PyTorch (BCE Loss e PR-AUC com Early Stopping)."""
    metrics_dir = Path(metrics_dir)
    if mlp_history is None:
        hist_path = metrics_dir / "mlp_training_history.csv"
        if not hist_path.exists():
            raise FileNotFoundError(
                f"Histórico da MLP não encontrado em {hist_path}. Execute a Fase 2 primeiro."
            )
        hist_df = pd.read_csv(hist_path)
    elif isinstance(mlp_history, pd.DataFrame):
        hist_df = mlp_history.copy()
    else:
        hist_df = pd.DataFrame(mlp_history)

    if best_epoch is None:
        if "best_epoch" in hist_df.columns:
            best_epoch = int(hist_df["best_epoch"].iloc[0])
        else:
            best_idx = int(hist_df["val_loss"].idxmin())
            best_epoch = int(hist_df.loc[best_idx, "epoch"])

    best_row = hist_df.loc[hist_df["epoch"] == best_epoch].iloc[0]
    epochs = hist_df["epoch"].to_numpy()

    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    # Painel (a): BCE Loss
    axes[0].plot(
        epochs,
        hist_df["train_loss"],
        marker="o",
        markersize=3.8,
        linewidth=2.0,
        color="#2b5c8f",
        label="Treino (BCE Loss)",
    )
    axes[0].plot(
        epochs,
        hist_df["val_loss"],
        marker="s",
        markersize=3.8,
        linewidth=2.2,
        color="#d95f02",
        label="Validação Interna (BCE Loss)",
    )
    axes[0].axvline(
        best_epoch,
        color="#1b9e77",
        linestyle="--",
        linewidth=1.8,
        label=f"Melhor Época / Early Stopping (e = {best_epoch})",
    )
    axes[0].scatter(
        [best_epoch],
        [best_row["val_loss"]],
        color="#1b9e77",
        s=90,
        zorder=5,
        edgecolor="black",
        linewidth=0.8,
    )
    max_ep = int(epochs.max())
    ann_dx = 14 if best_epoch <= max_ep * 0.62 else -145
    axes[0].annotate(
        f"Min Val Loss = {best_row['val_loss']:.4f}\n(Época {best_epoch})",
        xy=(best_epoch, best_row["val_loss"]),
        xytext=(ann_dx, -48),
        textcoords="offset points",
        fontsize=9.5,
        fontweight="bold",
        color="#1b9e77",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#1b9e77", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": "#1b9e77", "lw": 1.2},
    )
    axes[0].set_title("(a) Função de Perda (BCEWithLogitsLoss) por Época", fontsize=12.5, fontweight="bold")
    axes[0].set_xlabel("Época", fontsize=11.5)
    axes[0].set_ylabel("Binary Cross-Entropy Loss (menor é melhor)", fontsize=11.5)
    axes[0].legend(fontsize=9.5, loc="upper right")

    # Painel (b): PR-AUC
    axes[1].plot(
        epochs,
        hist_df["train_pr_auc"],
        marker="o",
        markersize=3.8,
        linewidth=2.0,
        color="#2b5c8f",
        label="Treino (PR-AUC)",
    )
    axes[1].plot(
        epochs,
        hist_df["val_pr_auc"],
        marker="s",
        markersize=3.8,
        linewidth=2.2,
        color="#d95f02",
        label="Validação Interna (PR-AUC)",
    )
    axes[1].axvline(
        best_epoch,
        color="#1b9e77",
        linestyle="--",
        linewidth=1.8,
        label=f"Melhor Época (e = {best_epoch})",
    )
    axes[1].scatter(
        [best_epoch],
        [best_row["val_pr_auc"]],
        color="#1b9e77",
        s=90,
        zorder=5,
        edgecolor="black",
        linewidth=0.8,
    )
    axes[1].annotate(
        f"Val PR-AUC = {best_row['val_pr_auc']:.4f}\nTreino = {best_row['train_pr_auc']:.4f}",
        xy=(best_epoch, best_row["val_pr_auc"]),
        xytext=(ann_dx, -42),
        textcoords="offset points",
        fontsize=9.5,
        fontweight="bold",
        color="#1b9e77",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#1b9e77", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": "#1b9e77", "lw": 1.2},
    )
    axes[1].set_title("(b) PR-AUC (Average Precision) por Época", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("Época", fontsize=11.5)
    axes[1].set_ylabel("PR-AUC (maior é melhor)", fontsize=11.5)
    axes[1].legend(fontsize=9.5, loc="lower right")

    fig.suptitle(
        f"Dinâmica de Treinamento da Rede Neural PyTorchMLPClassifier ({DEVICE.upper()}) — Convergência e Early Stopping",
        fontsize=13.8,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Salvo] {save_path}")
    return save_path


def plot_learning_curves(
    models_results: dict[str, dict[str, Any]] | None = None,
    X_dev: pd.DataFrame | None = None,
    y_dev: pd.Series | None = None,
    lc_df: pd.DataFrame | None = None,
    metrics_dir: Path | str = METRICS_DIR,
    save_path: Path | str = FIGURES_DIR / "fig9_learning_curve_amostras.png",
) -> tuple[Path, pd.DataFrame]:
    """Gera Fig. 9: Learning Curves (PR-AUC vs. tamanho da amostra de treino, 5-Fold CV)."""
    set_global_seed(RANDOM_SEED)
    selected_models = [
        ("XGBoost", "#2b5c8f", True),
        ("RandomForest", "#1b9e77", False),
        ("MLP_PyTorch", "#7570b3", True),
        ("LogReg_L2", "#e7298a", False),
    ]
    curve_data: dict[str, dict[str, np.ndarray]] = {}
    metrics_dir = Path(metrics_dir)

    if lc_df is not None:
        selected_models = [m for m in selected_models if m[0] in set(lc_df["modelo"])]
        for model_name, _, _ in selected_models:
            sub = lc_df.loc[lc_df["modelo"] == model_name].sort_values("n_amostras_treino")
            curve_data[model_name] = {
                "sizes": sub["n_amostras_treino"].to_numpy(dtype=int),
                "tr_mean": sub["train_pr_auc_mean"].to_numpy(dtype=float),
                "tr_std": sub["train_pr_auc_std"].to_numpy(dtype=float),
                "va_mean": sub["val_pr_auc_mean"].to_numpy(dtype=float),
                "va_std": sub["val_pr_auc_std"].to_numpy(dtype=float),
            }
    else:
        if models_results is None or X_dev is None or y_dev is None:
            raise ValueError("Forneça models_results/X_dev/y_dev ou lc_df para plot_learning_curves.")
        cv = get_cv_splitter(n_splits=5, random_state=RANDOM_SEED)
        cpu_jobs = get_n_jobs(is_gpu_estimator=False)
        gpu_jobs = get_n_jobs(is_gpu_estimator=True)
        train_fractions = np.linspace(0.15, 1.0, 6)
        selected_models = [m for m in selected_models if m[0] in models_results]

        print("\n[Figura 9] Calculando Learning Curves por tamanho do dataset (5-Fold CV)...")
        curve_rows: list[dict[str, Any]] = []

        for model_name, _, is_gpu in selected_models:
            est = clone(models_results[model_name]["estimator"])
            sizes, train_scores, val_scores = learning_curve(
                estimator=est,
                X=X_dev,
                y=y_dev,
                train_sizes=train_fractions,
                cv=cv,
                scoring="average_precision",
                n_jobs=gpu_jobs if is_gpu else cpu_jobs,
                shuffle=True,
                random_state=RANDOM_SEED,
            )
            tr_mean = train_scores.mean(axis=1)
            tr_std = train_scores.std(axis=1)
            va_mean = val_scores.mean(axis=1)
            va_std = val_scores.std(axis=1)
            curve_data[model_name] = {
                "sizes": sizes,
                "tr_mean": tr_mean,
                "tr_std": tr_std,
                "va_mean": va_mean,
                "va_std": va_std,
            }
            for i, sz in enumerate(sizes):
                curve_rows.append(
                    {
                        "modelo": model_name,
                        "n_amostras_treino": int(sz),
                        "train_pr_auc_mean": round(float(tr_mean[i]), 6),
                        "train_pr_auc_std": round(float(tr_std[i]), 6),
                        "val_pr_auc_mean": round(float(va_mean[i]), 6),
                        "val_pr_auc_std": round(float(va_std[i]), 6),
                    }
                )
            print(
                f"  - {model_name:14s} | n={sizes[-1]:5d} | "
                f"Treino={tr_mean[-1]:.4f} | Val={va_mean[-1]:.4f} ± {va_std[-1]:.4f}"
            )

        lc_df = pd.DataFrame(curve_rows)
        metrics_dir.mkdir(parents=True, exist_ok=True)
        lc_csv = metrics_dir / "learning_curves.csv"
        lc_df.to_csv(lc_csv, index=False)
        print(f"[Salvo] {lc_csv}")

    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True)
    axes_flat = axes.ravel()

    for idx, (model_name, color, _) in enumerate(selected_models):
        ax = axes_flat[idx]
        d = curve_data[model_name]
        sizes = d["sizes"]

        ax.plot(
            sizes,
            d["tr_mean"],
            marker="o",
            markersize=5,
            linestyle="--",
            linewidth=1.8,
            color=color,
            alpha=0.80,
            label="Treino (PR-AUC)",
        )
        ax.fill_between(
            sizes,
            d["tr_mean"] - d["tr_std"],
            d["tr_mean"] + d["tr_std"],
            color=color,
            alpha=0.10,
        )

        ax.plot(
            sizes,
            d["va_mean"],
            marker="s",
            markersize=5.5,
            linewidth=2.4,
            color=color,
            label="Validação 5-Fold CV (PR-AUC)",
        )
        ax.fill_between(
            sizes,
            d["va_mean"] - d["va_std"],
            d["va_mean"] + d["va_std"],
            color=color,
            alpha=0.18,
        )

        gap = float(d["tr_mean"][-1] - d["va_mean"][-1])
        ax.set_title(
            f"({chr(97 + idx)}) {_display_name(model_name)} — "
            f"Val Final = {d['va_mean'][-1]:.4f} (Gap = {gap:.4f})",
            fontsize=12,
            fontweight="bold",
        )
        legend_loc = "upper right" if idx >= 2 else "lower right"
        ax.legend(fontsize=9.5, loc=legend_loc)
        ax.grid(True, alpha=0.35)

    for ax in axes[1, :]:
        ax.set_xlabel("Número de Amostras de Treinamento", fontsize=11.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("PR-AUC (Average Precision)", fontsize=11.5)

    fig.suptitle(
        "Curvas de Aprendizado (Learning Curves): Escalabilidade de Dados por Família de Modelos (5-Fold CV)",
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
    return save_path, lc_df


def plot_cv_folds_analysis(
    folds_df: pd.DataFrame | None = None,
    metrics_dir: Path | str = METRICS_DIR,
    save_path: Path | str = FIGURES_DIR / "fig10_validacao_cruzada_folds.png",
) -> Path:
    """Gera Fig. 10: Boxplot da distribuição dos 5 folds + Heatmap individual por fold."""
    metrics_dir = Path(metrics_dir)
    if folds_df is None:
        folds_path = metrics_dir / "cv_folds_scores.csv"
        if not folds_path.exists():
            raise FileNotFoundError(
                f"Arquivo de folds não encontrado em {folds_path}. Execute a Fase 2 primeiro."
            )
        folds_df = pd.read_csv(folds_path)

    df = folds_df.sort_values("media", ascending=False).reset_index(drop=True)
    fold_cols = [c for c in df.columns if c.startswith("fold_")]
    n_folds = len(fold_cols)

    df["label"] = df["modelo"].map(_display_name)
    order = df["label"].tolist()

    long_df = df.melt(
        id_vars=["modelo", "label", "familia"],
        value_vars=fold_cols,
        var_name="fold",
        value_name="pr_auc",
    )
    long_df["fold_label"] = long_df["fold"].str.replace("fold_", "Fold ", regex=False)

    sns.set_theme(style="whitegrid", font_scale=1.03)
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Painel (a): Boxplot horizontal + pontos individuais + média
    palette = {
        row["label"]: FAMILY_COLORS.get(row["familia"], "#2b5c8f")
        for _, row in df.iterrows()
    }
    sns.boxplot(
        data=long_df,
        y="label",
        x="pr_auc",
        order=order,
        hue="label",
        palette=palette,
        dodge=False,
        legend=False,
        width=0.58,
        boxprops={"alpha": 0.45, "edgecolor": "#333333", "linewidth": 1.1},
        whiskerprops={"color": "#333333", "linewidth": 1.1},
        capprops={"color": "#333333", "linewidth": 1.1},
        medianprops={"color": "#111111", "linewidth": 2.0},
        fliersize=0,
        ax=axes[0],
    )
    sns.stripplot(
        data=long_df,
        y="label",
        x="pr_auc",
        order=order,
        color="#1f1f1f",
        size=5.5,
        alpha=0.85,
        jitter=0.12,
        ax=axes[0],
    )

    # Marca média e anota média ± DP
    x_min = float(long_df["pr_auc"].min())
    x_max = float(long_df["pr_auc"].max())
    axes[0].set_xlim(max(0.22, x_min - 0.03), min(0.72, x_max + 0.115))
    for i, row in df.iterrows():
        axes[0].scatter(
            row["media"],
            i,
            marker="D",
            s=48,
            color="#d95f02",
            edgecolor="white",
            linewidth=0.7,
            zorder=6,
            label="Média 5-Fold" if i == 0 else None,
        )
        axes[0].text(
            float(row[fold_cols].max()) + 0.008,
            i,
            f"{row['media']:.4f} ± {row['desvio_padrao']:.4f}",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color="#222222",
        )

    axes[0].set_title("(a) Distribuição e Estabilidade do PR-AUC nos 5 Folds", fontsize=12.5, fontweight="bold")
    axes[0].set_xlabel("PR-AUC (Validação Cruzada — 5 Folds)", fontsize=11.5)
    axes[0].set_ylabel("")
    axes[0].legend(fontsize=9.5, loc="lower right")

    # Painel (b): Heatmap individual por fold + linha de média dos folds (modelos otimizados)
    heat_matrix = df.set_index("label")[fold_cols].copy()
    heat_matrix.columns = [f"Fold {k}" for k in range(1, n_folds + 1)]
    heat_matrix["Média"] = df.set_index("label")["media"]

    # Linha extra de média por fold (excluindo CART Sem Poda para não distorcer a escala)
    tuned_rows = heat_matrix.drop(index=[_display_name("CART_Sem_Poda")], errors="ignore")
    mean_row = pd.DataFrame([tuned_rows.mean(axis=0)], index=["Média (Modelos Tunados)"])
    heat_full = pd.concat([heat_matrix, mean_row], axis=0)

    # Usa vmin baseado nos modelos tunados para manter contraste fino entre os melhores modelos
    vmin_contrast = float(tuned_rows.values.min()) - 0.015
    vmax_contrast = float(tuned_rows.values.max()) + 0.005

    sns.heatmap(
        heat_full,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        vmin=vmin_contrast,
        vmax=vmax_contrast,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "PR-AUC (Validação)", "shrink": 0.90},
        annot_kws={"fontsize": 9.5},
        ax=axes[1],
    )
    # Linhas separadoras visuais para coluna Média e linha de Média por Fold
    axes[1].axvline(n_folds, color="#111111", linewidth=2.0)
    axes[1].axhline(len(heat_matrix), color="#111111", linewidth=2.0)
    axes[1].set_title("(b) Desempenho Individual por Fold (PR-AUC)", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="y", rotation=0)

    fig.suptitle(
        "Validação Cruzada Estratificada (5-Fold CV em X_dev): Estabilidade e Sensibilidade por Fold",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Salvo] {save_path}")
    return save_path


def evaluate_before_after_optimization(
    models_results: dict[str, dict[str, Any]],
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    metrics_dir: Path | str = METRICS_DIR,
) -> pd.DataFrame:
    """Compara PR-AUC em 5-Fold CV com hiperparâmetros padrão vs. otimizados."""
    set_global_seed(RANDOM_SEED)
    cv = get_cv_splitter(n_splits=5, random_state=RANDOM_SEED)
    cpu_jobs = get_n_jobs(is_gpu_estimator=False)
    gpu_jobs = get_n_jobs(is_gpu_estimator=True)

    default_pipelines = build_default_model_pipelines()
    rows: list[dict[str, Any]] = []

    print("\n[Otimização] Avaliando modelos com hiperparâmetros padrão (5-Fold CV)...")
    for model_name, (default_pipe, is_gpu) in default_pipelines.items():
        if model_name not in models_results:
            continue

        opt_info = models_results[model_name]
        opt_mean = float(opt_info["cv_pr_auc"])
        opt_std = float(opt_info.get("cv_pr_auc_std", 0.0))

        # Reaproveita CART_Sem_Poda como baseline padrão de CART_Podada (exatamente DecisionTree padrão)
        if model_name == "CART_Podada" and "CART_Sem_Poda" in models_results:
            base_mean = float(models_results["CART_Sem_Poda"]["cv_pr_auc"])
            base_std = float(models_results["CART_Sem_Poda"].get("cv_pr_auc_std", 0.0))
        else:
            cv_res = cross_validate(
                default_pipe,
                X_dev,
                y_dev,
                cv=cv,
                scoring="average_precision",
                n_jobs=gpu_jobs if is_gpu else cpu_jobs,
            )
            base_mean = float(np.mean(cv_res["test_score"]))
            base_std = float(np.std(cv_res["test_score"]))

        delta_abs = opt_mean - base_mean
        delta_pct = (delta_abs / base_mean) * 100.0 if base_mean > 0 else 0.0

        rows.append(
            {
                "modelo": model_name,
                "familia": opt_info["family"],
                "pr_auc_padrao": round(base_mean, 6),
                "pr_auc_padrao_std": round(base_std, 6),
                "pr_auc_otimizado": round(opt_mean, 6),
                "pr_auc_otimizado_std": round(opt_std, 6),
                "ganho_absoluto": round(delta_abs, 6),
                "ganho_relativo_pct": round(delta_pct, 2),
            }
        )
        print(
            f"  - {model_name:19s} | Padrão={base_mean:.4f} -> Otimizado={opt_mean:.4f} "
            f"| Δ={delta_abs:+.4f} ({delta_pct:+.2f}%)"
        )

    comp_df = pd.DataFrame(rows).sort_values("pr_auc_otimizado", ascending=False).reset_index(drop=True)
    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_csv = metrics_dir / "optimization_before_after.csv"
    comp_df.to_csv(out_csv, index=False)
    print(f"[Salvo] {out_csv}")
    return comp_df


def plot_optimization_comparison_and_history(
    before_after_df: pd.DataFrame | None = None,
    search_df: pd.DataFrame | None = None,
    metrics_dir: Path | str = METRICS_DIR,
    save_path: Path | str = FIGURES_DIR / "fig11_otimizacao_antes_depois_e_historico.png",
) -> Path:
    """Gera Fig. 11: Antes vs. Depois da Otimização + Histórico da Busca (XGBoost)."""
    metrics_dir = Path(metrics_dir)
    if before_after_df is None:
        comp_path = metrics_dir / "optimization_before_after.csv"
        if not comp_path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {comp_path}")
        before_after_df = pd.read_csv(comp_path)

    if search_df is None:
        search_path = metrics_dir / "hyperparameter_search.csv"
        if not search_path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {search_path}")
        search_df = pd.read_csv(search_path)

    comp = before_after_df.sort_values("pr_auc_otimizado", ascending=False).reset_index(drop=True)
    labels = [_display_name(m) for m in comp["modelo"]]
    x = np.arange(len(comp))
    width = 0.37

    sns.set_theme(style="whitegrid", font_scale=1.03)
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Painel (a): Barras agrupadas Padrão vs. Otimizado
    bars_base = axes[0].bar(
        x - width / 2,
        comp["pr_auc_padrao"],
        width=width,
        yerr=comp["pr_auc_padrao_std"],
        capsize=3.5,
        color="#9ebcda",
        edgecolor="#2b5c8f",
        linewidth=0.9,
        label="Hiperparâmetros Padrão",
    )
    bars_opt = axes[0].bar(
        x + width / 2,
        comp["pr_auc_otimizado"],
        width=width,
        yerr=comp["pr_auc_otimizado_std"],
        capsize=3.5,
        color="#2b5c8f",
        edgecolor="#111111",
        linewidth=0.9,
        label="Hiperparâmetros Otimizados",
    )

    for i, row in comp.iterrows():
        top_y = max(
            float(row["pr_auc_padrao"] + row["pr_auc_padrao_std"]),
            float(row["pr_auc_otimizado"] + row["pr_auc_otimizado_std"]),
        )
        gain_pct = float(row["ganho_relativo_pct"])
        gain_color = "#1b9e77" if gain_pct > 0.5 else ("#555555" if abs(gain_pct) <= 0.5 else "#c0392b")
        axes[0].text(
            x[i],
            top_y + 0.012,
            f"{gain_pct:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=gain_color,
        )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=22, ha="right", fontsize=10)
    axes[0].set_ylim(0.20, float(comp["pr_auc_otimizado"].max()) + 0.085)
    axes[0].set_ylabel("PR-AUC Médio (5-Fold CV em X_dev)", fontsize=11.5)
    axes[0].set_title("(a) Impacto da Otimização: Padrão vs. Otimizado", fontsize=12.5, fontweight="bold")
    axes[0].legend(fontsize=9.8, loc="lower left")

    # Painel (b): Histórico da otimização (XGBoost RandomizedSearchCV)
    xgb_df = search_df.loc[search_df["modelo"] == "XGBoost"].sort_values("trial").reset_index(drop=True)
    trials = xgb_df["trial"].to_numpy()
    scores = xgb_df["mean_test_score"].to_numpy()
    cum_best = np.maximum.accumulate(scores)
    best_idx = int(np.argmax(scores))

    axes[1].scatter(
        trials,
        scores,
        s=58,
        alpha=0.78,
        color="#2b5c8f",
        edgecolor="white",
        linewidth=0.6,
        zorder=4,
        label="Configuração Avaliada (PR-AUC CV)",
    )
    axes[1].step(
        trials,
        cum_best,
        where="post",
        color="#d95f02",
        linewidth=2.4,
        zorder=5,
        label="Melhor PR-AUC Acumulado",
    )
    axes[1].scatter(
        [trials[best_idx]],
        [scores[best_idx]],
        marker="*",
        s=220,
        color="#d95f02",
        edgecolor="black",
        linewidth=0.8,
        zorder=6,
        label=f"Melhor Configuração (Tentativa {int(trials[best_idx])}: {scores[best_idx]:.4f})",
    )

    xgb_base_rows = comp.loc[comp["modelo"] == "XGBoost", "pr_auc_padrao"]
    if not xgb_base_rows.empty:
        xgb_base = float(xgb_base_rows.iloc[0])
        axes[1].axhline(
            xgb_base,
            color="#666666",
            linestyle="--",
            linewidth=1.5,
            label=f"XGBoost Padrão (PR-AUC = {xgb_base:.4f})",
        )

    axes[1].set_title("(b) Histórico da Otimização — XGBoost (RandomizedSearchCV)", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("Tentativa (Iteração da Busca)", fontsize=11.5)
    axes[1].set_ylabel("PR-AUC Médio (5-Fold CV)", fontsize=11.5)
    axes[1].set_xticks(range(1, len(trials) + 1, 2))
    axes[1].legend(fontsize=9.0, loc="lower right")

    fig.suptitle(
        "Efeito e Convergência da Otimização de Hiperparâmetros (5-Fold CV, Métrica = PR-AUC)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Salvo] {save_path}")
    return save_path


def _highlight_best_cell(ax: plt.Axes, pivot: pd.DataFrame) -> None:
    """Destaca a célula de maior PR-AUC em um heatmap com borda laranja."""
    arr = pivot.to_numpy(dtype=float)
    if np.all(np.isnan(arr)):
        return
    best_flat = int(np.nanargmax(arr))
    r, c = np.unravel_index(best_flat, arr.shape)
    ax.add_patch(
        patches.Rectangle(
            (c, r),
            1,
            1,
            fill=False,
            edgecolor="#d95f02",
            linewidth=2.8,
            clip_on=False,
        )
    )


def plot_hyperparameter_heatmaps(
    search_df: pd.DataFrame | None = None,
    metrics_dir: Path | str = METRICS_DIR,
    save_path: Path | str = FIGURES_DIR / "fig12_heatmaps_hiperparametros.png",
) -> Path:
    """Gera Fig. 12: Heatmaps 2D de hiperparâmetros a partir do cv_results_ (4 modelos)."""
    metrics_dir = Path(metrics_dir)
    if search_df is None:
        search_path = metrics_dir / "hyperparameter_search.csv"
        if not search_path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {search_path}")
        search_df = pd.read_csv(search_path)

    sns.set_theme(style="white", font_scale=1.02)
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # (a) CART Podada: max_depth x min_samples_leaf
    cart_df = search_df.loc[search_df["modelo"] == "CART_Podada"].copy()
    cart_pivot = cart_df.pivot_table(
        index="param_model__max_depth",
        columns="param_model__min_samples_leaf",
        values="mean_test_score",
        aggfunc="max",
    )
    cart_pivot.index = [int(float(i)) for i in cart_pivot.index]
    cart_pivot.columns = [int(float(c)) for c in cart_pivot.columns]
    sns.heatmap(
        cart_pivot,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        linewidths=0.6,
        cbar_kws={"label": "PR-AUC CV"},
        ax=axes[0, 0],
    )
    _highlight_best_cell(axes[0, 0], cart_pivot)
    axes[0, 0].set_title("(a) CART Podada: max_depth × min_samples_leaf", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("min_samples_leaf", fontsize=11)
    axes[0, 0].set_ylabel("max_depth", fontsize=11)

    # (b) Random Forest: max_depth x n_estimators (máximo sobre max_features)
    rf_df = search_df.loc[search_df["modelo"] == "RandomForest"].copy()
    rf_df["depth_label"] = rf_df["param_model__max_depth"].apply(
        lambda v: "None" if pd.isna(v) or str(v) == "None" else str(int(float(v)))
    )
    depth_order = [d for d in ["6", "10", "15", "None"] if d in set(rf_df["depth_label"])]
    rf_pivot = rf_df.pivot_table(
        index="depth_label",
        columns="param_model__n_estimators",
        values="mean_test_score",
        aggfunc="max",
    ).reindex(depth_order)
    rf_pivot.columns = [int(float(c)) for c in rf_pivot.columns]
    sns.heatmap(
        rf_pivot,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        linewidths=0.6,
        cbar_kws={"label": "Melhor PR-AUC CV"},
        ax=axes[0, 1],
    )
    _highlight_best_cell(axes[0, 1], rf_pivot)
    axes[0, 1].set_title("(b) Random Forest: max_depth × n_estimators (max sobre max_features)", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("n_estimators", fontsize=11)
    axes[0, 1].set_ylabel("max_depth", fontsize=11)

    # (c) MLP PyTorch: lr x dropout (máximo sobre weight_decay)
    mlp_df = search_df.loc[search_df["modelo"] == "MLP_PyTorch"].copy()
    mlp_pivot = mlp_df.pivot_table(
        index="param_model__lr",
        columns="param_model__dropout",
        values="mean_test_score",
        aggfunc="max",
    )
    sns.heatmap(
        mlp_pivot,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        linewidths=0.6,
        cbar_kws={"label": "Melhor PR-AUC CV"},
        ax=axes[1, 0],
    )
    _highlight_best_cell(axes[1, 0], mlp_pivot)
    axes[1, 0].set_title("(c) MLP PyTorch: learning_rate × dropout (max sobre weight_decay)", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("dropout", fontsize=11)
    axes[1, 0].set_ylabel("learning_rate (lr)", fontsize=11)

    # (d) XGBoost: learning_rate x n_estimators (melhor PR-AUC no RandomizedSearchCV)
    xgb_df = search_df.loc[search_df["modelo"] == "XGBoost"].copy()
    xgb_pivot = xgb_df.pivot_table(
        index="param_model__learning_rate",
        columns="param_model__n_estimators",
        values="mean_test_score",
        aggfunc="max",
    )
    xgb_pivot.columns = [int(float(c)) for c in xgb_pivot.columns]
    axes[1, 1].set_facecolor("#e9ecef")
    sns.heatmap(
        xgb_pivot,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        linewidths=0.6,
        cbar_kws={"label": "Melhor PR-AUC CV"},
        ax=axes[1, 1],
    )
    _highlight_best_cell(axes[1, 1], xgb_pivot)
    axes[1, 1].set_title("(d) XGBoost: learning_rate × n_estimators (max sobre depth/subsample)", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("n_estimators", fontsize=11)
    axes[1, 1].set_ylabel("learning_rate (η)", fontsize=11)

    fig.suptitle(
        "Superfícies de Hiperparâmetros (Heatmaps do cv_results_ — Borda Laranja = Melhor Célula)",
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


def plot_pareto_frontier(
    test_results_df: pd.DataFrame | None = None,
    metrics_dir: Path | str = METRICS_DIR,
    save_path: Path | str = FIGURES_DIR / "fig13_fronteira_pareto.png",
) -> tuple[Path, pd.DataFrame]:
    """Gera Fig. 13: Fronteira de Pareto (PR-AUC no Teste vs. Tempo de Treino e Latência)."""
    metrics_dir = Path(metrics_dir)
    if test_results_df is None:
        test_csv = metrics_dir / "test_results.csv"
        if not test_csv.exists():
            raise FileNotFoundError(
                f"Tabela de resultados no teste não encontrada em {test_csv}. Execute a Fase 3 primeiro."
            )
        test_results_df = pd.read_csv(test_csv)

    df = test_results_df.copy()
    scores = df["PR-AUC"].to_numpy(dtype=float)
    train_times = df["Tempo de Treino (s)"].to_numpy(dtype=float)
    latencies = df["Latência de Inferência (ms)"].to_numpy(dtype=float)

    pareto_train = _compute_pareto_mask(train_times, scores)
    pareto_latency = _compute_pareto_mask(latencies, scores)

    df["Pareto_Treino"] = pareto_train
    df["Pareto_Latencia"] = pareto_latency

    pareto_export = df[
        [
            "Modelo",
            "Família",
            "Dispositivo (CUDA/CPU)",
            "PR-AUC",
            "Tempo de Treino (s)",
            "Latência de Inferência (ms)",
            "Pareto_Treino",
            "Pareto_Latencia",
        ]
    ].copy()
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pareto_csv = metrics_dir / "pareto_frontier.csv"
    pareto_export.to_csv(pareto_csv, index=False)
    print(f"[Salvo] {pareto_csv}")

    sns.set_theme(style="whitegrid", font_scale=1.04)
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.4))

    panels = [
        (
            axes[0],
            "Tempo de Treino (s)",
            "Pareto_Treino",
            "(a) PR-AUC (Teste) vs. Tempo de Treino (s)",
            "Tempo de Treino em X_dev (segundos, escala log)",
        ),
        (
            axes[1],
            "Latência de Inferência (ms)",
            "Pareto_Latencia",
            "(b) PR-AUC (Teste) vs. Latência de Inferência (ms)",
            "Latência de Inferência em 6.000 amostras (ms, escala log)",
        ),
    ]

    # Offsets personalizados por modelo para evitar sobreposição de rótulos
    label_offsets_train: dict[str, tuple[int, int]] = {
        "MLP_PyTorch": (10, 14),
        "XGBoost": (-10, 14),
        "RandomForest": (-8, -18),
        "CART_Podada": (8, 12),
        "LogReg_L2": (8, 8),
        "LogReg_L1": (8, -15),
        "LinearSVC_Calibrado": (8, -15),
        "CART_Sem_Poda": (8, 6),
    }
    label_offsets_latency: dict[str, tuple[int, int]] = {
        "MLP_PyTorch": (10, 11),
        "XGBoost": (10, -14),
        "RandomForest": (-10, 11),
        "CART_Podada": (10, -16),
        "LogReg_L2": (8, 8),
        "LogReg_L1": (8, -14),
        "LinearSVC_Calibrado": (8, -15),
        "CART_Sem_Poda": (8, 6),
    }

    for panel_idx, (ax, x_col, pareto_col, title, xlabel) in enumerate(panels):
        offsets = label_offsets_train if panel_idx == 0 else label_offsets_latency

        # Linha da fronteira de Pareto ordenada por custo crescente
        front = df.loc[df[pareto_col]].sort_values(x_col)
        ax.plot(
            front[x_col],
            front["PR-AUC"],
            linestyle="--",
            linewidth=2.2,
            color="#d95f02",
            zorder=3,
            label="Fronteira de Pareto (Não-Dominados)",
        )

        # Pontos dominados e não-dominados
        for _, row in df.iterrows():
            is_front = bool(row[pareto_col])
            is_gpu = str(row["Dispositivo (CUDA/CPU)"]).upper() == "CUDA"
            color = "#d95f02" if is_front else "#6c757d"
            marker = "*" if is_front else ("s" if is_gpu else "o")
            size = 240 if is_front else 85

            ax.scatter(
                row[x_col],
                row["PR-AUC"],
                s=size,
                color=color,
                marker=marker,
                edgecolor="black",
                linewidth=0.85,
                alpha=0.95 if is_front else 0.72,
                zorder=5 if is_front else 4,
            )

            dx, dy = offsets.get(str(row["Modelo"]), (8, 6))
            ha = "right" if dx < 0 else "left"
            tag = f"{_display_name(str(row['Modelo']))} ({row['PR-AUC']:.4f})"
            ax.annotate(
                tag,
                xy=(row[x_col], row["PR-AUC"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                fontsize=8.8,
                fontweight="bold" if is_front else "normal",
                color="#b34700" if is_front else "#333333",
                bbox=(
                    {"boxstyle": "round,pad=0.22", "fc": "#fff8f0", "ec": "#d95f02", "alpha": 0.92}
                    if is_front
                    else None
                ),
                arrowprops=(
                    {"arrowstyle": "-", "color": "#d95f02", "lw": 0.9, "alpha": 0.85}
                    if is_front
                    else None
                ),
            )

        # Legenda limpa
        ax.scatter([], [], s=180, color="#d95f02", marker="*", edgecolor="black", label="Modelo na Fronteira de Pareto")
        ax.scatter([], [], s=75, color="#6c757d", marker="o", edgecolor="black", label="Modelo Dominado (CPU)")
        ax.scatter([], [], s=75, color="#6c757d", marker="s", edgecolor="black", label="Modelo Dominado (CUDA)")

        ax.set_xscale("log")
        x_vals = df[x_col].to_numpy(dtype=float)
        right_mult = 3.2 if panel_idx == 0 else 2.2
        ax.set_xlim(x_vals.min() * 0.65, x_vals.max() * right_mult)
        ax.set_ylim(max(0.24, scores.min() - 0.03), min(0.63, scores.max() + 0.055))
        ax.set_title(title, fontsize=12.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=11.5)
        ax.set_ylabel("PR-AUC no Conjunto de Teste Intocado (N = 6.000)", fontsize=11.5)
        ax.legend(fontsize=8.8, loc="lower right")
        ax.grid(True, which="both", alpha=0.28)

    fig.suptitle(
        "Fronteira de Pareto: Compromisso entre Desempenho Preditivo (PR-AUC) e Custo Computacional",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Salvo] {save_path}")
    return save_path, pareto_export


def run_visualizations(
    models_results: dict[str, dict[str, Any]] | None = None,
    test_results_df: pd.DataFrame | None = None,
    X_dev: pd.DataFrame | None = None,
    y_dev: pd.Series | None = None,
    metrics_dir: Path | str = METRICS_DIR,
    figures_dir: Path | str = FIGURES_DIR,
) -> dict[str, Any]:
    """Executa todas as visualizações complementares (Figuras 8 a 13)."""
    metrics_dir = Path(metrics_dir)
    figures_dir = Path(figures_dir)

    print("\n" + "=" * 72)
    print("FASE 4 — VISUALIZAÇÕES COMPLEMENTARES (TREINAMENTO, FOLDS, OTIMIZAÇÃO, PARETO)")
    print("=" * 72)

    if X_dev is None or y_dev is None:
        df = load_and_clean_data(DATA_PATH)
        X_dev, _, y_dev, _ = split_dev_test(df)

    if models_results is None:
        models_results = train_and_select_models(X_dev=X_dev, y_dev=y_dev, save_dir=metrics_dir)

    # Fig. 8: Curvas por época da MLP PyTorch
    mlp_hist = models_results.get("MLP_PyTorch", {}).get("mlp_history")
    mlp_best_epoch = models_results.get("MLP_PyTorch", {}).get("mlp_best_epoch")
    fig8 = plot_mlp_training_curves(
        mlp_history=mlp_hist,
        best_epoch=mlp_best_epoch,
        metrics_dir=metrics_dir,
        save_path=figures_dir / "fig8_treinamento_mlp_epocas.png",
    )

    # Fig. 9: Learning Curves por tamanho do dataset
    fig9, lc_df = plot_learning_curves(
        models_results=models_results,
        X_dev=X_dev,
        y_dev=y_dev,
        metrics_dir=metrics_dir,
        save_path=figures_dir / "fig9_learning_curve_amostras.png",
    )

    # Fig. 10: Boxplot + Heatmap dos 5 folds
    fig10 = plot_cv_folds_analysis(
        metrics_dir=metrics_dir,
        save_path=figures_dir / "fig10_validacao_cruzada_folds.png",
    )

    # Fig. 11: Antes vs. Depois da otimização + Histórico de busca do XGBoost
    before_after_df = evaluate_before_after_optimization(
        models_results=models_results,
        X_dev=X_dev,
        y_dev=y_dev,
        metrics_dir=metrics_dir,
    )
    fig11 = plot_optimization_comparison_and_history(
        before_after_df=before_after_df,
        metrics_dir=metrics_dir,
        save_path=figures_dir / "fig11_otimizacao_antes_depois_e_historico.png",
    )

    # Fig. 12: Heatmaps de hiperparâmetros a partir do cv_results_
    fig12 = plot_hyperparameter_heatmaps(
        metrics_dir=metrics_dir,
        save_path=figures_dir / "fig12_heatmaps_hiperparametros.png",
    )

    # Fig. 13: Fronteira de Pareto (PR-AUC vs. Tempo de Treino e Latência)
    fig13, pareto_df = plot_pareto_frontier(
        test_results_df=test_results_df,
        metrics_dir=metrics_dir,
        save_path=figures_dir / "fig13_fronteira_pareto.png",
    )

    return {
        "figures": {
            "fig8": fig8,
            "fig9": fig9,
            "fig10": fig10,
            "fig11": fig11,
            "fig12": fig12,
            "fig13": fig13,
        },
        "learning_curves": lc_df,
        "before_after": before_after_df,
        "pareto": pareto_df,
    }


if __name__ == "__main__":
    print_device_info()
    run_visualizations()
