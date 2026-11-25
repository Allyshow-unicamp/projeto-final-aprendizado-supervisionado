"""Pré-processamento estrutural, split estratificado, Gate de Sanidade e EDA (Fase 1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.device import RANDOM_SEED, print_device_info, set_global_seed

DATA_PATH = Path("data/raw/UCI_Credit_Card.csv")
METRICS_DIR = Path("outputs/metrics")
FIGURES_DIR = Path("outputs/figures")

CONTINUOUS_FEATURES: list[str] = [
    "LIMIT_BAL",
    "AGE",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]
CATEGORICAL_FEATURES: list[str] = ["SEX", "EDUCATION", "MARRIAGE"]
ORDINAL_FEATURES: list[str] = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
NUMERIC_FEATURES: list[str] = CONTINUOUS_FEATURES + ORDINAL_FEATURES
ALL_FEATURES: list[str] = CONTINUOUS_FEATURES + CATEGORICAL_FEATURES + ORDINAL_FEATURES

TOY_DATASETS_BLACKLIST: list[str] = [
    "iris",
    "titanic",
    "boston",
    "boston_housing",
    "wine",
    "wine_quality",
    "breast_cancer",
    "cancer",
    "diabetes_simple",
]


def _to_float32(X: np.ndarray) -> np.ndarray:
    """Converte matriz de atributos para float32 denso (compatível com pickle)."""
    return np.asarray(X, dtype=np.float32)


def load_and_clean_data(csv_path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Carrega a base UCI Credit Card e aplica limpeza estrutural sem vazamento."""
    df = pd.read_csv(csv_path)

    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    if "default.payment.next.month" in df.columns:
        df = df.rename(columns={"default.payment.next.month": "target"})

    # Mapeamento de códigos não documentados para categoria 'Outros'
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    df["target"] = df["target"].astype(int)
    return df


def split_dev_test(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Divide os dados em 80% Desenvolvimento e 20% Teste Intocado estratificados."""
    X = df.drop(columns=["target"]).copy()
    y = df["target"].copy()

    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return X_dev, X_test, y_dev, y_test


def get_cv_splitter(
    n_splits: int = 5,
    random_state: int = RANDOM_SEED,
) -> StratifiedKFold:
    """Retorna o divisor StratifiedKFold padrão do projeto."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def build_preprocessor() -> Pipeline:
    """Constrói ColumnTransformer ajustável por fold com saída densa em np.float32."""
    column_transformer = ColumnTransformer(
        transformers=[
            ("continuous", StandardScaler(), CONTINUOUS_FEATURES),
            (
                "categorical",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32,
                ),
                CATEGORICAL_FEATURES,
            ),
            ("ordinal", StandardScaler(), ORDINAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("column_transformer", column_transformer),
            (
                "to_float32",
                FunctionTransformer(_to_float32, feature_names_out="one-to-one"),
            ),
        ]
    )


def run_sanity_gate(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    n_total: int,
    n_test: int,
    dataset_name: str = "UCI_Credit_Card_Default",
    max_metric_threshold: float = 0.92,
    min_samples: int = 1000,
    min_features: int = 8,
    save_path: Path | str = METRICS_DIR / "baseline_sanity.json",
) -> dict[str, Any]:
    """Executa auditoria do Gate de Sanidade com baseline linear via 5-Fold CV em X_dev."""
    set_global_seed(RANDOM_SEED)
    d = int(X_dev.shape[1])
    failures: list[str] = []

    if n_total < min_samples:
        failures.append(
            f"Volume amostral insuficiente: N = {n_total:,} (mínimo: {min_samples:,})."
        )
    if d < min_features:
        failures.append(
            f"Dimensionalidade insuficiente: d = {d} atributos (mínimo: {min_features})."
        )

    normalized_name = dataset_name.lower().replace(" ", "_").replace("-", "_")
    for blacklisted in TOY_DATASETS_BLACKLIST:
        if blacklisted in normalized_name:
            failures.append(f"Base proibida identificada: '{dataset_name}'.")
            break

    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
        ]
    )
    cv = get_cv_splitter(n_splits=5, random_state=RANDOM_SEED)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "f1_weighted": "f1_weighted",
        "accuracy": "accuracy",
        "neg_log_loss": "neg_log_loss",
        "neg_brier_score": "neg_brier_score",
    }
    cv_res = cross_validate(pipe, X_dev, y_dev, cv=cv, scoring=scoring, n_jobs=-2)

    roc_auc = float(np.mean(cv_res["test_roc_auc"]))
    roc_auc_std = float(np.std(cv_res["test_roc_auc"]))
    pr_auc = float(np.mean(cv_res["test_pr_auc"]))
    pr_auc_std = float(np.std(cv_res["test_pr_auc"]))
    f1_score = float(np.mean(cv_res["test_f1"]))
    f1_score_std = float(np.std(cv_res["test_f1"]))
    f1_weighted = float(np.mean(cv_res["test_f1_weighted"]))
    accuracy = float(np.mean(cv_res["test_accuracy"]))
    log_loss_val = float(-np.mean(cv_res["test_neg_log_loss"]))
    log_loss_std = float(np.std(cv_res["test_neg_log_loss"]))
    brier_score = float(-np.mean(cv_res["test_neg_brier_score"]))
    brier_score_std = float(np.std(cv_res["test_neg_brier_score"]))

    gate_metrics = {
        "ROC-AUC": roc_auc,
        "F1-Score": f1_score,
        "F1-Weighted": f1_weighted,
        "Accuracy": accuracy,
    }
    for name, val in gate_metrics.items():
        if val > max_metric_threshold:
            failures.append(
                f"Problema trivial: baseline atingiu {name} = {val:.4f} "
                f"(limite máximo: {max_metric_threshold:.2f})."
            )

    passed = len(failures) == 0

    result: dict[str, Any] = {
        "dataset_name": dataset_name,
        "passed": passed,
        "N_total": int(n_total),
        "N_dev": int(len(X_dev)),
        "N_test": int(n_test),
        "d_raw": d,
        "null_values": int(X_dev.isna().sum().sum()),
        "positive_rate_dev": float(y_dev.mean()),
        "cv_folds": 5,
        "max_metric_threshold": max_metric_threshold,
        "metrics": {
            "ROC-AUC": round(roc_auc, 6),
            "ROC-AUC_std": round(roc_auc_std, 6),
            "PR-AUC": round(pr_auc, 6),
            "PR-AUC_std": round(pr_auc_std, 6),
            "F1-Score": round(f1_score, 6),
            "F1-Score_std": round(f1_score_std, 6),
            "F1-Weighted": round(f1_weighted, 6),
            "Accuracy": round(accuracy, 6),
            "Log-Loss": round(log_loss_val, 6),
            "Log-Loss_std": round(log_loss_std, 6),
            "Brier Score": round(brier_score, 6),
            "Brier Score_std": round(brier_score_std, 6),
        },
        "failures": failures,
    }

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("=" * 72)
    print(f"RELATÓRIO DE AUDITORIA — GATE DE SANIDADE: {dataset_name}")
    print("=" * 72)
    print(
        f"• Dimensões observadas : N_total = {n_total:,} "
        f"(Dev = {len(X_dev):,}, Teste = {n_test:,}), d = {d} atributos"
    )
    print(f"• Taxa de Inadimplência: {y_dev.mean() * 100:.2f}% (em X_dev)")
    print(f"• ROC-AUC              : {roc_auc:.4f} ± {roc_auc_std:.4f}")
    print(f"• PR-AUC               : {pr_auc:.4f} ± {pr_auc_std:.4f}")
    print(f"• F1-Score (Classe 1)  : {f1_score:.4f} ± {f1_score_std:.4f}")
    print(f"• F1-Weighted          : {f1_weighted:.4f}")
    print(f"• Acurácia             : {accuracy:.4f}")
    print(f"• Log-Loss             : {log_loss_val:.4f} ± {log_loss_std:.4f}")
    print(f"• Brier Score          : {brier_score:.4f} ± {brier_score_std:.4f}")
    print("-" * 72)
    if passed:
        print("✅ APROVADO NO GATE DE SANIDADE!")
        print(
            f"Todos os critérios atendidos (N >= {min_samples:,}, d >= {min_features}, "
            f"ROC-AUC/F1/Acurácia <= {max_metric_threshold:.2f})."
        )
    else:
        print("❌ REPROVADO NO GATE DE SANIDADE!")
        for idx, fail in enumerate(failures, 1):
            print(f"  {idx}. [FALHA] {fail}")
    print("=" * 72)
    print(f"[Salvo] {save_path}")

    return result


def plot_eda_sanity(
    df: pd.DataFrame,
    save_path: Path | str = FIGURES_DIR / "fig1_eda_sanidade.png",
) -> Path:
    """Gera painel duplo com distribuição do alvo e matriz de correlação de Spearman."""
    sns.set_theme(style="whitegrid", font_scale=1.05)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 7),
        gridspec_kw={"width_ratios": [1, 1.85]},
    )

    # Painel (a): Distribuição do alvo
    ax0 = axes[0]
    counts = df["target"].value_counts().sort_index()
    total = len(df)
    labels = ["Adimplente (0)", "Inadimplente (1)"]
    palette = ["#2b5c8f", "#d95f02"]

    bars = ax0.bar(labels, counts.values, color=palette, width=0.55, edgecolor="black", linewidth=0.8)
    ax0.set_title("(a) Distribuição da Variável Alvo (Inadimplência)", fontsize=13, fontweight="bold", pad=12)
    ax0.set_ylabel("Número de Clientes", fontsize=12)
    ax0.set_xlabel("Classe no Mês Seguinte", fontsize=12)
    ax0.set_ylim(0, counts.max() * 1.18)
    ax0.tick_params(axis="both", labelsize=11)

    for bar, count in zip(bars, counts.values):
        pct = (count / total) * 100
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.015,
            f"{count:,}\n({pct:.1f}%)".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    # Painel (b): Matriz de correlação de Spearman entre variáveis numéricas
    ax1 = axes[1]
    corr_cols = NUMERIC_FEATURES + ["target"]
    corr = df[corr_cols].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    sns.heatmap(
        corr,
        mask=mask,
        ax=ax1,
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.8, "label": "Correlação de Spearman (ρ)"},
    )
    ax1.set_title(
        "(b) Matriz de Correlação de Spearman (Variáveis Numéricas e Alvo)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax1.tick_params(axis="x", rotation=45, labelsize=9.5)
    ax1.tick_params(axis="y", rotation=0, labelsize=9.5)
    plt.setp(ax1.get_xticklabels(), ha="right")

    fig.suptitle(
        "Análise Exploratória e Gate de Sanidade — UCI Credit Card Default (N = 30.000)",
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


def run_phase1() -> dict[str, Any]:
    """Executa toda a Fase 1: limpeza, split, verificação de dtype float32, Gate e EDA."""
    print_device_info()
    df = load_and_clean_data(DATA_PATH)
    X_dev, X_test, y_dev, y_test = split_dev_test(df)

    # Validação de integridade do pré-processador (denso + float32)
    preprocessor = build_preprocessor()
    X_dev_proc = preprocessor.fit_transform(X_dev)
    assert isinstance(X_dev_proc, np.ndarray), "Saída do pré-processador deve ser densa."
    assert X_dev_proc.dtype == np.float32, f"Esperado float32, obtido {X_dev_proc.dtype}."
    print(
        f"[Pré-processador] Saída validada: shape={X_dev_proc.shape}, "
        f"dtype={X_dev_proc.dtype}, atributos={len(preprocessor.get_feature_names_out())}"
    )

    sanity_result = run_sanity_gate(
        X_dev=X_dev,
        y_dev=y_dev,
        n_total=len(df),
        n_test=len(X_test),
    )
    plot_eda_sanity(df)
    return sanity_result


if __name__ == "__main__":
    run_phase1()
