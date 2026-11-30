"""Avaliação no teste intocado, Risco de Bayes e Interpretabilidade (Fase 3)."""

from __future__ import annotations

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
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.inspection import PartialDependenceDisplay, partial_dependence, permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.device import DEVICE, RANDOM_SEED, print_device_info, set_global_seed
from src.models import train_and_select_models
from src.preprocessing import (
    DATA_PATH,
    FIGURES_DIR,
    METRICS_DIR,
    build_preprocessor,
    load_and_clean_data,
    split_dev_test,
)

COST_FN: float = 5.0
COST_FP: float = 1.0
BAYES_THRESHOLD: float = COST_FP / (COST_FP + COST_FN)  # 1/6 ≈ 0.1667


def _sync_cuda(is_gpu: bool) -> None:
    if is_gpu and DEVICE == "cuda":
        torch.cuda.synchronize()


def _bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = RANDOM_SEED,
) -> dict[str, tuple[float, float]]:
    """Calcula intervalos de confiança de 95% via Bootstrap para métricas no teste."""
    rng = np.random.default_rng(seed)
    n = len(y_true)

    roc_vals = np.empty(n_bootstrap, dtype=np.float64)
    pr_vals = np.empty(n_bootstrap, dtype=np.float64)
    ll_vals = np.empty(n_bootstrap, dtype=np.float64)
    brier_vals = np.empty(n_bootstrap, dtype=np.float64)
    f1_vals = np.empty(n_bootstrap, dtype=np.float64)

    y_pred_05 = (y_prob >= 0.50).astype(int)

    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            # Garante presença de ambas as classes na reamostragem
            continue
        yp = y_prob[idx]
        ypred = y_pred_05[idx]
        roc_vals[i] = roc_auc_score(yt, yp)
        pr_vals[i] = average_precision_score(yt, yp)
        ll_vals[i] = log_loss(yt, yp, labels=[0, 1])
        brier_vals[i] = brier_score_loss(yt, yp)
        f1_vals[i] = f1_score(yt, ypred, zero_division=0)

    def _ci(arr: np.ndarray) -> tuple[float, float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return float(lo), float(hi)

    return {
        "ROC-AUC": _ci(roc_vals),
        "PR-AUC": _ci(pr_vals),
        "Log-Loss": _ci(ll_vals),
        "Brier Score": _ci(brier_vals),
        "F1-Score (0.50)": _ci(f1_vals),
    }


def evaluate_models_on_test(
    models_results: dict[str, dict[str, Any]],
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_bootstrap: int = 1000,
    save_dir: Path | str = METRICS_DIR,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Pipeline]]:
    """Avalia todos os modelos vencedores no conjunto de teste intocado com Bootstrap 95%."""
    set_global_seed(RANDOM_SEED)
    y_test_arr = y_test.to_numpy().astype(int)

    rows: list[dict[str, Any]] = []
    test_probs: dict[str, np.ndarray] = {}
    fitted_models: dict[str, Pipeline] = {}

    print("\n" + "=" * 72)
    print("FASE 3 — AVALIAÇÃO NO CONJUNTO DE TESTE INTOCADO (N = 6.000)")
    print("=" * 72)

    for name, info in models_results.items():
        is_gpu = info["device"] == "CUDA"
        est = clone(info["estimator"])

        # Medição precisa de Tempo de Treino (s)
        set_global_seed(RANDOM_SEED)
        _sync_cuda(is_gpu)
        t0 = time.perf_counter()
        est.fit(X_dev, y_dev)
        _sync_cuda(is_gpu)
        train_time_s = time.perf_counter() - t0

        # Warmup + medição de Latência de Inferência (ms) em X_test (lote de 6.000) e 1 cliente
        _ = est.predict_proba(X_test)[:, 1]
        _sync_cuda(is_gpu)
        inf_times_ms: list[float] = []
        y_prob = np.empty(len(X_test), dtype=np.float64)
        for _ in range(3):
            _sync_cuda(is_gpu)
            ti0 = time.perf_counter()
            y_prob = est.predict_proba(X_test)[:, 1]
            _sync_cuda(is_gpu)
            inf_times_ms.append((time.perf_counter() - ti0) * 1000.0)
        latency_ms = float(np.mean(inf_times_ms))

        X_single = X_test.iloc[[0]]
        _ = est.predict_proba(X_single)
        _sync_cuda(is_gpu)
        single_times_ms: list[float] = []
        for _ in range(50):
            _sync_cuda(is_gpu)
            ts0 = time.perf_counter()
            _ = est.predict_proba(X_single)
            _sync_cuda(is_gpu)
            single_times_ms.append((time.perf_counter() - ts0) * 1000.0)
        single_latency_ms = float(np.mean(single_times_ms))

        y_prob = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
        y_pred_05 = (y_prob >= 0.50).astype(int)

        roc_auc = float(roc_auc_score(y_test_arr, y_prob))
        pr_auc = float(average_precision_score(y_test_arr, y_prob))
        ll = float(log_loss(y_test_arr, y_prob))
        brier = float(brier_score_loss(y_test_arr, y_prob))
        f1_05 = float(f1_score(y_test_arr, y_pred_05, zero_division=0))

        cis = _bootstrap_ci(y_test_arr, y_prob, n_bootstrap=n_bootstrap, seed=RANDOM_SEED)

        rows.append(
            {
                "Modelo": name,
                "Família": info["family"],
                "Dispositivo (CUDA/CPU)": info["device"],
                "ROC-AUC": round(roc_auc, 4),
                "ROC-AUC IC95%": f"[{cis['ROC-AUC'][0]:.4f}, {cis['ROC-AUC'][1]:.4f}]",
                "PR-AUC": round(pr_auc, 4),
                "PR-AUC IC95%": f"[{cis['PR-AUC'][0]:.4f}, {cis['PR-AUC'][1]:.4f}]",
                "Log-Loss": round(ll, 4),
                "Log-Loss IC95%": f"[{cis['Log-Loss'][0]:.4f}, {cis['Log-Loss'][1]:.4f}]",
                "Brier Score": round(brier, 4),
                "Brier Score IC95%": f"[{cis['Brier Score'][0]:.4f}, {cis['Brier Score'][1]:.4f}]",
                "F1-Score (0.50)": round(f1_05, 4),
                "F1-Score IC95%": f"[{cis['F1-Score (0.50)'][0]:.4f}, {cis['F1-Score (0.50)'][1]:.4f}]",
                "Tempo de Treino (s)": round(train_time_s, 3),
                "Latência de Inferência (ms)": round(latency_ms, 2),
                "Latência 1 Cliente (ms)": round(single_latency_ms, 2),
            }
        )
        test_probs[name] = y_prob
        fitted_models[name] = est

        print(
            f"• {name:20s} ({info['device']:4s}) | "
            f"PR-AUC={pr_auc:.4f} [{cis['PR-AUC'][0]:.4f}, {cis['PR-AUC'][1]:.4f}] | "
            f"ROC-AUC={roc_auc:.4f} | LogLoss={ll:.4f} | Brier={brier:.4f} | "
            f"Treino={train_time_s:.2f}s | Lote={latency_ms:.1f}ms | 1x={single_latency_ms:.2f}ms"
        )

    results_df = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False).reset_index(drop=True)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    csv_path = save_dir / "test_results.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"[Salvo] {csv_path}")

    return results_df, test_probs, fitted_models


def compute_bayes_decision(
    test_probs: dict[str, np.ndarray],
    y_test: pd.Series,
    save_dir: Path | str = METRICS_DIR,
) -> pd.DataFrame:
    """Compara decisão em tau=0.50 vs. limiar ótimo de Bayes (tau*=1/6 ≈ 0.1667)."""
    y_true = y_test.to_numpy().astype(int)
    rows: list[dict[str, Any]] = []

    print("\n" + "=" * 72)
    print(f"MINIMIZAÇÃO DO RISCO DE BAYES (C_FN={COST_FN:.0f}, C_FP={COST_FP:.0f}, tau*={BAYES_THRESHOLD:.4f})")
    print("=" * 72)

    for name, y_prob in test_probs.items():
        costs_by_tau: dict[str, float] = {}
        for tau_label, tau in [("0.5000 (Padrão)", 0.50), (f"{BAYES_THRESHOLD:.4f} (Bayes)", BAYES_THRESHOLD)]:
            y_pred = (y_prob >= tau).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            total_cost = float(COST_FN * fn + COST_FP * fp)
            avg_cost = total_cost / len(y_true)
            prec = float(precision_score(y_true, y_pred, zero_division=0))
            rec = float(recall_score(y_true, y_pred, zero_division=0))
            f1 = float(f1_score(y_true, y_pred, zero_division=0))

            costs_by_tau[tau_label] = total_cost
            rows.append(
                {
                    "Modelo": name,
                    "Limiar": tau_label,
                    "tau": round(tau, 4),
                    "TP": int(tp),
                    "FP": int(fp),
                    "FN": int(fn),
                    "TN": int(tn),
                    "Custo Financeiro Total": int(total_cost),
                    "Custo Médio por Cliente": round(avg_cost, 4),
                    "Precisão": round(prec, 4),
                    "Recall": round(rec, 4),
                    "F1-Score": round(f1, 4),
                }
            )

        c_std = costs_by_tau["0.5000 (Padrão)"]
        c_bay = costs_by_tau[f"{BAYES_THRESHOLD:.4f} (Bayes)"]
        red_pct = ((c_std - c_bay) / c_std) * 100.0 if c_std > 0 else 0.0
        print(
            f"• {name:20s} | Custo(0.50)={c_std:6.0f} -> Custo(0.1667)={c_bay:6.0f} "
            f"| Redução={red_pct:+.2f}%"
        )

    bayes_df = pd.DataFrame(rows)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    csv_path = save_dir / "bayes_decision.csv"
    bayes_df.to_csv(csv_path, index=False)
    print(f"[Salvo] {csv_path}")
    return bayes_df


def compute_paired_bootstrap(
    test_probs: dict[str, np.ndarray],
    y_test: pd.Series,
    pairs: list[tuple[str, str]] | None = None,
    n_bootstrap: int = 1000,
    seed: int = RANDOM_SEED,
    save_dir: Path | str = METRICS_DIR,
) -> pd.DataFrame:
    """Executa Bootstrap pareado da diferença entre pares de modelos no teste intocado."""
    y_true = y_test.to_numpy().astype(int)
    n = len(y_true)
    rng = np.random.default_rng(seed)

    if pairs is None:
        pairs = [
            ("XGBoost", "RandomForest"),
            ("XGBoost", "MLP_PyTorch"),
            ("XGBoost", "CART_Podada"),
            ("XGBoost", "LogReg_L2"),
            ("RandomForest", "CART_Podada"),
            ("RandomForest", "LogReg_L2"),
        ]
    pairs = [(a, b) for a, b in pairs if a in test_probs and b in test_probs]

    # Gera reamostras idênticas para todos os pares (comparação pareada)
    boot_indices: list[np.ndarray] = []
    while len(boot_indices) < n_bootstrap:
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.min() != yt.max():
            boot_indices.append(idx)

    rows: list[dict[str, Any]] = []
    print("\n" + "=" * 72)
    print(f"BOOTSTRAP PAREADO DE DIFERENÇAS NO TESTE (B = {n_bootstrap} reamostras idênticas)")
    print("=" * 72)

    for m_a, m_b in pairs:
        pa = test_probs[m_a]
        pb = test_probs[m_b]
        ya_b = (pa >= BAYES_THRESHOLD).astype(int)
        yb_b = (pb >= BAYES_THRESHOLD).astype(int)

        def _cost(yt: np.ndarray, yp: np.ndarray) -> float:
            fp = np.sum((yp == 1) & (yt == 0))
            fn = np.sum((yp == 0) & (yt == 1))
            return float(COST_FN * fn + COST_FP * fp)

        obs_deltas = {
            "PR-AUC": float(average_precision_score(y_true, pa) - average_precision_score(y_true, pb)),
            "ROC-AUC": float(roc_auc_score(y_true, pa) - roc_auc_score(y_true, pb)),
            "Log-Loss": float(log_loss(y_true, pa) - log_loss(y_true, pb)),
            "Custo_Bayes": float(_cost(y_true, ya_b) - _cost(y_true, yb_b)),
        }

        boot_deltas = {k: np.empty(n_bootstrap, dtype=np.float64) for k in obs_deltas}
        for i, idx in enumerate(boot_indices):
            yt = y_true[idx]
            boot_deltas["PR-AUC"][i] = average_precision_score(yt, pa[idx]) - average_precision_score(yt, pb[idx])
            boot_deltas["ROC-AUC"][i] = roc_auc_score(yt, pa[idx]) - roc_auc_score(yt, pb[idx])
            boot_deltas["Log-Loss"][i] = log_loss(yt, pa[idx], labels=[0, 1]) - log_loss(yt, pb[idx], labels=[0, 1])
            boot_deltas["Custo_Bayes"][i] = _cost(yt, ya_b[idx]) - _cost(yt, yb_b[idx])

        for metric, delta_obs in obs_deltas.items():
            arr = boot_deltas[metric]
            lo, hi = np.percentile(arr, [2.5, 97.5])
            p_pos = float(np.mean(arr >= 0.0))
            p_neg = float(np.mean(arr <= 0.0))
            p_val = float(min(1.0, 2.0 * min(p_pos, p_neg)))
            sig = "Sim" if (lo > 0.0 or hi < 0.0) else "Não"
            rows.append(
                {
                    "Comparacao": f"{m_a} - {m_b}",
                    "Metrica": metric,
                    "Delta": round(delta_obs, 4),
                    "IC95_Lo": round(float(lo), 4),
                    "IC95_Hi": round(float(hi), 4),
                    "p_valor_emp": round(p_val, 4),
                    "Significativo_95": sig,
                }
            )
            if metric in {"PR-AUC", "Custo_Bayes"}:
                print(
                    f"  • {m_a} - {m_b:12s} | {metric:11s}: Δ={delta_obs:+.4f} "
                    f"[{lo:+.4f}, {hi:+.4f}] | p={p_val:.4f} | Sig={sig}"
                )

    paired_df = pd.DataFrame(rows)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    csv_path = save_dir / "paired_bootstrap.csv"
    paired_df.to_csv(csv_path, index=False)
    print(f"[Salvo] {csv_path}")
    return paired_df


def _compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    strategy: str = "quantile",
) -> float:
    """Calcula Expected Calibration Error (ECE) com bins por quantis ou uniformes."""
    if strategy == "quantile":
        edges = np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0] = 0.0
        edges[-1] = 1.0
        edges = np.unique(edges)
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    n = len(y_true)
    for idx in range(len(edges) - 1):
        lo, hi = edges[idx], edges[idx + 1]
        if idx == len(edges) - 2:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        acc_bin = float(np.mean(y_true[mask]))
        conf_bin = float(np.mean(y_prob[mask]))
        ece += (cnt / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_cost_sensitivity(
    test_probs: dict[str, np.ndarray],
    y_test: pd.Series,
    ratios: tuple[float, ...] = (2.0, 3.0, 5.0, 10.0),
    save_dir: Path | str = METRICS_DIR,
) -> pd.DataFrame:
    """Analisa sensibilidade do custo esperado sob diferentes razões C_FN / C_FP."""
    y_true = y_test.to_numpy().astype(int)
    models_to_check = [m for m in ["XGBoost", "RandomForest", "MLP_PyTorch", "LogReg_L2"] if m in test_probs]
    rows: list[dict[str, Any]] = []

    print("\n" + "=" * 72)
    print("SENSIBILIDADE DA MATRIZ DE CUSTOS (C_FN / C_FP em {2, 3, 5, 10})")
    print("=" * 72)
    for ratio in ratios:
        tau_opt = 1.0 / (1.0 + ratio)
        for name in models_to_check:
            probs = test_probs[name]
            pred_std = (probs >= 0.50).astype(int)
            pred_opt = (probs >= tau_opt).astype(int)
            _, fp_s, fn_s, _ = confusion_matrix(y_true, pred_std).ravel()
            _, fp_o, fn_o, _ = confusion_matrix(y_true, pred_opt).ravel()
            cost_std = float(ratio * fn_s + 1.0 * fp_s)
            cost_opt = float(ratio * fn_o + 1.0 * fp_o)
            red_pct = ((cost_std - cost_opt) / cost_std) * 100.0
            rows.append(
                {
                    "Razao_CFN_CFP": int(ratio),
                    "tau_otimo": round(tau_opt, 4),
                    "Modelo": name,
                    "Custo_tau_050": int(cost_std),
                    "Custo_tau_otimo": int(cost_opt),
                    "Custo_Medio_otimo": round(cost_opt / len(y_true), 4),
                    "Reducao_pct": round(red_pct, 2),
                }
            )
            if name in {"XGBoost", "LogReg_L2"}:
                print(
                    f"  • Razão {int(ratio):2d}:1 (τ*={tau_opt:.4f}) | {name:12s} | "
                    f"Custo(0.50)={cost_std:5.0f} -> Custo(τ*)={cost_opt:5.0f} (-{red_pct:.2f}%)"
                )

    sens_df = pd.DataFrame(rows)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    csv_path = save_dir / "cost_sensitivity.csv"
    sens_df.to_csv(csv_path, index=False)
    print(f"[Salvo] {csv_path}")
    return sens_df


def plot_roc_pr_curves(
    test_probs: dict[str, np.ndarray],
    y_test: pd.Series,
    save_path: Path | str = FIGURES_DIR / "fig4_roc_pr_curves.png",
) -> Path:
    """Gera painel duplo no teste com curvas ROC e Precision-Recall de todos os modelos."""
    y_true = y_test.to_numpy().astype(int)
    prevalence = float(y_true.mean())

    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    order = sorted(
        test_probs.keys(),
        key=lambda m: average_precision_score(y_true, test_probs[m]),
        reverse=True,
    )
    palette = sns.color_palette("tab10", n_colors=len(order))

    for color, name in zip(palette, order):
        y_prob = test_probs[name]
        lw = 2.6 if name in {"XGBoost", "RandomForest"} else 1.8
        alpha = 1.0 if name != "CART_Sem_Poda" else 0.75

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_val = roc_auc_score(y_true, y_prob)
        axes[0].plot(fpr, tpr, color=color, linewidth=lw, alpha=alpha, label=f"{name} (AUC = {roc_val:.4f})")

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        pr_val = average_precision_score(y_true, y_prob)
        axes[1].plot(rec, prec, color=color, linewidth=lw, alpha=alpha, label=f"{name} (PR-AUC = {pr_val:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.6, label="Aleatório (AUC = 0.5000)")
    axes[0].set_title("(a) Curvas ROC — Conjunto de Teste", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Taxa de Falsos Positivos (FPR)", fontsize=12)
    axes[0].set_ylabel("Taxa de Verdadeiros Positivos (TPR / Recall)", fontsize=12)
    axes[0].legend(fontsize=9.5, loc="lower right")

    axes[1].axhline(
        prevalence,
        color="black",
        linestyle="--",
        linewidth=1.2,
        alpha=0.6,
        label=f"Baseline Prevalência ({prevalence:.3f})",
    )
    axes[1].set_title("(b) Curvas Precision-Recall — Conjunto de Teste", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Recall (Sensibilidade)", fontsize=12)
    axes[1].set_ylabel("Precisão", fontsize=12)
    axes[1].set_ylim(0.15, 1.02)
    axes[1].legend(fontsize=9.5, loc="upper right")

    fig.suptitle(
        "Desempenho Discriminativo no Teste Intocado (N = 6.000)",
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


def plot_calibration_and_bayes_risk(
    test_probs: dict[str, np.ndarray],
    models_results: dict[str, dict[str, Any]],
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save_path: Path | str = FIGURES_DIR / "fig5_calibracao_risco_bayes.png",
    metrics_dir: Path | str = METRICS_DIR,
) -> tuple[Path, pd.DataFrame]:
    """Gera Reliability Diagram (quantis + histograma + ECE + Platt vs. Isotônica) e Custo vs. Limiar."""
    y_true = y_test.to_numpy().astype(int)

    # Ajusta LinearSVC não calibrado e calibrado via Regressão Isotônica com mesmo melhor C
    best_svc_c = models_results["LinearSVC_Calibrado"]["best_params"].get(
        "model__estimator__C", 1.0
    )
    raw_svc_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", LinearSVC(C=best_svc_c, random_state=RANDOM_SEED, max_iter=3000)),
        ]
    )
    raw_svc_pipe.fit(X_dev, y_dev)
    raw_margins = raw_svc_pipe.decision_function(X_test)
    # Projeção sigmoide sem escala (apenas para demonstrar que margens brutas não são probabilidades)
    raw_svc_scores = np.clip(1.0 / (1.0 + np.exp(-raw_margins)), 1e-7, 1.0 - 1e-7)

    iso_svc_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                CalibratedClassifierCV(
                    estimator=LinearSVC(C=best_svc_c, random_state=RANDOM_SEED, max_iter=3000),
                    method="isotonic",
                    cv=5,
                ),
            ),
        ]
    )
    iso_svc_pipe.fit(X_dev, y_dev)
    iso_svc_scores = np.clip(iso_svc_pipe.predict_proba(X_test)[:, 1], 1e-7, 1.0 - 1e-7)

    # Salva tabela de calibração quantitativa (ECE por quantis, ECE uniforme, Brier, Log-Loss)
    ece_models: list[tuple[str, np.ndarray]] = [
        ("XGBoost", test_probs["XGBoost"]),
        ("RandomForest", test_probs["RandomForest"]),
        ("MLP_PyTorch", test_probs["MLP_PyTorch"]),
        ("CART_Podada", test_probs["CART_Podada"]),
        ("LogReg_L2", test_probs["LogReg_L2"]),
        ("LinearSVC (Platt Scaling)", test_probs["LinearSVC_Calibrado"]),
        ("LinearSVC (Isotônica)", iso_svc_scores),
        ("LinearSVC (σ(s) sem escala)", raw_svc_scores),
    ]
    ece_rows: list[dict[str, Any]] = []
    print("\n" + "=" * 72)
    print("CALIBRAÇÃO QUANTITATIVA NO CONJUNTO DE TESTE (ECE, BRIER, LOG-LOSS)")
    print("=" * 72)
    for m_label, m_probs in ece_models:
        ece_q = _compute_ece(y_true, m_probs, n_bins=10, strategy="quantile")
        ece_u = _compute_ece(y_true, m_probs, n_bins=10, strategy="uniform")
        brier = float(brier_score_loss(y_true, m_probs))
        ll = float(log_loss(y_true, m_probs))
        ece_rows.append(
            {
                "Modelo": m_label,
                "ECE_Quantil_10": round(ece_q, 4),
                "ECE_Uniforme_10": round(ece_u, 4),
                "Brier_Score": round(brier, 4),
                "Log_Loss": round(ll, 4),
            }
        )
        print(
            f"  • {m_label:28s} | ECE(quantil)={ece_q:.4f} | ECE(unif)={ece_u:.4f} "
            f"| Brier={brier:.4f} | LogLoss={ll:.4f}"
        )

    ece_df = pd.DataFrame(ece_rows)
    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    ece_path = metrics_dir / "calibration_ece.csv"
    ece_df.to_csv(ece_path, index=False)
    print(f"[Salvo] {ece_path}")

    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.6))

    # Painel (a): Reliability Diagram com 10 bins por quantis (~600 clientes/bin) + histograma
    cal_curves = [
        ("XGBoost", test_probs["XGBoost"], "#2b5c8f", "o", "-"),
        ("RandomForest", test_probs["RandomForest"], "#1b9e77", "D", "-"),
        ("LogReg_L2", test_probs["LogReg_L2"], "#d95f02", "s", "--"),
        ("LinearSVC (Platt)", test_probs["LinearSVC_Calibrado"], "#7570b3", "^", "-"),
        ("LinearSVC (Isotônica)", iso_svc_scores, "#e7298a", "v", "-."),
    ]

    ax0_hist = axes[0].twinx()
    ax0_hist.hist(
        test_probs["XGBoost"],
        bins=25,
        range=(0, 1),
        color="#2b5c8f",
        alpha=0.12,
        edgecolor="none",
        density=False,
    )
    ax0_hist.set_ylabel("Contagem de Clientes (XGBoost)", fontsize=10, color="#666666")
    ax0_hist.tick_params(axis="y", labelsize=9, colors="#666666")
    ax0_hist.set_ylim(0, len(y_true) * 0.55)
    ax0_hist.grid(False)

    axes[0].plot([0, 1], [0, 1], "k:", linewidth=1.4, label="Perfeitamente Calibrado")
    for label, probs, color, marker, ls in cal_curves:
        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=10, strategy="quantile")
        brier = brier_score_loss(y_true, probs)
        ece_q = _compute_ece(y_true, probs, n_bins=10, strategy="quantile")
        axes[0].plot(
            mean_pred,
            frac_pos,
            marker=marker,
            markersize=5.5,
            linestyle=ls,
            linewidth=2.0,
            color=color,
            label=f"{label} (Brier={brier:.4f}, ECE={ece_q:.4f})",
        )

    axes[0].set_title(
        "(a) Diagrama de Confiabilidade (10 Bins por Quantis, ~600 clientes/bin)",
        fontsize=12.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("Probabilidade Predita Média no Decil", fontsize=12)
    axes[0].set_ylabel("Fração Observada de Inadimplentes", fontsize=12)
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(fontsize=8.6, loc="upper left", framealpha=0.92)
    axes[0].set_zorder(ax0_hist.get_zorder() + 1)
    axes[0].patch.set_visible(False)

    # Painel (b): Custo Financeiro Esperado vs. Limiar tau in [0.05, 0.80]
    taus = np.linspace(0.05, 0.80, 76)
    cost_models = [
        ("XGBoost", "#2b5c8f", "-"),
        ("RandomForest", "#1b9e77", "-"),
        ("MLP_PyTorch", "#7570b3", "-."),
        ("LogReg_L2", "#d95f02", "--"),
    ]

    for name, color, ls in cost_models:
        probs = test_probs[name]
        avg_costs = []
        for tau in taus:
            y_pred = (probs >= tau).astype(int)
            fp = np.sum((y_pred == 1) & (y_true == 0))
            fn = np.sum((y_pred == 0) & (y_true == 1))
            avg_costs.append((COST_FN * fn + COST_FP * fp) / len(y_true))
        avg_costs_arr = np.array(avg_costs)
        min_idx = int(np.argmin(avg_costs_arr))
        axes[1].plot(
            taus,
            avg_costs_arr,
            color=color,
            linestyle=ls,
            linewidth=2.2,
            label=f"{name} (mín = {avg_costs_arr[min_idx]:.3f} em τ={taus[min_idx]:.2f})",
        )

    axes[1].axvline(
        BAYES_THRESHOLD,
        color="#c0392b",
        linestyle="--",
        linewidth=2.0,
        label=f"Limiar Ótimo de Bayes (τ* = {BAYES_THRESHOLD:.3f})",
    )
    axes[1].axvline(
        0.50,
        color="gray",
        linestyle=":",
        linewidth=1.5,
        label="Limiar Padrão (τ = 0.500)",
    )
    axes[1].set_title(
        "(b) Custo Financeiro Esperado vs. Limiar de Decisão (C_FN=5, C_FP=1)",
        fontsize=12.5,
        fontweight="bold",
    )
    axes[1].set_xlabel("Limiar de Decisão (τ)", fontsize=12)
    axes[1].set_ylabel("Custo Esperado por Cliente", fontsize=12)
    axes[1].legend(fontsize=9.2, loc="upper left")

    fig.suptitle(
        "Calibração Probabilística (Quantis + ECE) e Decisão Ótima sob Risco de Bayes — Teste Intocado",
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
    return save_path, ece_df


def plot_interpretability_mdi_mda(
    fitted_models: dict[str, Pipeline],
    champion_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save_path: Path | str = FIGURES_DIR / "fig6_interpretabilidade_mdi_mda.png",
    mdi_model_name: str | None = None,
) -> Path:
    """Compara Top 10 atributos via MDI vs. MDA no modelo campeão vs. |beta_j| da LogReg L2."""
    set_global_seed(RANDOM_SEED)
    champ_pipe = fitted_models[champion_name]
    lr_pipe = fitted_models["LogReg_L2"]

    prep = champ_pipe.named_steps["preprocessor"]
    champ_model = champ_pipe.named_steps["model"]
    feature_names = np.array(prep.get_feature_names_out())
    X_test_proc = prep.transform(X_test)
    y_test_arr = y_test.to_numpy().astype(int)

    # 1. MDI (feature_importances_ do campeão ou do melhor modelo baseado em árvores)
    if mdi_model_name is None:
        if hasattr(champ_model, "feature_importances_"):
            mdi_model_name = champion_name
        else:
            preferred_tree_order = ["XGBoost", "RandomForest", "CART_Podada", "CART_Sem_Poda"]
            candidates = [
                m for m in preferred_tree_order if m in fitted_models
            ] + [m for m in fitted_models if m not in preferred_tree_order]
            mdi_model_name = next(
                (
                    m
                    for m in candidates
                    if hasattr(fitted_models[m].named_steps["model"], "feature_importances_")
                ),
                None,
            )
            if mdi_model_name is None:
                raise ValueError(
                    "Nenhum modelo ajustado possui o atributo 'feature_importances_' para cálculo de MDI."
                )

    mdi_pipe = fitted_models[mdi_model_name]
    mdi_prep = mdi_pipe.named_steps["preprocessor"]
    mdi_model = mdi_pipe.named_steps["model"]
    mdi_feature_names = np.array(mdi_prep.get_feature_names_out())
    if mdi_model_name != champion_name:
        print(
            f"[Interpretabilidade] '{champion_name}' não possui feature_importances_ (MDI); "
            f"usando '{mdi_model_name}' para MDI e '{champion_name}' para MDA."
        )
    mdi_values = np.asarray(mdi_model.feature_importances_, dtype=np.float64)
    mdi_top_idx = np.argsort(mdi_values)[-10:]

    # 2. MDA (Permutation Importance no teste transformado)
    is_cuda_model = DEVICE == "cuda" and (
        getattr(champ_model, "device", None) == "cuda"
        or champion_name in {"XGBoost", "MLP_PyTorch"}
    )
    perm = permutation_importance(
        champ_model,
        X_test_proc,
        y_test_arr,
        scoring="average_precision",
        n_repeats=15,
        random_state=RANDOM_SEED,
        n_jobs=1 if is_cuda_model else -2,
    )
    mda_means = perm.importances_mean
    mda_stds = perm.importances_std
    mda_top_idx = np.argsort(mda_means)[-10:]

    # 3. |beta_j| da Regressão Logística L2
    lr_prep = lr_pipe.named_steps["preprocessor"]
    lr_names = np.array(lr_prep.get_feature_names_out())
    lr_coefs = lr_pipe.named_steps["model"].coef_.ravel()
    lr_abs = np.abs(lr_coefs)
    lr_top_idx = np.argsort(lr_abs)[-10:]

    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))

    # Painel (a): MDI
    axes[0].barh(
        mdi_feature_names[mdi_top_idx],
        mdi_values[mdi_top_idx],
        color="#2b5c8f",
        edgecolor="black",
        linewidth=0.6,
    )
    mdi_subtitle = (
        "(Top 10 Atributos)"
        if mdi_model_name == champion_name
        else "(Melhor Modelo de Árvore — Top 10)"
    )
    axes[0].set_title(f"(a) MDI — {mdi_model_name}\n{mdi_subtitle}", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Importância por Impureza / Ganho", fontsize=11)

    # Painel (b): MDA
    axes[1].barh(
        feature_names[mda_top_idx],
        mda_means[mda_top_idx],
        xerr=mda_stds[mda_top_idx],
        color="#1b9e77",
        edgecolor="black",
        linewidth=0.6,
        capsize=3,
    )
    axes[1].set_title(
        f"(b) MDA (Permutação no Teste) — {champion_name}\n(Queda em PR-AUC, 15 repetições)",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].set_xlabel("Queda Média em PR-AUC (Δ PR-AUC)", fontsize=11)

    # Painel (c): |beta_j| LogReg L2
    bar_colors = ["#d95f02" if c > 0 else "#2b5c8f" for c in lr_coefs[lr_top_idx]]
    axes[2].barh(
        lr_names[lr_top_idx],
        lr_abs[lr_top_idx],
        color=bar_colors,
        edgecolor="black",
        linewidth=0.6,
    )
    axes[2].set_title(
        "(c) Pesos |β_j| — Regressão Logística L2\n(Laranja: β>0 risco ↑ | Azul: β<0 risco ↓)",
        fontsize=12,
        fontweight="bold",
    )
    axes[2].set_xlabel("Magnitude do Coeficiente Padronizado |β_j|", fontsize=11)

    if mdi_model_name == champion_name:
        suptitle = (
            f"Interpretabilidade Global: MDI vs. MDA ({champion_name}) "
            f"vs. Coeficientes Lineares (LogReg L2)"
        )
    else:
        suptitle = (
            f"Interpretabilidade Global: MDI ({mdi_model_name}) vs. MDA ({champion_name}) "
            f"vs. Coeficientes Lineares (LogReg L2)"
        )
    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Salvo] {save_path}")
    return save_path


def plot_pdp_top_features(
    fitted_models: dict[str, Pipeline],
    champion_name: str,
    X_test: pd.DataFrame,
    save_path: Path | str = FIGURES_DIR / "fig7_pdp_top_features.png",
    metrics_dir: Path | str = METRICS_DIR,
) -> tuple[Path, dict[str, Any]]:
    """Gera Partial Dependence Plots (PDP + ICE) das 3 variáveis top-MDA e quantifica interações."""
    set_global_seed(RANDOM_SEED)
    champ_pipe = fitted_models[champion_name]

    # scikit-learn >= 1.8 exige float nas colunas numéricas usadas no PDP
    pdp_features = ["PAY_0", "BILL_AMT1", "LIMIT_BAL"]
    X_test_pdp = X_test.copy()
    for col in pdp_features:
        X_test_pdp[col] = X_test_pdp[col].astype(np.float64)

    sns.set_theme(style="whitegrid", font_scale=1.02)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))

    PartialDependenceDisplay.from_estimator(
        estimator=champ_pipe,
        X=X_test_pdp,
        features=pdp_features,
        kind="both",
        subsample=500,
        grid_resolution=40,
        percentiles=(0.01, 0.99),
        random_state=RANDOM_SEED,
        ax=axes,
        ice_lines_kw={"color": "#2b5c8f", "alpha": 0.06, "linewidth": 0.7},
        pd_line_kw={"color": "#d95f02", "linewidth": 2.8, "label": "PDP Médio"},
    )

    axes[0].set_title("(a) PAY_0 (1º MDA / 1º MDI)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("PAY_0 (Status Pagamento Mês Recente)", fontsize=11)
    axes[0].set_ylabel("Probabilidade Predita de Inadimplência", fontsize=11)
    axes[0].legend(fontsize=9.2, loc="upper left")

    axes[1].set_title("(b) BILL_AMT1 (2º MDA)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("BILL_AMT1 (Fatura Mais Recente em NT$)", fontsize=11)
    axes[1].set_ylabel("Probabilidade Predita de Inadimplência", fontsize=11)
    axes[1].legend(fontsize=9.2, loc="upper right")

    axes[2].set_title("(c) LIMIT_BAL (3º MDA)", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("LIMIT_BAL (Limite de Crédito em NT$)", fontsize=11)
    axes[2].set_ylabel("Probabilidade Predita de Inadimplência", fontsize=11)
    axes[2].legend(fontsize=9.2, loc="upper right")

    fig.suptitle(
        f"Partial Dependence Plots (PDP) e Curvas ICE — Top 3 MDA ({champion_name})",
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

    # Diagnóstico quantitativo de interações: dispersão de curvas ICE centradas (c-ICE)
    # e contraste de inclinação PDP de LIMIT_BAL / BILL_AMT1 condicionado a PAY_0 <= 0 vs PAY_0 >= 2
    rng = np.random.default_rng(RANDOM_SEED)
    sub_idx = rng.choice(len(X_test_pdp), size=min(500, len(X_test_pdp)), replace=False)
    X_sub = X_test_pdp.iloc[sub_idx]

    interaction_diag: dict[str, Any] = {"champion": champion_name, "features": {}}
    for feat in pdp_features:
        pd_res = partial_dependence(
            champ_pipe,
            X_sub,
            features=[feat],
            kind="both",
            grid_resolution=25,
            percentiles=(0.01, 0.99),
        )
        avg_curve = pd_res["average"][0]
        indiv_curves = pd_res["individual"][0]  # (n_sub, n_grid)
        # Curvas ICE centradas no ponto inicial da grade: se não houvesse interação, seriam idênticas (std=0)
        c_ice = indiv_curves - indiv_curves[:, [0]]
        c_ice_std_mean = float(np.mean(np.std(c_ice, axis=0)))
        c_ice_std_max = float(np.max(np.std(c_ice, axis=0)))
        pdp_range = float(np.max(avg_curve) - np.min(avg_curve))
        interaction_diag["features"][feat] = {
            "pdp_min": round(float(np.min(avg_curve)), 4),
            "pdp_max": round(float(np.max(avg_curve)), 4),
            "pdp_amplitude": round(pdp_range, 4),
            "c_ice_std_medio": round(c_ice_std_mean, 4),
            "c_ice_std_maximo": round(c_ice_std_max, 4),
        }

    # Contraste condicional de interação PAY_0 x LIMIT_BAL e PAY_0 x BILL_AMT1
    mask_em_dia = X_test_pdp["PAY_0"] <= 0
    mask_atraso = X_test_pdp["PAY_0"] >= 2
    for feat in ["LIMIT_BAL", "BILL_AMT1"]:
        grid_vals = np.quantile(X_test_pdp[feat], [0.10, 0.90])
        deltas_by_regime: dict[str, float] = {}
        for regime_name, mask in [("PAY_0<=0", mask_em_dia), ("PAY_0>=2", mask_atraso)]:
            X_reg = X_test_pdp.loc[mask].copy()
            X_lo = X_reg.copy()
            X_hi = X_reg.copy()
            X_lo[feat] = grid_vals[0]
            X_hi[feat] = grid_vals[1]
            p_lo = float(np.mean(champ_pipe.predict_proba(X_lo)[:, 1]))
            p_hi = float(np.mean(champ_pipe.predict_proba(X_hi)[:, 1]))
            deltas_by_regime[f"{regime_name}_p10"] = round(p_lo, 4)
            deltas_by_regime[f"{regime_name}_p90"] = round(p_hi, 4)
            deltas_by_regime[f"{regime_name}_delta"] = round(p_hi - p_lo, 4)
        interaction_diag[f"interacao_PAY_0_x_{feat}"] = deltas_by_regime

    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    diag_path = metrics_dir / "interaction_diagnostics.json"
    with diag_path.open("w", encoding="utf-8") as f:
        json.dump(interaction_diag, f, indent=2, ensure_ascii=False)
    print(f"[Salvo] {diag_path}")
    return save_path, interaction_diag


def run_phase3(
    models_results: dict[str, dict[str, Any]] | None = None,
    X_dev: pd.DataFrame | None = None,
    y_dev: pd.Series | None = None,
    X_test: pd.DataFrame | None = None,
    y_test: pd.Series | None = None,
) -> dict[str, Any]:
    """Executa toda a Fase 3: avaliação no teste, Risco de Bayes e interpretabilidade."""
    if X_dev is None or y_dev is None or X_test is None or y_test is None:
        print_device_info()
        df = load_and_clean_data(DATA_PATH)
        X_dev, X_test, y_dev, y_test = split_dev_test(df)

    if models_results is None:
        models_results = train_and_select_models(X_dev, y_dev)

    # Seleção do modelo campeão ESTRITAMENTE pela validação cruzada em X_dev (teste intocado)
    cv_ranking = sorted(
        models_results.keys(),
        key=lambda m: float(models_results[m]["cv_pr_auc"]),
        reverse=True,
    )
    champion_name = str(cv_ranking[0])

    results_df, test_probs, fitted_models = evaluate_models_on_test(
        models_results=models_results,
        X_dev=X_dev,
        y_dev=y_dev,
        X_test=X_test,
        y_test=y_test,
        n_bootstrap=1000,
    )
    bayes_df = compute_bayes_decision(test_probs=test_probs, y_test=y_test)
    paired_df = compute_paired_bootstrap(test_probs=test_probs, y_test=y_test, n_bootstrap=1000)
    cost_sens_df = compute_cost_sensitivity(test_probs=test_probs, y_test=y_test)

    mdi_model_name = next(
        (
            str(m)
            for m in cv_ranking
            if hasattr(fitted_models[str(m)].named_steps["model"], "feature_importances_")
        ),
        None,
    )
    champ_test_pr = float(results_df.loc[results_df["Modelo"] == champion_name, "PR-AUC"].iloc[0])
    print(
        f"\n[Modelo Campeão (Selecionado via 5-Fold CV em X_dev)] {champion_name} "
        f"(CV PR-AUC = {models_results[champion_name]['cv_pr_auc']:.4f} | Teste PR-AUC = {champ_test_pr:.4f})"
    )

    plot_roc_pr_curves(test_probs=test_probs, y_test=y_test)
    _, ece_df = plot_calibration_and_bayes_risk(
        test_probs=test_probs,
        models_results=models_results,
        X_dev=X_dev,
        y_dev=y_dev,
        X_test=X_test,
        y_test=y_test,
    )
    plot_interpretability_mdi_mda(
        fitted_models=fitted_models,
        champion_name=champion_name,
        X_test=X_test,
        y_test=y_test,
        mdi_model_name=mdi_model_name,
    )
    _, interaction_diag = plot_pdp_top_features(
        fitted_models=fitted_models,
        champion_name=champion_name,
        X_test=X_test,
    )

    return {
        "champion": champion_name,
        "mdi_model": mdi_model_name,
        "test_results": results_df,
        "bayes_decision": bayes_df,
        "paired_bootstrap": paired_df,
        "cost_sensitivity": cost_sens_df,
        "calibration_ece": ece_df,
        "interaction_diagnostics": interaction_diag,
    }


if __name__ == "__main__":
    run_phase3()
