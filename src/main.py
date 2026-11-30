"""Orquestração ponta a ponta do Projeto Final MC846 (UNICAMP)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Garante execução tanto via `uv run python src/main.py` quanto `uv run python -m src.main`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.device import DEVICE, RANDOM_SEED, print_device_info, set_global_seed
from src.evaluation import run_phase3
from src.models import (
    plot_bias_variance_curves,
    plot_boosting_sensitivity,
    run_linear_encoding_ablation,
    run_variance_and_rho_analysis,
    train_and_select_models,
)
from src.preprocessing import (
    DATA_PATH,
    build_preprocessor,
    load_and_clean_data,
    plot_eda_sanity,
    run_sanity_gate,
    split_dev_test,
)
from src.visualization import run_visualizations


def main() -> None:
    """Executa todas as fases do pipeline experimental de forma reprodutível."""
    t_total = time.perf_counter()
    set_global_seed(RANDOM_SEED)

    print("=" * 72)
    print("PROJETO FINAL MC846 — EXECUÇÃO PONTA A PONTA")
    print("=" * 72)
    print_device_info()

    # Fase 1: Pré-processamento, EDA e Gate de Sanidade
    df = load_and_clean_data(DATA_PATH)
    X_dev, X_test, y_dev, y_test = split_dev_test(df)

    preprocessor = build_preprocessor()
    X_dev_sample = preprocessor.fit_transform(X_dev)
    assert X_dev_sample.dtype.name == "float32", "Saída deve ser float32 denso."

    sanity = run_sanity_gate(
        X_dev=X_dev,
        y_dev=y_dev,
        n_total=len(df),
        n_test=len(X_test),
    )
    if not sanity["passed"]:
        raise RuntimeError(f"Gate de Sanidade reprovado: {sanity['failures']}")
    plot_eda_sanity(df)

    # Fase 2: Modelagem Base, Ensembles, Curvas de Viés-Variância, ρ e Ablação de Representação
    models_results = train_and_select_models(X_dev=X_dev, y_dev=y_dev)
    best_xgb_depth = int(models_results["XGBoost"]["best_params"].get("model__max_depth", 5))
    plot_bias_variance_curves(X_dev=X_dev, y_dev=y_dev)
    plot_boosting_sensitivity(X_dev=X_dev, y_dev=y_dev, max_depth=best_xgb_depth)
    run_variance_and_rho_analysis(X_dev=X_dev, y_dev=y_dev)
    run_linear_encoding_ablation(X_dev=X_dev, y_dev=y_dev, X_test=X_test, y_test=y_test)

    # Fase 3: Avaliação no Teste Intocado, Risco de Bayes e Interpretabilidade
    phase3_summary = run_phase3(
        models_results=models_results,
        X_dev=X_dev,
        y_dev=y_dev,
        X_test=X_test,
        y_test=y_test,
    )

    # Fase 4: Visualizações complementares (treinamento, folds, otimização e fronteira de Pareto)
    run_visualizations(
        models_results=models_results,
        test_results_df=phase3_summary["test_results"],
        X_dev=X_dev,
        y_dev=y_dev,
    )

    elapsed = time.perf_counter() - t_total
    print("\n" + "=" * 72)
    print(
        f"EXECUÇÃO CONCLUÍDA COM SUCESSO EM {elapsed:.1f}s | "
        f"DEVICE={DEVICE.upper()} | CAMPEÃO={phase3_summary['champion']}"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
