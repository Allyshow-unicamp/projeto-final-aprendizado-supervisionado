# Projeto Final — Aprendizado de Máquina Supervisionado (MC846 / IC-UNICAMP)

Pipeline experimental reprodutível para predição de inadimplência de cartão de crédito (**UCI Credit Card Default**, $N = 30.000$, $d = 23$ atributos), abrangendo auditoria de Gate de Sanidade, comparação sistemática entre famílias de modelos (lineares, árvores, margem máxima, rede neural em PyTorch e ensembles de Bagging/Boosting), análise de viés-variância, calibração probabilística, minimização do Risco de Bayes e interpretabilidade global.

## Suporte Automático a CPU e GPU (CUDA)

O código detecta dinamicamente a disponibilidade de GPU NVIDIA em [`src/device.py`](src/device.py) (`DEVICE = "cuda" if torch.cuda.is_available() else "cpu"`):
- **Com GPU CUDA** (ex.: NVIDIA GeForce RTX 3050 6 GB VRAM): o `PyTorchMLPClassifier` e o `XGBClassifier` (`tree_method="hist"`, `device="cuda"`) executam nativamente na GPU com `n_jobs=1` nas buscas de hiperparâmetros (evitando *Out-Of-Memory* em 6 GB VRAM) e sincronização explícita via `torch.cuda.synchronize()` para medição precisa de tempo de treino e latência.
- **Sem GPU (fallback automático para CPU):** todo o pipeline executa de forma 100% compatível em CPU sem qualquer alteração de código, usando `n_jobs=-2` para paralelismo seguro.
- **Determinismo e Precisão:** `RANDOM_SEED = 42` fixado globalmente (`random`, `numpy`, `scikit-learn`, `xgboost`, `torch` e `cudnn.deterministic = True`) e matrizes numéricas padronizadas em `np.float32`.

## Estrutura do Repositório

```text
.
├── data/
│   └── raw/
│       └── UCI_Credit_Card.csv          # Base original (N = 30.000)
├── src/
│   ├── device.py                        # Detecção CUDA/CPU e determinismo global
│   ├── preprocessing.py                 # Limpeza estrutural, split 80/20, ColumnTransformer, Gate e EDA
│   ├── models.py                        # 8 modelos (CV 5-Fold), PyTorch MLP CUDA e curvas viés-variância
│   ├── evaluation.py                    # Teste intocado + Bootstrap 95%, Risco de Bayes e interpretabilidade
│   └── main.py                          # Orquestração ponta a ponta
├── outputs/                             # Gerado automaticamente (ignorado pelo Git)
│   ├── metrics/                         # Tabelas .csv e .json consolidadas
│   └── figures/                         # Figuras .png em alta resolução (300 dpi)
├── pyproject.toml
├── uv.lock
└── .python-version                      # Python 3.12
```

## Como Reproduzir

Pré-requisito: [`uv`](https://docs.astral.sh/uv/) instalado.

1. Sincronize o ambiente Python 3.12 e todas as dependências:
   ```bash
   uv sync
   ```
2. Execute o pipeline completo ponta a ponta (Fases 0 a 3):
   ```bash
   uv run python src/main.py
   ```

Também é possível executar cada módulo isoladamente:
```bash
uv run python src/device.py
uv run python -m src.preprocessing
uv run python -m src.models
uv run python -m src.evaluation
```

## Artefatos Gerados

- **Métricas (`outputs/metrics/`):**
  - `baseline_sanity.json`: relatório do Gate de Sanidade (5-Fold CV em `X_dev`).
  - `cv_model_selection.csv` / `cv_model_selection.json`: resultados da busca de hiperparâmetros (`PR-AUC`).
  - `test_results.csv`: avaliação no conjunto de teste intocado (`N = 6.000`) com IC 95% via 1.000 reamostragens Bootstrap, tempo de treino e latência de inferência.
  - `bayes_decision.csv`: comparação financeira entre $\tau = 0{,}50$ e o limiar ótimo de Bayes $\tau^* = \frac{1}{1+5} \approx 0{,}1667$ ($C_{\text{FN}} = 5$, $C_{\text{FP}} = 1$).
- **Figuras (`outputs/figures/`, 300 dpi):**
  - `fig1_eda_sanidade.png`: distribuição da variável alvo e matriz de correlação de Spearman.
  - `fig2_vies_variancia_curvas.png`: curvas Treino vs. Validação (`PR-AUC` e `Log-Loss`) por `max_depth`.
  - `fig3_sensibilidade_boosting.png`: sensibilidade do XGBoost a $M \in [50, 500]$ e $\eta \in \{0{,}01, 0{,}05, 0{,}1\}$.
  - `fig4_roc_pr_curves.png`: curvas ROC e Precision-Recall no conjunto de teste.
  - `fig5_calibracao_risco_bayes.png`: *Reliability Diagram* (pré/pós Platt Scaling) e custo financeiro esperado vs. limiar $\tau$.
  - `fig6_interpretabilidade_mdi_mda.png`: Top 10 atributos via MDI, MDA (permutação no teste) e $|\beta_j|$ da Regressão Logística L2.
  - `fig7_pdp_top_features.png`: *Partial Dependence Plots* (PDP + ICE) de `PAY_0` e `LIMIT_BAL`.
