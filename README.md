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
├── docs/
│   └── figures/                         # Figuras de referência versionadas exibidas neste README
├── src/
│   ├── device.py                        # Detecção CUDA/CPU e determinismo global
│   ├── preprocessing.py                 # Limpeza estrutural, split 80/20, ColumnTransformer, Gate e EDA
│   ├── models.py                        # 8 modelos (CV 5-Fold), PyTorch MLP CUDA e curvas viés-variância
│   ├── evaluation.py                    # Teste intocado + Bootstrap 95%, Risco de Bayes e interpretabilidade
│   ├── visualization.py                 # Visualizações de treinamento, folds, otimização e fronteira de Pareto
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
2. Execute o pipeline completo ponta a ponta (Fases 0 a 4):
   ```bash
   uv run python src/main.py
   ```

Também é possível executar cada módulo isoladamente:
```bash
uv run python src/device.py
uv run python -m src.preprocessing
uv run python -m src.models
uv run python -m src.evaluation
uv run python -m src.visualization
```

## Artefatos Gerados

- **Métricas (`outputs/metrics/`):**
  - `baseline_sanity.json`: relatório do Gate de Sanidade (5-Fold CV em `X_dev`).
  - `cv_model_selection.csv` / `cv_model_selection.json`: resultados da busca de hiperparâmetros (`PR-AUC` de treino e validação; campeão escolhido estritamente via CV).
  - `cv_folds_scores.csv`: desempenho individual (`PR-AUC`) por fold dos 8 modelos na validação cruzada.
  - `hyperparameter_search.csv`: histórico completo (`cv_results_`) das buscas de hiperparâmetros.
  - `mlp_training_history.csv`: evolução por época (`BCE Loss` e `PR-AUC`, treino vs. validação) da `PyTorchMLPClassifier`.
  - `learning_curves.csv`: dados de `learning_curve` por tamanho da amostra de treino.
  - `rf_rho_analysis.csv` / `bootstrap_variance_decomp.csv`: análise direta de correlação par a par ($\hat{\rho}$) via `max_features` e decomposição direta de variância preditiva ($B = 20$ bootstraps).
  - `ablation_linear_encoding.csv`: ablação de codificação para `LogReg_L2` (`PAY` ordinal vs. *one-hot* + `signed_log1p`).
  - `optimization_before_after.csv`: comparação de `PR-AUC` (5-Fold CV) entre hiperparâmetros padrão e otimizados.
  - `test_results.csv`: avaliação no conjunto de teste intocado (`N = 6.000`) com IC 95% via 1.000 reamostragens Bootstrap, tempo de treino, latência em lote e latência por cliente único.
  - `paired_bootstrap.csv`: testes de *bootstrap* pareado de diferenças ($B = 1.000$) entre pares de modelos no teste.
  - `calibration_ece.csv`: métricas quantitativas de calibração (`ECE` por quantis e uniforme, Brier Score e Log-Loss), incluindo `LinearSVC` com *Platt Scaling* vs. *Regressão Isotônica*.
  - `pareto_frontier.csv`: classificação de modelos não-dominados na fronteira de Pareto (`PR-AUC` vs. tempo de treino e latência).
  - `bayes_decision.csv` / `cost_sensitivity.csv`: comparação financeira entre $\tau = 0{,}50$ e $\tau^* = \frac{1}{1+5} \approx 0{,}1667$ ($C_{\text{FN}} = 5$, $C_{\text{FP}} = 1$) e sensibilidade para $C_{\text{FN}}/C_{\text{FP}} \in \{2, 3, 5, 10\}$.
  - `interaction_diagnostics.json`: dispersão de curvas ICE centradas (`c-ICE`) e contrastes condicionais de interação (`PAY_0 × BILL_AMT1` e `PAY_0 × LIMIT_BAL`).
- **Figuras (`outputs/figures/`, 300 dpi):**
  - `fig1_eda_sanidade.png`: distribuição da variável alvo e matriz de correlação de Spearman.
  - `fig2_vies_variancia_curvas.png`: curvas Treino vs. Validação (`PR-AUC` e `Log-Loss`) por `max_depth`.
  - `fig3_sensibilidade_boosting.png`: sensibilidade do XGBoost (`max_depth = 7`) a $M \in [50, 500]$ e $\eta \in \{0{,}01, 0{,}05, 0{,}1\}$.
  - `fig4_roc_pr_curves.png`: curvas ROC e Precision-Recall no conjunto de teste.
  - `fig5_calibracao_risco_bayes.png`: *Reliability Diagram* (10 decis por quantis + histograma + ECE + Platt vs. Isotônica) e custo financeiro esperado vs. limiar $\tau$.
  - `fig6_interpretabilidade_mdi_mda.png`: Top 10 atributos via MDI, MDA (permutação no teste) e $|\beta_j|$ da Regressão Logística L2.
  - `fig7_pdp_top_features.png`: *Partial Dependence Plots* (PDP + ICE) dos 3 atributos líderes no MDA (`PAY_0`, `BILL_AMT1` e `LIMIT_BAL`).
  - `fig8_treinamento_mlp_epocas.png`: curvas de treinamento da `PyTorchMLPClassifier` por época (`BCE Loss` e `PR-AUC`) com marcação do Early Stopping.
  - `fig9_learning_curve_amostras.png`: curvas de aprendizado (`learning_curve`) por tamanho do conjunto de treino para famílias representativas.
  - `fig10_validacao_cruzada_folds.png`: boxplot de estabilidade e heatmap individual dos 5 folds da validação cruzada.
  - `fig11_otimizacao_antes_depois_e_historico.png`: comparação antes vs. depois da otimização (padrão vs. otimizado) e histórico da busca do XGBoost (`RandomizedSearchCV`).
  - `fig12_heatmaps_hiperparametros.png`: heatmaps 2D de hiperparâmetros extraídos de `cv_results_` (`CART`, `RandomForest`, `MLP_PyTorch` e `XGBoost`).
  - `fig13_fronteira_pareto.png`: fronteira de Pareto de desempenho (`PR-AUC` no teste) vs. tempo de treino e latência de inferência.

---

## Principais Resultados e Visualizações

Os resultados abaixo correspondem à execução reprodutível (`RANDOM_SEED = 42`, GPU NVIDIA GeForce RTX 3050 6GB Laptop GPU / CUDA 13.2) na base **UCI Credit Card Default** ($N_{\text{dev}} = 24.000$ com 5-Fold CV estratificado; $N_{\text{teste}} = 6.000$ intocado). O modelo campeão (**`XGBoost`**) foi selecionado estritamente pela validação cruzada (`CV PR-AUC = 0.5656 ± 0.0053`).

### 1. Desempenho no Conjunto de Teste Intocado ($N = 6.000$)

| Modelo | Família | Dispositivo | PR-AUC (IC 95%) | ROC-AUC (IC 95%) | Log-Loss | Brier Score | Treino (s) | Lote 6k (ms) | 1 Cliente (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RandomForest** | Ensemble (Bagging) | CPU | **0.5550** `[0.5250, 0.5849]` | 0.7756 `[0.7615, 0.7915]` | 0.4317 | 0.1355 | 16.50 | 82.11 | 10.71 |
| **XGBoost** *(Campeão CV)* | Ensemble (Boosting) | CUDA | 0.5543 `[0.5243, 0.5838]` | **0.7788** `[0.7648, 0.7946]` | **0.4303** | **0.1353** | 1.70 | 9.25 | 4.74 |
| **MLP_PyTorch** | Rede Neural (MLP) | CUDA | 0.5460 `[0.5161, 0.5746]` | 0.7727 `[0.7584, 0.7882]` | 0.4332 | 0.1362 | 3.83 | 5.14 | 2.88 |
| **CART_Podada** | Árvore (CART) | CPU | 0.5193 `[0.4909, 0.5496]` | 0.7523 `[0.7358, 0.7689]` | 0.4612 | 0.1411 | **0.19** | 4.66 | 2.58 |
| **LogReg_L2** | Linear (GLM) | CPU | 0.4949 `[0.4642, 0.5259]` | 0.7097 `[0.6925, 0.7277]` | 0.4704 | 0.1466 | 0.56 | 11.20 | 3.06 |
| **LogReg_L1** | Linear (GLM) | CPU | 0.4940 `[0.4635, 0.5247]` | 0.7088 `[0.6914, 0.7268]` | 0.4708 | 0.1468 | 1.39 | **4.34** | 2.59 |
| **LinearSVC_Calibrado** | Margem Máxima (SVM) | CPU | 0.4922 `[0.4623, 0.5235]` | 0.7065 `[0.6890, 0.7252]` | 0.4712 | 0.1468 | 0.35 | 7.16 | 4.25 |
| **CART_Sem_Poda** | Árvore (CART) | CPU | 0.2846 `[0.2686, 0.3017]` | 0.6078 `[0.5937, 0.6217]` | 4.4600 | 0.2769 | 0.34 | 5.11 | **2.57** |

> Via *bootstrap* pareado ($B = 1.000$), `XGBoost` e `RandomForest` superam estatisticamente `CART_Podada` e `LogReg_L2` ($p \le 0{,}008$), mas empatam estatisticamente entre si ($\Delta\text{PR-AUC} = -0{,}0007$, $p = 0{,}778$; $\Delta\text{Custo} = -43$, $p = 0{,}286$), com `XGBoost` liderando pontualmente em `ROC-AUC` (`0.7788`), `Log-Loss` (`0.4303`), `Brier Score` (`0.1353`), `ECE` (`0.0100`) e menor custo financeiro (`3.365`).

![Curvas ROC e Precision-Recall no Conjunto de Teste](docs/figures/fig4_roc_pr_curves.png)

### 2. Calibração Probabilística e Decisão Ótima de Bayes ($C_{\text{FN}} = 5$, $C_{\text{FP}} = 1$)

Ajustar o limiar de decisão de $\tau = 0{,}50$ para o limiar ótimo de Bayes $\tau^* = \frac{1}{1+5} \approx 0{,}1667$ reduz drasticamente o custo financeiro esperado no teste:

| Modelo | ECE (Quantis) | Custo Total ($\tau = 0{,}50$) | Custo Total ($\tau^* = 0{,}1667$) | Custo Médio/Cliente ($\tau^*$) | Redução de Custo | Recall ($\tau^*$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.0100** | 4.572 | **3.365** | **0.5608** | **-26.4%** | 72.7% |
| **RandomForest** | 0.0149 | 4.543 | 3.408 | 0.5680 | -25.0% | 71.1% |
| **MLP_PyTorch** | 0.0150 | 4.587 | 3.444 | 0.5740 | -24.9% | 75.1% |
| **CART_Podada** | 0.0354 | 4.409 | 3.609 | 0.6015 | -18.1% | 72.7% |
| **LogReg_L2** | 0.0518 | 5.156 | 4.173 | 0.6955 | -19.1% | 75.5% |

![Calibração Probabilística e Risco de Bayes](docs/figures/fig5_calibracao_risco_bayes.png)

### 3. Dinâmica de Treinamento e Escalabilidade de Dados

- **`PyTorchMLPClassifier` (por época):** o *Early Stopping* seleciona a época `17` (`Min Val Loss = 0.4315`, `Val PR-AUC = 0.5391`), interrompendo o treino antes de degradação por *overfitting*.
- **Learning Curves (por tamanho da amostra):** `XGBoost` (`Val = 0.5650`, *gap* `0.1560`) e `RandomForest` (`Val = 0.5621`, *gap* `0.1880`) exibem maior capacidade e ganho contínuo até `19.200` amostras, enquanto `MLP_PyTorch` mantém *gap* reduzido (`0.0212`) e `LogReg_L2` estabiliza em platô de alto viés (`0.5068`, *gap* `0.0017`).

![Curvas de Treinamento por Época da MLP PyTorch](docs/figures/fig8_treinamento_mlp_epocas.png)

![Curvas de Aprendizado por Tamanho da Amostra](docs/figures/fig9_learning_curve_amostras.png)

### 4. Validação Cruzada (5 Folds) — Estabilidade entre Partições

Na validação cruzada em `X_dev`, o **XGBoost** combina a maior média (`0.5656`) com a menor dispersão entre os modelos tunados (`± 0.0053`).

![Estabilidade e Desempenho por Fold na Validação Cruzada](docs/figures/fig10_validacao_cruzada_folds.png)

### 5. Impacto e Superfícies da Otimização de Hiperparâmetros

| Modelo | PR-AUC CV (Padrão) | PR-AUC CV (Otimizado) | Ganho Absoluto ($\Delta$) | Ganho Relativo |
| :--- | :---: | :---: | :---: | :---: |
| **CART_Podada** | 0.2884 ± 0.0052 | 0.5363 ± 0.0106 | +0.2479 | **+85.95%** |
| **XGBoost** | 0.5290 ± 0.0073 | **0.5656 ± 0.0053** | +0.0366 | **+6.92%** |
| **RandomForest** | 0.5390 ± 0.0079 | 0.5617 ± 0.0078 | +0.0227 | **+4.22%** |
| **MLP_PyTorch** | 0.5431 ± 0.0113 | 0.5471 ± 0.0096 | +0.0040 | +0.74% |
| **LogReg_L1** | 0.5070 ± 0.0126 | 0.5071 ± 0.0131 | +0.0001 | +0.02% |
| **LogReg_L2** | 0.5068 ± 0.0124 | 0.5068 ± 0.0126 | +0.0000 | +0.01% |
| **LinearSVC_Calibrado** | 0.5044 ± 0.0131 | 0.5044 ± 0.0131 | 0.0000 | 0.00% |

![Comparação Antes vs. Depois da Otimização e Histórico do XGBoost](docs/figures/fig11_otimizacao_antes_depois_e_historico.png)

![Heatmaps de Superfícies de Hiperparâmetros](docs/figures/fig12_heatmaps_hiperparametros.png)

### 6. Fronteira de Pareto — Desempenho vs. Custo Computacional

- **PR-AUC vs. Tempo de Treino:** a fronteira não-dominada é formada por `CART_Podada` (`0.19 s`, `0.5193`), `XGBoost` (`1.70 s`, `0.5543`) e `RandomForest` (`16.50 s`, `0.5550`). O `XGBoost` entrega praticamente o mesmo desempenho do Random Forest com quase $10\times$ menos tempo de treino (em GPU).
- **PR-AUC vs. Latência de Inferência (lote de 6.000 amostras):** `LogReg_L1` (`4.34 ms`), `CART_Podada` (`4.66 ms`), `MLP_PyTorch` (`5.14 ms`), `XGBoost` (`9.25 ms`) e `RandomForest` (`82.11 ms`) compõem os pontos não-dominados da curva.

![Fronteira de Pareto — Desempenho vs. Custo Computacional](docs/figures/fig13_fronteira_pareto.png)

### 7. Interpretabilidade Global

Os critérios independentes (**MDI**, **MDA por permutação no teste** e **$|\beta_j|$ da Regressão Logística L2**) convergem no domínio absoluto de `PAY_0`, enquanto o MDA revela o papel decisivo de `BILL_AMT1` (2º) e `LIMIT_BAL` (3º) via interações com o atraso recente.

![Interpretabilidade Global — MDI, MDA e Coeficientes Lineares](docs/figures/fig6_interpretabilidade_mdi_mda.png)
