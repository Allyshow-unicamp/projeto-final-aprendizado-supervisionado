---
title: "Predição de Inadimplência em Cartão de Crédito: Ensembles, Calibração e Risco de Bayes"
subtitle: "Projeto Final — Disciplina MC846: Aprendizado Supervisionado (IC/UNICAMP)"
author: |
  Felipe Garcia Prado - 281173\
  Allyson Gomes de Souza - 278372
date: "Novembro de 2026"
documentclass: article
classoption: ["provide=*"]
papersize: a4
fontsize: 10pt
toc-depth: 1
toc-title: "Sumário"
---

\newpage

# 1. Formulação do Problema e Análise Exploratória

## 1.1 Contexto de Negócio e Pergunta de Pesquisa

A gestão do risco de crédito no varejo bancário exige decisões recorrentes sob incerteza: conceder, manter ou restringir limites rotativos de cartão de crédito a dezenas de milhares de clientes com base em seu histórico comportamental recente. Em operações de larga escala, a classificação incorreta de um cliente inadimplente gera perdas diretas de capital, encargos de cobrança e provisão regulatória muito superiores ao custo de oportunidade decorrente de restringir crédito a um cliente adimplente.

Este trabalho investiga o ciclo completo de modelagem supervisionada sobre a base real *Default of Credit Card Clients* (Yeh & Lien, 2009), disponibilizada no repositório da *University of California, Irvine* (UCI), referente a clientes de um banco emissor em Taiwan entre abril e setembro de 2005. A pergunta central de pesquisa consiste em determinar: **(i)** qual família de estimadores supervisionados melhor se adequa à estrutura estatística e não linear do risco de inadimplência no mês subsequente (outubro de 2005); **(ii)** por qual mecanismo da decomposição viés-variância os métodos de *ensemble* superam (ou não) os estimadores base individuais; e **(iii)** como traduzir probabilidades bem calibradas em políticas de decisão economicamente ótimas diante de custos operacionais assimétricos.

## 1.2 Formulação Matemática Formal e Função de Custo

Formalmente, dispõe-se de um conjunto de dados observacionais $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$, representado pela matriz de atributos brutos $\mathbf{X} \in \mathbb{R}^{N \times d}$ e pelo vetor de respostas binárias $\mathbf{y} \in \mathcal{Y}^{N}$, em que $N = 30.000$ clientes, $d = 23$ atributos informativos (após exclusão da coluna identificadora `ID`) e $\mathcal{Y} = \{0, 1\}$. A variável alvo assume $y_i = 1$ caso o cliente $i$ torne-se inadimplente no mês seguinte e $y_i = 0$ em caso de adimplência. Após o pré-processamento com codificação *one-hot* e descarte da categoria de referência para as variáveis nominais, o espaço efetivo de representação passa a ser $\tilde{\mathbf{X}} \in \mathbb{R}^{N \times d'}$ com $d' = 26$ atributos.

O objetivo estatístico primário é estimar a probabilidade condicional a posteriori de inadimplência,

$$p(\mathbf{x}) = \mathbb{P}(Y = 1 \mid \mathbf{X} = \mathbf{x}),$$

por meio de um estimador $\hat{p} : \mathbb{R}^{d'} \to (0, 1)$ ajustado via minimização do risco empírico regularizado (entropia cruzada binária ou perdas substitutas adequadas). No nível decisório, busca-se uma regra de classificação $\delta(\mathbf{x}) = \mathbb{I}(\hat{p}(\mathbf{x}) \ge \tau) \in \{0, 1\}$ que minimize o risco financeiro esperado sob uma matriz de custos assimétricos $L(y, \hat{y})$ definida por $L(0, 0) = L(1, 1) = 0$, custo de falso negativo $C_{\text{FN}} = L(1, 0) = 5$ (perda financeira de não detectar um inadimplente) e custo de falso positivo $C_{\text{FP}} = L(0, 1) = 1$ (custo comercial de bloquear ou restringir um bom pagador).

## 1.3 Checagem de Sanidade e Análise Exploratória dos Dados

Os $d = 23$ atributos informativos organizam-se em três grupos estatísticos distintos, resumidos na Tabela 1: $14$ variáveis contínuas (limite de crédito, idade, seis faturas mensais e seis pagamentos mensais), $3$ categóricas nominais (sexo, escolaridade e estado civil) e $6$ ordinais temporais descrevendo o status de adimplência nos seis meses anteriores (`PAY_0` correspondente a setembro de 2005 até `PAY_6` em abril de 2005).

\begin{table}[H]
\centering
\caption{Resumo estrutural dos $d = 23$ atributos da base \textit{UCI Credit Card Default} ($N = 30.000$).}
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lp{4.6cm}p{8.4cm}}
\toprule
Grupo Estatístico & Variáveis ($d = 23$) & Natureza e Escala Observada \\
\midrule
Contínuas ($14$) & \texttt{LIMIT\_BAL}, \texttt{AGE}, \texttt{BILL\_AMT1}--\texttt{6}, \texttt{PAY\_AMT1}--\texttt{6} & Valores monetários em $\text{NT}\$$ e anos; forte heterogeneidade de escala (\texttt{LIMIT\_BAL} de $10.000$ a $1.000.000$; \texttt{AGE} de $21$ a $79$). \\
Categóricas ($3$) & \texttt{SEX}, \texttt{EDUCATION}, \texttt{MARRIAGE} & Códigos nominais de baixa cardinalidade; convertidos via \textit{one-hot} (\texttt{drop="first"}), gerando $6$ indicadores binários. \\
Ordinais ($6$) & \texttt{PAY\_0}, \texttt{PAY\_2}--\texttt{PAY\_6} & Status mensal de pagamento de $-2$ (sem consumo) e $-1$ (pago integralmente) até $8$ (atraso de $8$ meses). \\
\bottomrule
\end{tabular}
\end{table}

A inspeção sistemática de sanidade dos dados revelou quatro propriedades estruturais que condicionam diretamente as premissas dos modelos da Seção 2:

1. **Integridade e saneamento estrutural sem vazamento:** não há valores ausentes em nenhuma coluna ($0$ nulos em $30.000 \times 23$ entradas). Entretanto, detectaram-se códigos não documentados no dicionário original em `EDUCATION` ($14$ registros com valor $0$, $280$ com valor $5$ e $51$ com valor $6$, totalizando $345$ casos) e em `MARRIAGE` ($54$ registros com valor $0$). Por tratar-se de uma regra determinística de domínio (independente do alvo ou de estatísticas amostrais), tais códigos foram consolidados nas categorias oficiais "Outros" (`EDUCATION` $\in \{0, 5, 6\} \mapsto 4$; `MARRIAGE` $= 0 \mapsto 3$) antes do particionamento, eliminando níveis espúrios sem introduzir vazamento de dados.
2. **Desbalanceamento moderado do alvo:** conforme o painel (a) da Figura 1, a base contém $23.364$ clientes adimplentes ($77{,}88\%$) e $6.636$ inadimplentes ($22{,}12\%$), razão aproximada de $3{,}52 : 1$. Um classificador majoritário trivial já atingiria $77{,}88\%$ de acurácia com sensibilidade nula, tornando a acurácia inadequada como critério principal.
3. **Heterogeneidade severa de escalas e assimetria:** `LIMIT_BAL` apresenta média de $\text{NT}\$\,167.484{,}3$, desvio-padrão de $\text{NT}\$\,129.747{,}7$ e mediana de $\text{NT}\$\,140.000{,}0$ (assimetria positiva acentuada), enquanto `AGE` tem média de $35{,}5 \pm 9{,}2$ anos e `PAY_0` concentra $23.182$ observações em $\{-2, -1, 0\}$, $3.688$ em $1$ e $2.667$ em $2$ (com cauda esparsa até $8$). Modelos sensíveis à escala (lineares regularizados, máquinas de vetores de suporte e redes neurais) exigem padronização rigorosa ajustada exclusivamente no treino.
4. **Multicolinearidade e indícios de não linearidade:** o painel (b) da Figura 1 exibe a matriz de correlação de Spearman ($\rho_S$) entre as $20$ variáveis numéricas e o alvo. Observa-se forte colinearidade em bloco entre as faturas consecutivas `BILL_AMT1`--`BILL_AMT6` ($\rho_S \in [0{,}7343;\, 0{,}9111]$) e entre os atrasos mensais `PAY_0`--`PAY_6` ($\rho_S \in [0{,}4639;\, 0{,}8222]$). As correlações monotônicas mais expressivas com o alvo pertencem a `PAY_0` ($\rho_S = 0{,}2922$), `PAY_2` ($\rho_S = 0{,}2169$), `LIMIT_BAL` ($\rho_S = -0{,}1696$) e `PAY_AMT1` ($\rho_S = -0{,}1605$). Em contrapartida, as faturas `BILL_AMT1`--`BILL_AMT6` possuem correlação marginal praticamente nula com a inadimplência ($\rho_S \in [-0{,}0253;\, -0{,}0001]$), sugerindo que seu conteúdo informacional depende de interações não lineares com o limite concedido (taxa de utilização) e com os pagamentos efetuados.

![Análise exploratória e sanidade dos dados: (a) distribuição da variável alvo ($22{,}1\%$ de inadimplência) e (b) matriz de correlação de Spearman entre atributos numéricos e alvo.](../outputs/figures/fig1_eda_sanidade.png){ width=92% }

## 1.4 Escolha Fundamentada das Métricas de Avaliação

À luz do desbalanceamento de $22{,}12\%$ e da matriz de custos assimétricos ($C_{\text{FN}} = 5$, $C_{\text{FP}} = 1$), o protocolo de avaliação combina métricas complementares:

- **PR-AUC (*Precision-Recall Area Under the Curve*):** adotada como métrica primária de seleção de hiperparâmetros (calculada via *Average Precision*), pois concentra-se no desempenho sobre a classe minoritária positiva ($y = 1$) sem ser inflada pelo grande volume de verdadeiros negativos; sua linha de base aleatória corresponde à prevalência ($0{,}2212$).
- **ROC-AUC (*Receiver Operating Characteristic Area Under the Curve*):** métrica complementar de capacidade discriminativa global, invariante à prevalência e interpretável como a probabilidade de um inadimplente receber escore superior ao de um adimplente sorteado aleatoriamente.
- **Log-Loss e Brier Score:** regras de pontuação estritamente próprias que penalizam probabilidades mal calibradas e confiantes no erro, sendo indispensáveis para validar a aplicabilidade do limiar ótimo de Bayes.
- **F1-Score e Custo Financeiro Esperado:** avaliam a decisão binária concreta tanto no limiar ingênuo $\tau = 0{,}5000$ quanto no limiar ótimo de Bayes $\tau^* = 1/6 \approx 0{,}1667$.

As propriedades observadas nesta análise exploratória — desbalanceamento moderado, forte multicolinearidade temporal, escalas heterogêneas e prováveis interações não lineares — orientam diretamente a escolha das famílias de modelos, o registro formal de hipóteses e o desenho experimental sem vazamento detalhados na Seção 2.

# 2. Metodologia Experimental e Gate de Sanidade

## 2.1 Formalismo Teórico e Premissas das Famílias de Modelos

Para evitar o tratamento de algoritmos como "caixas-pretas", foram selecionadas cinco famílias estatisticamente distintas de estimadores supervisionados, abrangendo modelos paramétricos lineares, particionamento não paramétrico, margem máxima, aproximação neural diferenciável e *ensembles* de redução de variância e viés.

### Família 1 — Modelos Lineares Generalizados (GLM): Regressão Logística $\ell_2$ e $\ell_1$

Sob a família exponencial de Bernoulli com função de ligação canônica *logit*, assume-se que a resposta condicionada segue

$$Y \mid \mathbf{x} \sim \text{Bernoulli}\!\left(\sigma(\beta_0 + \boldsymbol{\beta}^\top \mathbf{x})\right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}},$$

impondo linearidade estrita nas *log-odds* $\log \frac{p(\mathbf{x})}{1 - p(\mathbf{x})} = \beta_0 + \boldsymbol{\beta}^\top \mathbf{x}$. A estimação regularizada possui interpretação bayesiana exata via *Maximum A Posteriori* (MAP):

- **Regressão Logística $\ell_2$ (`LogReg_L2`, Ridge):** impõe uma priori Gaussiana isotrópica $\boldsymbol{\beta} \sim \mathcal{N}(\mathbf{0}, \lambda^{-1}\mathbf{I})$, minimizando $-\sum_i \ell(y_i, \hat{p}_i) + \frac{\lambda}{2}\|\boldsymbol{\beta}\|_2^2$, com $C = 1/\lambda$. O encolhimento quadrático distribui pesos entre variáveis colineares (`BILL_AMT1`--`6` e `PAY_0`--`6`), estabilizando a variância dos estimadores.
- **Regressão Logística $\ell_1$ (`LogReg_L1`, Lasso):** impõe uma priori de Laplace independente $p(\beta_j) \propto \exp(-\lambda |\beta_j|)$, adicionando a penalidade $\lambda \|\boldsymbol{\beta}\|_1$ que induz esparsidade exata ($\hat{\beta}_j = 0$) ao selecionar um subconjunto enxuto de preditores.

### Família 2 — Árvores de Decisão CART (*Classification and Regression Trees*)

Árvores CART particionam recursivamente o espaço $\mathbb{R}^{d'}$ em $L$ regiões retangulares disjuntas $\{R_m\}_{m=1}^{L}$ mediante divisões binárias gulosas ortogonais aos eixos, aproximando a probabilidade condicional por uma função constante por partes:

$$\hat{p}_{\text{CART}}(\mathbf{x}) = \sum_{m=1}^{L} \hat{p}_m \, \mathbb{I}(\mathbf{x} \in R_m), \qquad \hat{p}_m = \frac{1}{|R_m|} \sum_{i : \mathbf{x}_i \in R_m} y_i.$$

Cada divisão maximiza a redução da impureza de Gini $G(R_m) = 2\hat{p}_m(1 - \hat{p}_m)$, capturando naturalmente descontinuidades e interações de alta ordem sem supor linearidade ou aditividade. Para diagnosticar explicitamente o dilema viés-variância, incluíram-se dois regimes extremos: uma árvore sem restrição de profundidade (`CART_Sem_Poda`, baixo viés e variância catastrófica em folhas quase puras) e uma árvore regularizada (`CART_Podada`) com controle de `max_depth` e `min_samples_leaf`.

### Família 3 — Classificador de Margem Máxima (*Support Vector Machine*, SVM)

O classificador SVM linear (`LinearSVC`) opera deliberadamente fora da formulação de verossimilhança probabilística direta. Codificando $\tilde{y}_i \in \{-1, +1\}$, busca o hiperplano de margem máxima minimizando a perda *Hinge* regularizada:

$$\min_{\mathbf{w}, b} \; \frac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{i=1}^{n} \max\!\left(0,\, 1 - \tilde{y}_i(\mathbf{w}^\top \mathbf{x}_i + b)\right).$$

Por concentrar-se exclusivamente nos vetores de suporte próximos à fronteira de decisão, o escore bruto $s(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$ não é uma probabilidade calibrada. Consequentemente, aplica-se calibração *a posteriori* via *Platt Scaling* (`CalibratedClassifierCV` com método sigmoide em validação cruzada interna de $5$ partições), ajustando $\hat{p}_{\text{Platt}}(\mathbf{x}) = \sigma(a \, s(\mathbf{x}) + b_0)$ por máxima verossimilhança.

### Família 4 — Rede Neural Artificial (*Multilayer Perceptron*, MLP)

O modelo `MLP_PyTorch` compõe transformações afins intercaladas por normalização em lote (`BatchNorm1d`), não linearidade *Rectified Linear Unit* (ReLU) e regularização estocástica (`Dropout`), com arquitetura fixa de duas camadas ocultas $(64, 32)$ e saída escalar $z(\mathbf{x})$ ligada à verossimilhança de Bernoulli via `BCEWithLogitsLoss`. O treinamento utiliza o otimizador Adam com decaimento de pesos (*weight decay*, equivalente à penalização $\ell_2$), tamanho de lote $256$, máximo de $60$ épocas e parada antecipada (*early stopping*, paciência de $8$ épocas sobre $10\%$ estratificado de validação interna). Diferentemente das árvores ortogonais, o MLP aprende fronteiras suaves e representações combinadas contínuas.

### Família 5 — Ensembles de Árvores: Random Forest (Bagging) e XGBoost (Boosting)

Os dois paradigmas clássicos de *ensemble* atacam componentes distintos do erro de generalização:

- **Random Forest (Bagging + subamostragem de atributos):** combina $M$ árvores profundas ajustadas em amostras *bootstrap* com seleção aleatória de um subconjunto de atributos por corte (`max_features`). Para estimadores identicamente distribuídos com variância $\sigma^2$ e correlação par a par $\rho$, a variância da média $\hat{f}_{\text{RF}}(\mathbf{x}) = \frac{1}{M}\sum_{m=1}^{M} h_m(\mathbf{x})$ satisfaz

$$\text{Var}\!\left(\hat{f}_{\text{RF}}(\mathbf{x})\right) = \rho \sigma^2 + \frac{1 - \rho}{M}\sigma^2.$$

Assim, o Random Forest preserva o baixo viés das árvores individuais enquanto reduz drasticamente a variância ao diminuir $\rho$ e aumentar $M$.

- **XGBoost (*Extreme Gradient Boosting*):** constrói uma expansão aditiva sequencial $\hat{F}_M(\mathbf{x}) = \hat{F}_0 + \eta \sum_{m=1}^{M} h_m(\mathbf{x})$ via descida de gradiente funcional de segunda ordem sobre a *Log-Loss*, utilizando o gradiente $g_i$ e a hessiana $h_i$ em cada passo, sob taxa de aprendizado (*shrinkage*) $\eta$, subamostragem de instâncias (`subsample`) e regularização explícita nos pesos das folhas. Atua primariamente na redução de viés de aproximação ao corrigir sistematicamente os resíduos funcionais, controlando a variância por meio de $\eta$ pequeno e profundidade moderada.

## 2.2 Adequação às Premissas, Hipótese Prévia e Critério de Falseamento

Confrontando as premissas teóricas com os achados da Seção 1, antecipa-se que a hipótese de linearidade nas *log-odds* (GLM e SVM linear) seja severamente violada: o salto de risco entre pagar em dia (`PAY_0` $\le 0$) e acumular dois meses de atraso (`PAY_0` $= 2$) dificilmente é linear, e a correlação marginal quase nula de `BILL_AMT1`--`6` aponta para interações multiplicativas com `LIMIT_BAL` e `PAY_AMT`. Por outro lado, o comportamento de inadimplência envolve ruído intrínseco elevado (fatores externos não observados), o que torna árvores profundas individuais extremamente instáveis.

Antes da execução comparativa dos modelos, formalizou-se o seguinte registro prévio de hipótese:

1. **Hipótese de Decomposição de Erro:** o problema é simultaneamente limitado por *viés de aproximação* em modelos lineares (fronteira de Bayes não linear e com quebras de patamar) e por *variância amostral* em árvores individuais irrestritas.
2. **Previsão Observável:** ambos os *ensembles* de árvores (`XGBoost` e `RandomForest`) deverão superar substantivamente os modelos lineares e a árvore `CART_Podada` em `PR-AUC`, `ROC-AUC` e `Log-Loss`. Espera-se ainda leve superioridade do `XGBoost` sobre o `RandomForest`, dado seu mecanismo explícito de redução sequencial de viés regulado por $\eta$ conservador e otimização direta da *Log-Loss*.
3. **Critério de Falseamento:** a hipótese será refutada caso **(a)** algum modelo linear (`LogReg_L2`, `LogReg_L1` ou `LinearSVC_Calibrado`) iguale ou supere os *ensembles* no conjunto de teste (evidenciando fronteira de Bayes essencialmente plana), ou **(b)** o `XGBoost` apresente desempenho inferior ao `RandomForest` e à `CART_Podada` devido à amplificação de ruído estocástico nas iterações de *boosting*.

## 2.3 Protocolo Experimental, Prevenção de Vazamento e Reprodutibilidade

O protocolo experimental foi estruturado em quatro pilares rigorosos de validade estatística e reprodutibilidade:

- **Particionamento estratificado e teste intocado:** os $N = 30.000$ registros foram divididos em $80\%$ de desenvolvimento ($N_{\text{dev}} = 24.000$; $18.691$ adimplentes e $5.309$ inadimplentes, prevalência $22{,}12\%$) e $20\%$ de teste independente ($N_{\text{test}} = 6.000$; $4.673$ adimplentes e $1.327$ inadimplentes, prevalência $22{,}12\%$). A seleção de hiperparâmetros e os diagnósticos de viés-variância utilizaram exclusivamente validação cruzada estratificada em $5$ partições (*5-Fold Cross-Validation*, CV) sobre $\mathbf{X}_{\text{dev}}$, mantendo $\mathbf{X}_{\text{test}}$ rigorosamente intocado até a avaliação final.
- **Prevenção formal contra vazamento de dados (*data leakage*):** todas as transformações dependentes de parâmetros amostrais — `StandardScaler` nas $14$ variáveis contínuas e $6$ ordinais, `OneHotEncoder(drop="first", handle_unknown="ignore")` nas $3$ categóricas e conversão densa para precisão simples `float32` — foram encapsuladas em um `ColumnTransformer` dentro do `Pipeline` do `scikit-learn`. Dessa forma, médias, desvios-padrão e categorias foram estimados estritamente nos *folds* de treinamento e apenas projetados sobre validação e teste. Além da remoção da coluna `ID`, verificou-se que nenhum atributo contém informação posterior ao mês de referência (ausência de *lookahead bias*).
- **Busca sistemática de hiperparâmetros:** otimizou-se `PR-AUC` em *5-Fold CV* via busca exaustiva em grade (`GridSearchCV`) para `LogReg_L2` ($C \in \{10^{-3}, 10^{-2}, 10^{-1}, 1, 10\}$), `LogReg_L1` ($C \in \{10^{-2}, 10^{-1}, 1, 10\}$, solver `saga`), `CART_Podada` (`max_depth` $\in \{3, 5, 8, 12\}$, `min_samples_leaf` $\in \{10, 50, 100\}$), `LinearSVC_Calibrado` ($C \in \{10^{-2}, 10^{-1}, 1, 10\}$), `MLP_PyTorch` ($\text{lr} \in \{10^{-3}, 3\times 10^{-3}\}$, `weight_decay` $\in \{10^{-4}, 10^{-3}\}$, `dropout` $\in \{0{,}1, 0{,}2\}$) e `RandomForest` ($M \in \{100, 300\}$, `max_depth` $\in \{6, 10, 15, \text{None}\}$, `max_features` $\in \{\text{sqrt}, 0{,}5\}$). Para o `XGBoost`, empregou-se `RandomizedSearchCV` ($24$ combinações sorteadas sobre $M \in \{100, 300, 500\}$, $\eta \in \{0{,}01, 0{,}05, 0{,}1\}$, `max_depth` $\in \{3, 5, 7\}$ e `subsample` $\in \{0{,}8, 1{,}0\}$).
- **Reprodutibilidade determinística:** todo o ambiente é gerenciado de forma reprodutível via `uv` (`pyproject.toml`, `uv.lock` e `.python-version` fixando Python $3.12$), com semente global `RANDOM_SEED = 42` propagada para Python, NumPy, `scikit-learn`, `xgboost` e `torch`, garantindo paridade exata de partições, métricas e gráficos em qualquer reexecução.

## 2.4 Auditoria do Gate de Sanidade

Antes de qualquer ajuste de modelos avançados, submeteu-se o conjunto de dados à auditoria obrigatória do Gate de Sanidade utilizando um modelo linear ingênuo (`LogisticRegression` padrão, sem sintonia de hiperparâmetros) avaliado em *5-Fold CV* sobre $\mathbf{X}_{\text{dev}}$. Os resultados exatos registrados em `outputs/metrics/baseline_sanity.json` constam na Tabela 2.

\begin{table}[H]
\centering
\caption{Auditoria completa do Gate de Sanidade com baseline linear ingênuo em \textit{5-Fold CV} sobre $\mathbf{X}_{\text{dev}}$ ($N_{\text{dev}} = 24.000$).}
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lllc}
\toprule
Critério / Métrica do Gate de Sanidade & Valor Observado & Requisito da Disciplina & Situação \\
\midrule
Volume amostral ($N_{\text{total}}$) & $30.000$ ($24.000$ dev / $6.000$ teste) & $N \ge 1.000$ & Aprovado \\
Dimensionalidade ($d_{\text{raw}}$) & $23$ atributos ($0$ nulos) & $d \ge 8$ & Aprovado \\
Natureza da base & Real (UCI Credit Card Default) & Não ser base de brinquedo & Aprovado \\
\texttt{ROC-AUC} (5-Fold CV) & $0{,}7272 \pm 0{,}0116$ & $\le 0{,}92$ & Aprovado \\
\texttt{F1-Score} Classe 1 (5-Fold CV) & $0{,}3644 \pm 0{,}0154$ & $\le 0{,}92$ & Aprovado \\
\texttt{F1-Weighted} (5-Fold CV) & $0{,}7729$ & $\le 0{,}92$ & Aprovado \\
Acurácia (5-Fold CV) & $0{,}8108$ & $\le 0{,}92$ & Aprovado \\
\texttt{PR-AUC} (5-Fold CV) & $0{,}5068 \pm 0{,}0124$ & Referência base ($> 0{,}2212$) & Referência \\
\texttt{Log-Loss} / \texttt{Brier Score} (5-Fold CV) & $0{,}4646 \pm 0{,}0061$ / $0{,}1444 \pm 0{,}0016$ & Referência probabilística & Referência \\
\bottomrule
\end{tabular}
\end{table}

O conjunto de dados foi integralmente **aprovado** no Gate de Sanidade. Embora a acurácia do baseline linear ($81{,}08\%$) supere marginalmente o classificador majoritário ($77{,}88\%$), seu `F1-Score` na classe inadimplente é de apenas $0{,}3644$ e sua `ROC-AUC` é de $0{,}7272$ — muito abaixo do teto de trivialidade ($0{,}92$). Confirma-se, portanto, ampla margem estatística para investigar se modelos não lineares e *ensembles* reduzem o erro de generalização conforme previsto na Seção 2.2, o que constitui o foco da Seção 3.

# 3. Comparação Sistemática de Modelos e Curvas de Viés-Variância

## 3.1 Seleção de Hiperparâmetros em Validação Cruzada (5-Fold CV)

A Tabela 3 consolida os resultados dos oito modelos otimizados em *5-Fold CV* sobre $\mathbf{X}_{\text{dev}}$, ordenados pela métrica primária `PR-AUC`.

\begin{table}[H]
\centering
\caption{Seleção de modelos e hiperparâmetros via \textit{5-Fold CV} estratificado em $\mathbf{X}_{\text{dev}}$ ($N_{\text{dev}} = 24.000$, métrica \texttt{PR-AUC}).}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{llccl}
\toprule
Modelo & Família & \texttt{PR-AUC} (CV) & Busca (s) & Melhores Hiperparâmetros \\
\midrule
\texttt{XGBoost} & Ensemble (Boosting) & $0{,}5651$ & $54{,}19$ & $M=500$, $\eta=0{,}01$, \texttt{max\_depth}$=7$, \texttt{subsample}$=0{,}8$ \\
\texttt{RandomForest} & Ensemble (Bagging) & $0{,}5617$ & $138{,}72$ & $M=300$, \texttt{max\_depth}$=10$, \texttt{max\_features}$=0{,}5$ \\
\texttt{MLP\_PyTorch} & Rede Neural (MLP) & $0{,}5471$ & $127{,}10$ & $\text{lr}=0{,}003$, \texttt{weight\_decay}$=10^{-4}$, \texttt{dropout}$=0{,}2$ \\
\texttt{CART\_Podada} & Árvore (CART) & $0{,}5363$ & $1{,}87$ & \texttt{max\_depth}$=12$, \texttt{min\_samples\_leaf}$=100$ \\
\texttt{LogReg\_L1} & Linear (GLM) & $0{,}5071$ & $7{,}25$ & $C=0{,}1$ \\
\texttt{LogReg\_L2} & Linear (GLM) & $0{,}5068$ & $3{,}82$ & $C=0{,}1$ \\
\texttt{LinearSVC\_Calibrado} & Margem Máxima (SVM) & $0{,}5044$ & $3{,}77$ & $C=1{,}0$ (com \textit{Platt Scaling}, CV interno $5$-fold) \\
\texttt{CART\_Sem\_Poda} & Árvore (CART) & $0{,}2884$ & $0{,}98$ & \texttt{max\_depth}$=\text{None}$ (sem regularização) \\
\bottomrule
\end{tabular}
\end{table}

Os resultados de validação já revelam uma hierarquia clara e teoricamente coerente:

1. **Teto estrutural da família linear:** ajustar $C$ na Regressão Logística $\ell_2$ ($0{,}5068$) e $\ell_1$ ($0{,}5071$) ou empregar margem máxima calibrada (`LinearSVC_Calibrado`, $0{,}5044$) praticamente não altera o patamar do baseline ingênuo ($0{,}5068$). Essa estagnação confirma que o gargalo dos estimadores lineares não é variância, mas sim **viés de especificação** frente à geometria não linear do problema.
2. **Colapso por variância da árvore irrestrita e recuperação via poda:** a `CART_Sem_Poda` memoriza perfeitamente os *folds* de treino (`PR-AUC` de treino $= 1{,}0000$, exatos $0{,}999996$; `Log-Loss` de treino $= 0{,}0006$), mas desmorona na validação (`PR-AUC` $= 0{,}2884$, lacuna de $0{,}7116$; `Log-Loss` de validação $= 9{,}9201$). A simples imposição de `min_samples_leaf` $= 100$ e `max_depth` $= 12$ na `CART_Podada` eleva a `PR-AUC` em $+0{,}2479$ (para $0{,}5363$), superando todos os modelos lineares em $+0{,}0292$ a $+0{,}0319$ e demonstrando a presença de interações ortogonais relevantes.
3. **Superioridade de modelos não lineares suaves e ensembles:** o `MLP_PyTorch` avança para $0{,}5471$, enquanto `RandomForest` ($0{,}5617$) e `XGBoost` ($0{,}5651$) lideram a validação com ganhos de $+0{,}0549$ e $+0{,}0583$ sobre `LogReg_L2`, respectivamente.

## 3.2 Análise Mecanística da Decomposição Viés-Variância

Para isolar os mecanismos de redução de variância (Bagging) e de redução de viés (Boosting), a Figura 2 apresenta as curvas de treinamento e validação em *5-Fold CV* para `PR-AUC` e `Log-Loss` ao variar `max_depth` $\in \{2, 3, 4, 6, 8, 10, 14, 20\}$, mantendo fixos $M = 150$ e `max_features` $=\text{sqrt}$ no Random Forest e $M = 150$, $\eta = 0{,}05$ e `subsample` $= 0{,}8$ no XGBoost.

![Curvas de viés-variância em *5-Fold CV* sobre $\mathbf{X}_{\text{dev}}$ variando `max_depth`: (a) `PR-AUC` e (b) `Log-Loss` para Árvore CART, Random Forest e XGBoost.](../outputs/figures/fig2_vies_variancia_curvas.png){ width=92% }

O comportamento das três curvas fornece evidência empírica direta da teoria de decomposição de erro:

- **Árvore CART (subajuste $\to$ ótimo local $\to$ explosão de variância):** para `max_depth` $\in \{2, 3\}$, treino e validação coincidem em níveis baixos de `PR-AUC` ($\approx 0{,}43$--$0{,}47$), caracterizando alto viés. O ponto ótimo ocorre em `max_depth` $= 6$ (`PR-AUC` de validação $\approx 0{,}515$, `Log-Loss` $\approx 0{,}51$). A partir de `max_depth` $\ge 8$, a curva de treino cresce monotonicamente rumo a $1{,}0$, enquanto a `PR-AUC` de validação despenca até $\approx 0{,}32$ e a `Log-Loss` explode acima de $2{,}0$ (ultrapassando o teto do gráfico já em `max_depth` $= 14$), consequência direta de folhas com poucos exemplos gerando estimativas probabilísticas extremas ($\hat{p}_m \in \{0, 1\}$).
- **Random Forest (amortecimento de variância via descorrelacionamento):** mesmo quando as árvores individuais atingem `max_depth` $= 20$ (com `PR-AUC` de treino próxima de $1{,}0$), a `PR-AUC` de validação permanece estável em $\approx 0{,}55$--$0{,}56$ e a `Log-Loss` de validação mantém-se em um platô próximo de $0{,}43$--$0{,}44$. Esse fenômeno materializa a identidade $\text{Var}(\hat{f}_{\text{RF}}) = \rho \sigma^2 + \frac{1-\rho}{M}\sigma^2$: a agregação *bootstrap* combinada à amostragem aleatória de atributos reduz $\rho$ e neutraliza a explosão de variância que destrói a CART isolada.
- **XGBoost (redução agressiva de viés em profundidades rasas e sensibilidade em profundidades altas):** já em `max_depth` $= 2$ e $3$, onde a CART sofre forte subajuste, o XGBoost atinge `PR-AUC` de validação superior a $0{,}55$ e `Log-Loss` $\approx 0{,}435$, comprovando a eficácia da descida de gradiente funcional na eliminação de viés com aprendizes fracos. Por outro lado, para `max_depth` $\ge 10$, a `Log-Loss` de validação do XGBoost (com $\eta = 0{,}05$ fixo) inicia uma leve ascensão até $\approx 0{,}47$ em `max_depth` $= 20$ (enquanto o treino satura em `PR-AUC` $= 1{,}0$), pois árvores sequenciais muito profundas passam a ajustar resíduos ruidosos quando não compensadas por *shrinkage* mais rigoroso.

## 3.3 Sensibilidade do Boosting a $M$ e $\eta$

A Figura 3 aprofunda o controle de regularização funcional do XGBoost (`max_depth` $= 5$, `subsample` $= 0{,}8$), analisando o efeito conjunto do número de árvores $M \in [50, 500]$ (passo $50$) e da taxa de aprendizado $\eta \in \{0{,}01,\, 0{,}05,\, 0{,}1\}$.

![Análise de sensibilidade do XGBoost em *5-Fold CV* variando o número de árvores $M$ e a taxa de aprendizado $\eta$: (a) `PR-AUC` e (b) `Log-Loss` com faixas de $\pm 1$ desvio-padrão.](../outputs/figures/fig3_sensibilidade_boosting.png){ width=92% }

Observa-se a interação clássica entre velocidade de descida no espaço de funções e variância acumulada:

- Com $\eta = 0{,}1$, o modelo converge rapidamente já em $M = 50$, mas cada passo subsequente amplifica o ajuste a ruído: a `PR-AUC` de treino dispara acima de $0{,}90$ em $M = 500$, enquanto a `PR-AUC` de validação cai monotonicamente de $\approx 0{,}564$ para $\approx 0{,}535$ e a `Log-Loss` de validação sobe de $\approx 0{,}426$ para $\approx 0{,}452$.
- Com $\eta = 0{,}05$, o ótimo de validação situa-se em $M \in [100, 150]$, exibindo degradação gradual após $M = 200$.
- Com $\eta = 0{,}01$, o modelo parte subajustado em $M = 50$ (`Log-Loss` $\approx 0{,}468$), mas progride de forma suave e regularizada até atingir o melhor platô em $M \in [350, 500]$ (`PR-AUC` $\approx 0{,}564$, `Log-Loss` $\approx 0{,}426$), com lacuna treino-validação substancialmente menor. Esse comportamento justifica mecanisticamente a seleção de $\eta = 0{,}01$ com $M = 500$ pela busca aleatória na Tabela 3.

## 3.4 Avaliação Final no Conjunto de Teste Intocado e Trade-offs Computacionais

Após a fixação definitiva de todos os hiperparâmetros em validação cruzada, os oito modelos foram reajustados integralmente sobre $\mathbf{X}_{\text{dev}}$ ($N_{\text{dev}} = 24.000$) e avaliados uma única vez no conjunto de teste intocado ($\mathbf{X}_{\text{test}}$, $N_{\text{test}} = 6.000$). A incerteza estatística foi quantificada via intervalos de confiança (IC) de $95\%$ obtidos por $1.000$ reamostragens *bootstrap* sobre o teste. A Tabela 4 reúne as métricas discriminativas e probabilísticas; a Tabela 5 detalha o `F1-Score` em $\tau = 0{,}5000$ e os tempos de treinamento e inferência (média de $3$ execuções de inferência após aquecimento).

\begin{table}[H]
\centering
\caption{Avaliação discriminativa e probabilística no conjunto de teste intocado ($N_{\text{test}} = 6.000$) com IC 95\% via $1.000$ reamostragens \textit{bootstrap}.}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccc}
\toprule
Modelo & \texttt{ROC-AUC} [IC 95\%] & \texttt{PR-AUC} [IC 95\%] & \texttt{Log-Loss} [IC 95\%] & \texttt{Brier Score} [IC 95\%] \\
\midrule
\texttt{XGBoost} & $\mathbf{0{,}7782}$ $[0{,}7640;\, 0{,}7933]$ & $\mathbf{0{,}5563}$ $[0{,}5277;\, 0{,}5858]$ & $\mathbf{0{,}4304}$ $[0{,}4149;\, 0{,}4445]$ & $\mathbf{0{,}1353}$ $[0{,}1294;\, 0{,}1407]$ \\
\texttt{RandomForest} & $0{,}7756$ $[0{,}7615;\, 0{,}7915]$ & $0{,}5550$ $[0{,}5250;\, 0{,}5849]$ & $0{,}4317$ $[0{,}4165;\, 0{,}4458]$ & $0{,}1355$ $[0{,}1297;\, 0{,}1411]$ \\
\texttt{MLP\_PyTorch} & $0{,}7727$ $[0{,}7584;\, 0{,}7882]$ & $0{,}5460$ $[0{,}5161;\, 0{,}5746]$ & $0{,}4332$ $[0{,}4192;\, 0{,}4466]$ & $0{,}1362$ $[0{,}1308;\, 0{,}1415]$ \\
\texttt{CART\_Podada} & $0{,}7523$ $[0{,}7358;\, 0{,}7689]$ & $0{,}5193$ $[0{,}4909;\, 0{,}5496]$ & $0{,}4612$ $[0{,}4403;\, 0{,}4798]$ & $0{,}1411$ $[0{,}1350;\, 0{,}1467]$ \\
\texttt{LogReg\_L2} & $0{,}7097$ $[0{,}6925;\, 0{,}7277]$ & $0{,}4949$ $[0{,}4642;\, 0{,}5259]$ & $0{,}4704$ $[0{,}4553;\, 0{,}4851]$ & $0{,}1466$ $[0{,}1409;\, 0{,}1520]$ \\
\texttt{LogReg\_L1} & $0{,}7088$ $[0{,}6914;\, 0{,}7268]$ & $0{,}4940$ $[0{,}4635;\, 0{,}5247]$ & $0{,}4708$ $[0{,}4556;\, 0{,}4855]$ & $0{,}1468$ $[0{,}1410;\, 0{,}1522]$ \\
\texttt{LinearSVC\_Calibrado} & $0{,}7065$ $[0{,}6890;\, 0{,}7252]$ & $0{,}4922$ $[0{,}4623;\, 0{,}5235]$ & $0{,}4712$ $[0{,}4560;\, 0{,}4859]$ & $0{,}1468$ $[0{,}1410;\, 0{,}1522]$ \\
\texttt{CART\_Sem\_Poda} & $0{,}6078$ $[0{,}5937;\, 0{,}6217]$ & $0{,}2846$ $[0{,}2686;\, 0{,}3017]$ & $4{,}4600$ $[4{,}2849;\, 4{,}6348]$ & $0{,}2769$ $[0{,}2660;\, 0{,}2878]$ \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[H]
\centering
\caption{Desempenho no limiar padrão ($\tau = 0{,}5000$) e tempos de treinamento e inferência (lote completo de $6.000$ clientes).}
\footnotesize
\setlength{\tabcolsep}{6pt}
\begin{tabular}{llccc}
\toprule
Modelo & Família & \texttt{F1-Score} ($\tau = 0{,}50$) [IC 95\%] & Treino (s) & Inferência (ms) \\
\midrule
\texttt{XGBoost} & Ensemble (Boosting) & $0{,}4650$ $[0{,}4387;\, 0{,}4941]$ & $1{,}238$ & $8{,}26$ \\
\texttt{RandomForest} & Ensemble (Bagging) & $0{,}4596$ $[0{,}4339;\, 0{,}4873]$ & $16{,}471$ & $82{,}34$ \\
\texttt{MLP\_PyTorch} & Rede Neural (MLP) & $0{,}4540$ $[0{,}4261;\, 0{,}4834]$ & $3{,}675$ & $5{,}09$ \\
\texttt{CART\_Podada} & Árvore (CART) & $\mathbf{0{,}4752}$ $[0{,}4484;\, 0{,}5051]$ & $0{,}185$ & $4{,}51$ \\
\texttt{LogReg\_L2} & Linear (GLM) & $0{,}3616$ $[0{,}3337;\, 0{,}3910]$ & $0{,}351$ & $6{,}73$ \\
\texttt{LogReg\_L1} & Linear (GLM) & $0{,}3595$ $[0{,}3310;\, 0{,}3894]$ & $1{,}385$ & $4{,}42$ \\
\texttt{LinearSVC\_Calibrado} & Margem Máxima (SVM) & $0{,}3592$ $[0{,}3307;\, 0{,}3866]$ & $0{,}270$ & $8{,}16$ \\
\texttt{CART\_Sem\_Poda} & Árvore (CART) & $0{,}3908$ $[0{,}3675;\, 0{,}4134]$ & $0{,}342$ & $4{,}99$ \\
\bottomrule
\end{tabular}
\end{table}

A Figura 4 complementa as tabelas exibindo as curvas ROC e Precision-Recall de todos os modelos sobre $\mathbf{X}_{\text{test}}$.

![Desempenho discriminativo no conjunto de teste intocado ($N_{\text{test}} = 6.000$): (a) curvas ROC e (b) curvas Precision-Recall em comparação ao baseline de prevalência ($0{,}221$).](../outputs/figures/fig4_roc_pr_curves.png){ width=92% }

Os resultados do teste independente corroboram integralmente a ordenação da validação cruzada e a hipótese prévia da Seção 2.2:

- **Consagração dos ensembles e significância estatística:** `XGBoost` lidera pontualmente em todas as quatro métricas livres de limiar (`PR-AUC` $= 0{,}5563$, `ROC-AUC` $= 0{,}7782$, `Log-Loss` $= 0{,}4304$ e `Brier Score` $= 0{,}1353$), seguido de perto por `RandomForest` (`PR-AUC` $= 0{,}5550$, `ROC-AUC` $= 0{,}7756$, `Log-Loss` $= 0{,}4317$) e `MLP_PyTorch` (`PR-AUC` $= 0{,}5460$, `ROC-AUC` $= 0{,}7727$, `Log-Loss` $= 0{,}4332$). Em contraste com os modelos lineares (`LogReg_L2`: `ROC-AUC` $= 0{,}7097$, `PR-AUC` $= 0{,}4949$, `Log-Loss` $= 0{,}4704$), os ganhos são expressivos e estatisticamente inequívocos — os ICs de $95\%$ de `XGBoost` e `LogReg_L2` são totalmente disjuntos tanto em `ROC-AUC` ($[0{,}7640;\, 0{,}7933]$ vs. $[0{,}6925;\, 0{,}7277]$) quanto em `Log-Loss` ($[0{,}4149;\, 0{,}4445]$ vs. $[0{,}4553;\, 0{,}4851]$), com ganho pontual de $+0{,}0614$ em `PR-AUC` e $+0{,}0685$ em `ROC-AUC`. Contudo, embora o `XGBoost` lidere pontualmente em todas as métricas e obtenha o menor custo financeiro sob Risco de Bayes (Seção 4), os ICs de $95\%$ de `XGBoost`, `RandomForest` e `MLP_PyTorch` se sobrepõem amplamente, tornando a calibração probabilística nativa e o menor custo financeiro esperado critérios decisivos adicionais na definição do modelo campeão.
- **Competitividade da rede neural e papel do particionamento:** o `MLP_PyTorch` reduz substancialmente o viés frente aos modelos lineares e fica apenas $0{,}0103$ abaixo do `XGBoost` em `PR-AUC`, o que reflete sua capacidade de modelar interações contínuas, ainda que ligeiramente menos aderente a quebras abruptas do que os *ensembles* de árvores. Já a `CART_Podada` (`PR-AUC` $= 0{,}5193$) exibe o maior `F1-Score` isolado em $\tau = 0{,}5000$ ($0{,}4752$), mas apresenta `Log-Loss` ($0{,}4612$) e `PR-AUC` claramente piores que os *ensembles* — ilustrando o perigo de julgar modelos por uma única métrica em um limiar arbitrário.
- **Viabilidade operacional em produção:** todos os oito estimadores avaliados apresentam tempos de treinamento na casa de segundos (entre $0{,}185\text{ s}$ e $16{,}471\text{ s}$) e latência de inferência na ordem de milissegundos para o lote completo de $6.000$ clientes (entre $4{,}42\text{ ms}$ e $82{,}34\text{ ms}$), mostrando-se plenamente viáveis para operação em produção, tanto em escoragem em lote quanto em decisões de crédito em tempo real.

Estabelecida a superioridade discriminativa dos *ensembles* e da rede neural frente aos modelos lineares — com liderança pontual do `XGBoost`, mas sobreposição dos ICs de $95\%$ entre os três primeiros colocados —, resta responder a uma questão decisiva para a operação real de crédito: as probabilidades estimadas são suficientemente calibradas para suportar decisões ótimas sob custos assimétricos ($C_{\text{FN}} = 5$, $C_{\text{FP}} = 1$) e consolidar a escolha do modelo campeão? Essa investigação compõe a Seção 4.


# 4. Calibração Probabilística e Minimização do Risco de Bayes com $C_{\text{FN}}=5$ e $C_{\text{FP}}=1$

## 4.1 Calibração Probabilística e Efeito do *Platt Scaling*

Um classificador é dito perfeitamente calibrado quando a frequência empírica da classe positiva coincide com a probabilidade predita em todos os níveis de confiança:

$$\mathbb{P}\!\left(Y = 1 \mid \hat{p}(\mathbf{X}) = q\right) = q, \qquad \forall\, q \in [0, 1].$$

Métricas de ranqueamento como `ROC-AUC` e `PR-AUC` são invariantes a transformações estritamente crescentes de $\hat{p}(\mathbf{x})$; logo, um modelo pode ordenar clientes razoavelmente bem e, ainda assim, gerar probabilidades severamente distorcidas. Para avaliar a aderência probabilística, empregam-se regras de pontuação estritamente próprias (`Log-Loss` e `Brier Score`, definido como $\frac{1}{N_{\text{test}}}\sum_{i=1}^{N_{\text{test}}}(\hat{p}(\mathbf{x}_i) - y_i)^2$) em conjunto com o diagrama de confiabilidade (*Reliability Diagram*).

O painel (a) da Figura 5 compara a calibração no conjunto de teste de quatro estimadores representativos: `XGBoost`, `LogReg_L2`, `LinearSVC` após *Platt Scaling* e `LinearSVC` pré-calibração (com margens brutas $s(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$ projetadas diretamente por $\sigma(s)$ sem ajuste de escala). Observam-se dois comportamentos teóricos fundamentais:

1. **Necessidade de calibração em modelos de margem máxima:** por otimizar a perda *Hinge* fora da verossimilhança probabilística, o `LinearSVC` pré-calibração exibe distorção severa (`Brier Score` $= 0{,}1769$), afastando-se amplamente da diagonal perfeita e apresentando oscilações acentuadas nos estratos superiores — comportamento adicionalmente amplificado pela baixa densidade amostral nos *bins* uniformes acima de $0{,}70$, que eleva a variância empírica da curva nessa região. Ao ajustar a transformação logística de *Platt Scaling* via validação cruzada interna ($5$-fold), o `Brier Score` cai de $0{,}1769$ para $0{,}1468$ (redução de $17{,}02\%$), alinhando a curva do `LinearSVC_Calibrado` quase perfeitamente à da `LogReg_L2` (`Brier Score` $= 0{,}1466$).
2. **Calibração superior do modelo campeão:** como o `XGBoost` otimiza diretamente a verossimilhança binomial (`Log-Loss`) em um espaço funcional flexível e regularizado por $\eta = 0{,}01$, suas probabilidades já emergem nativamente bem calibradas (`Brier Score` $= 0{,}1353$, `Log-Loss` $= 0{,}4304$), acompanhando estreitamente a diagonal de referência ao longo de todo o intervalo $[0, 1]$. Em contraste, `LogReg_L2` e `LinearSVC_Calibrado` subestimam o risco na faixa $\hat{p} \in [0{,}40;\, 0{,}65]$ e superestimam na cauda superior ($\hat{p} > 0{,}85$), consequência do viés de especificação linear.

## 4.2 Derivação do Limiar Ótimo sob Minimização do Risco de Bayes

Sob a matriz de perdas assimétricas definida na Seção 1.2 ($L(0, 0) = L(1, 1) = 0$, $L(0, 1) = C_{\text{FP}} = 1$ e $L(1, 0) = C_{\text{FN}} = 5$), o risco condicional esperado associado às duas ações possíveis para um cliente com perfil $\mathbf{x}$ e probabilidade posterior $p(\mathbf{x}) = \mathbb{P}(Y = 1 \mid \mathbf{X} = \mathbf{x})$ é dado por:

$$R(\hat{y} = 1 \mid \mathbf{x}) = C_{\text{FP}}\,(1 - p(\mathbf{x})), \qquad R(\hat{y} = 0 \mid \mathbf{x}) = C_{\text{FN}}\,p(\mathbf{x}).$$

A regra de decisão ótima de Bayes $\delta^*(\mathbf{x})$ seleciona a ação de menor risco esperado, classificando o cliente como inadimplente ($\hat{y} = 1$) se e somente se $R(\hat{y} = 1 \mid \mathbf{x}) \le R(\hat{y} = 0 \mid \mathbf{x})$:

$$C_{\text{FP}}\,(1 - p(\mathbf{x})) \le C_{\text{FN}}\,p(\mathbf{x}) \iff p(\mathbf{x}) \ge \tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{1}{1 + 5} = \frac{1}{6} \approx 0{,}1667.$$

Esse resultado conecta formalmente calibração e teoria de decisão: o limiar ingênuo $\tau = 0{,}5000$ só é ótimo sob custos simétricos ($C_{\text{FN}} = C_{\text{FP}}$). Diante da assimetria $5 : 1$, a política ótima deve sinalizar um cliente assim que sua probabilidade real de inadimplência atingir $16{,}67\%$. Contudo, a regra plug-in $\hat{y} = \mathbb{I}(\hat{p}(\mathbf{x}) \ge \tau^*)$ somente atinge o mínimo empírico de custo se o estimador $\hat{p}(\mathbf{x})$ estiver bem calibrado na vizinhança de $\tau^*$.

## 4.3 Impacto Financeiro Empírico no Conjunto de Teste

A Figura 5(b) apresenta a variação do custo financeiro médio por cliente no conjunto de teste ($N_{\text{test}} = 6.000$) ao varrer $\tau \in [0{,}05;\, 0{,}80]$, contrastando a linha vertical teórica $\tau^* = 0{,}167$ com o limiar padrão $\tau = 0{,}500$. A Tabela 6 consolida os números exatos de verdadeiros positivos (TP), falsos positivos (FP), falsos negativos (FN), verdadeiros negativos (TN), custo financeiro total ($5\,\text{FN} + 1\,\text{FP}$), custo médio por cliente, *Recall* e `F1-Score` registrados em `outputs/metrics/bayes_decision.csv`.

![Calibração probabilística e decisão sob Risco de Bayes no conjunto de teste ($N_{\text{test}} = 6.000$): (a) diagrama de confiabilidade pré e pós *Platt Scaling* e (b) custo financeiro esperado por cliente em função do limiar $\tau$ para $C_{\text{FN}} = 5$ e $C_{\text{FP}} = 1$.](../outputs/figures/fig5_calibracao_risco_bayes.png){ width=92% }

\begin{table}[H]
\centering
\caption{Comparação financeira entre o limiar padrão ($\tau = 0{,}5000$) e o limiar ótimo de Bayes ($\tau^* = 0{,}1667$) no conjunto de teste ($N_{\text{test}} = 6.000$, $C_{\text{FN}} = 5$, $C_{\text{FP}} = 1$).}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcrrrrrrrrr}
\toprule
Modelo & $\tau$ & TP & FP & FN & TN & Custo Tot. & Custo Méd. & Precisão & Recall & F1 \\
\midrule
\texttt{XGBoost} & $0{,}5000$ & $475$ & $241$ & $852$ & $4.432$ & $4.501$ & $0{,}7502$ & $0{,}6634$ & $0{,}3580$ & $0{,}4650$ \\
\texttt{XGBoost} & $\mathbf{0{,}1667}$ & $966$ & $1.549$ & $361$ & $3.124$ & $\mathbf{3.354}$ & $\mathbf{0{,}5590}$ & $0{,}3841$ & $0{,}7280$ & $\mathbf{0{,}5029}$ \\
\texttt{RandomForest} & $0{,}5000$ & $464$ & $228$ & $863$ & $4.445$ & $4.543$ & $0{,}7572$ & $0{,}6705$ & $0{,}3497$ & $0{,}4596$ \\
\texttt{RandomForest} & $0{,}1667$ & $943$ & $1.488$ & $384$ & $3.185$ & $3.408$ & $0{,}5680$ & $0{,}3879$ & $0{,}7106$ & $0{,}5019$ \\
\texttt{MLP\_PyTorch} & $0{,}5000$ & $452$ & $212$ & $875$ & $4.461$ & $4.587$ & $0{,}7645$ & $0{,}6807$ & $0{,}3406$ & $0{,}4540$ \\
\texttt{MLP\_PyTorch} & $0{,}1667$ & $996$ & $1.789$ & $331$ & $2.884$ & $3.444$ & $0{,}5740$ & $0{,}3576$ & $0{,}7506$ & $0{,}4844$ \\
\texttt{CART\_Podada} & $0{,}5000$ & $502$ & $284$ & $825$ & $4.389$ & $4.409$ & $0{,}7348$ & $0{,}6387$ & $0{,}3783$ & $0{,}4752$ \\
\texttt{CART\_Podada} & $0{,}1667$ & $964$ & $1.794$ & $363$ & $2.879$ & $3.609$ & $0{,}6015$ & $0{,}3495$ & $0{,}7265$ & $0{,}4720$ \\
\texttt{LogReg\_L2} & $0{,}5000$ & $324$ & $141$ & $1.003$ & $4.532$ & $5.156$ & $0{,}8593$ & $0{,}6968$ & $0{,}2442$ & $0{,}3616$ \\
\texttt{LogReg\_L2} & $0{,}1667$ & $1.002$ & $2.548$ & $325$ & $2.125$ & $4.173$ & $0{,}6955$ & $0{,}2823$ & $0{,}7551$ & $0{,}4109$ \\
\texttt{LogReg\_L1} & $0{,}5000$ & $321$ & $138$ & $1.006$ & $4.535$ & $5.168$ & $0{,}8613$ & $0{,}6993$ & $0{,}2419$ & $0{,}3595$ \\
\texttt{LogReg\_L1} & $0{,}1667$ & $999$ & $2.571$ & $328$ & $2.102$ & $4.211$ & $0{,}7018$ & $0{,}2798$ & $0{,}7528$ & $0{,}4080$ \\
\texttt{LinearSVC\_Calibrado} & $0{,}5000$ & $322$ & $144$ & $1.005$ & $4.529$ & $5.169$ & $0{,}8615$ & $0{,}6910$ & $0{,}2427$ & $0{,}3592$ \\
\texttt{LinearSVC\_Calibrado} & $0{,}1667$ & $999$ & $2.575$ & $328$ & $2.098$ & $4.215$ & $0{,}7025$ & $0{,}2795$ & $0{,}7528$ & $0{,}4077$ \\
\texttt{CART\_Sem\_Poda} & $0{,}5000$ & $533$ & $868$ & $794$ & $3.805$ & $4.838$ & $0{,}8063$ & $0{,}3804$ & $0{,}4017$ & $0{,}3908$ \\
\texttt{CART\_Sem\_Poda} & $0{,}1667$ & $533$ & $868$ & $794$ & $3.805$ & $4.838$ & $0{,}8063$ & $0{,}3804$ & $0{,}4017$ & $0{,}3908$ \\
\bottomrule
\end{tabular}
\end{table}

A leitura conjunta da Figura 5 e da Tabela 6 evidencia quatro conclusões centrais:

1. **Economia financeira expressiva no modelo campeão:** migrar o `XGBoost` de $\tau = 0{,}5000$ para $\tau^* = 0{,}1667$ reduz o custo total de $4.501$ ($0{,}7502$ por cliente) para $3.354$ ($0{,}5590$ por cliente), gerando economia direta de $1.147$ unidades ($-25{,}48\%$). Os falsos negativos caem de $852$ para $361$ (elevando o *Recall* de $0{,}3580$ para $0{,}7280$), mais do que compensando o acréscimo de falsos positivos ($241$ para $1.549$) e ainda elevando o `F1-Score` de $0{,}4650$ para $0{,}5029$. Ganhos análogos ocorrem no `RandomForest` ($-24{,}98\%$, de $4.543$ para $3.408$) e no `MLP_PyTorch` ($-24{,}92\%$, de $4.587$ para $3.444$).
2. **Coincidência entre mínimo teórico e mínimo empírico como teste de calibração:** na Figura 5(b), os três modelos não lineares bem calibrados atingem seu custo mínimo empírico exatamente na vizinhança da reta teórica $\tau^* = 0{,}167$: `XGBoost` em $\tau = 0{,}14$ ($0{,}558$ vs. $0{,}5590$ em $\tau^*$), `MLP_PyTorch` em $\tau = 0{,}16$ ($0{,}568$ vs. $0{,}5740$) e `RandomForest` em $\tau = 0{,}18$ ($0{,}563$ vs. $0{,}5680$). Por outro lado, a `LogReg_L2` tem seu mínimo deslocado para $\tau = 0{,}24$ ($0{,}645$ vs. $0{,}6955$ em $\tau^*$), reflexo direto da descalibração na região $\hat{p} \in [0{,}15;\, 0{,}30]$ observada na Figura 5(a).
3. **Invariância patológica do sobreajuste extremo:** na `CART_Sem_Poda`, quase todas as folhas são puras ($\hat{p} \in \{0, 1\}$), de modo que alterar o limiar de $0{,}5000$ para $0{,}1667$ não muda uma única classificação ($4.838$ em ambos os casos, redução de $0{,}00\%$). O sobreajuste extremo aniquila a capacidade de operar com a Teoria de Decisão.
4. **Impacto combinado de modelagem e decisão:** adotar o `XGBoost` em $\tau^* = 0{,}1667$ ($3.354$) em substituição à `LogReg_L2` no limiar padrão $\tau = 0{,}5000$ ($5.156$) proporciona redução total de $1.802$ unidades de custo ($-34{,}95\%$), dos quais $19{,}07$ pontos percentuais ($5.156 \to 4.173$) decorrem apenas da mudança de limiar no modelo linear e $15{,}88$ pontos percentuais adicionais ($4.173 \to 3.354$, equivalente a uma redução relativa de $19{,}63\%$ sobre a `LogReg_L2` já em $\tau^*$) advêm do ganho de capacidade preditiva e calibração do `XGBoost`.

Confirmada a superioridade econômica e probabilística do `XGBoost`, a Seção 5 abre a estrutura interna do modelo campeão para identificar quais variáveis e relações não lineares sustentam essa vantagem sobre os estimadores lineares.

# 5. Interpretabilidade Global MDI/MDA e Partial Dependence Plots

## 5.1 Importância por Impureza/Ganho (MDI) vs. Importância por Permutação (MDA)

Para auditar os mecanismos de decisão do campeão `XGBoost`, compararam-se duas métricas complementares de importância global:

- **MDI (*Mean Decrease in Impurity* / Ganho):** importância interna extraída diretamente dos cortes de treinamento do `XGBoost` (`feature_importances_`), proporcional ao ganho médio de redução da função objetivo atribuído a cada atributo nas árvores do *ensemble*.
- **MDA (*Mean Decrease in Accuracy* / Importância por Permutação):** medida fora de amostra obtida no conjunto de teste ($\mathbf{X}_{\text{test}}$) permutando aleatoriamente os valores de cada atributo $j$ em $15$ repetições independentes e registrando a queda média $\Delta\text{PR-AUC}$ (com respectivo desvio-padrão). Diferentemente do MDI, o MDA reflete o impacto real da corrupção de cada variável sobre o erro de generalização.

Os painéis (a) e (b) da Figura 6 contrastam os $10$ atributos mais relevantes segundo MDI e MDA, enquanto o painel (c) exibe as $10$ maiores magnitudes padronizadas $|\beta_j|$ da `LogReg_L2`.

![Interpretabilidade global do modelo campeão (`XGBoost`) em contraste com o modelo linear (`LogReg_L2`): (a) MDI interno, (b) MDA por permutação no teste ($15$ repetições, queda em `PR-AUC`) e (c) magnitudes dos coeficientes padronizados $|\beta_j|$ da `LogReg_L2`.](../outputs/figures/fig6_interpretabilidade_mdi_mda.png){ width=94% }

A análise comparativa entre MDI e MDA revela um fenômeno clássico de importância em variáveis correlacionadas:

- **Domínio absoluto de `PAY_0`:** em ambos os critérios, o status de pagamento do mês mais recente (`PAY_0`) lidera com folga extrema ($\text{MDI} \approx 0{,}465$; $\text{MDA} \approx 0{,}197$, cerca de uma ordem de grandeza acima do segundo atributo em MDA), confirmando que o comportamento imediato de atraso é o principal determinante da inadimplência no mês seguinte.
- **Divergência estrutural entre MDI e MDA nos demais atributos:** no MDI (painel a), a sequência temporal colinear `PAY_0`, `PAY_2`, `PAY_3`, `PAY_4`, `PAY_5` e `PAY_6` ocupa integralmente as seis primeiras posições, relegando `LIMIT_BAL` ao $9^{\circ}$ posto e deixando `BILL_AMT1` fora do Top 10. No MDA fora de amostra (painel b), ocorre uma inversão marcante: `BILL_AMT1` ascende ao $2^{\circ}$ lugar ($\Delta\text{PR-AUC} \approx 0{,}018$) e `LIMIT_BAL` ao $3^{\circ}$ ($\Delta\text{PR-AUC} \approx 0{,}015$), enquanto `PAY_4`, `PAY_5` e `PAY_6` desaparecem do Top 10 e `PAY_2` cai de $2^{\circ}$ para $9^{\circ}$.
- **Explicação mecanística:** como `PAY_2`--`PAY_6` exibem forte colinearidade ($\rho_S \in [0{,}4639;\, 0{,}8222]$, Figura 1b), o MDI acumula ganhos elevados sempre que essas variáveis são escolhidas em nós rasos durante o treinamento; contudo, ao permutar isoladamente uma delas no teste, a informação redundante das demais compensa parte da corrupção, derrubando o MDA individual. Em contrapartida, `BILL_AMT1` e `LIMIT_BAL` — apesar de sua baixa correlação linear marginal com o alvo — atuam em interações finas de utilização do crédito (exposição relativa ao limite), de modo que corrompê-las fora de amostra degrada de forma consistente a `PR-AUC`.

## 5.2 Contraste com os Coeficientes Lineares ($|\beta_j|$) da `LogReg_L2`

O confronto entre os painéis (b) e (c) da Figura 6 esclarece exatamente por que a `LogReg_L2` perde $0{,}0614$ em `PR-AUC` e $0{,}0685$ em `ROC-AUC` frente ao `XGBoost`:

1. **Sobrerrepresentação de indicadores demográficos:** na `LogReg_L2`, a maior magnitude pertence à variável indicadora `EDUCATION_4` ($|\beta| \approx 0{,}84$, $\beta < 0$), acompanhada por `MARRIAGE_2`, `EDUCATION_3` e `SEX_2` entre os dez maiores pesos. Além de variáveis *one-hot* operarem na escala binária $\{0, 1\}$ (com apenas $468$ registros em `EDUCATION_4` após o agrupamento, o que amplifica a magnitude do coeficiente frente a variáveis contínuas padronizadas em desvio-padrão unitário), tais indicadores demográficos quase não contribuem para reduzir o erro fora de amostra segundo o MDA do `XGBoost`.
2. **Incapacidade de capturar interações e efeitos não monotônicos:** o modelo linear atribui sinal negativo constante a `BILL_AMT1` ($\beta < 0$, $|\beta| \approx 0{,}30$) e posiciona `LIMIT_BAL` apenas em $8^{\circ}$ lugar ($|\beta| \approx 0{,}13$). Como um GLM sem termos de interação só pode somar efeitos marginais lineares nas *log-odds*, ele não consegue modelar o aumento abrupto de risco quando uma fatura elevada coincide com limite baixo e atraso recente — estrutura naturalmente capturada pelas partições sucessivas do `XGBoost`.

## 5.3 Gráficos de Dependência Parcial (PDP) e Curvas ICE

Para inspecionar a forma funcional aprendida pelo `XGBoost`, calcularam-se os *Partial Dependence Plots* (PDP) de Friedman sobre os dois atributos estruturais de maior relevância comportamental e econômica (`PAY_0` e `LIMIT_BAL`), definidos por:

$$\hat{f}_S(\mathbf{x}_S) = \mathbb{E}_{\mathbf{X}_C}\!\left[\hat{p}(\mathbf{x}_S, \mathbf{X}_C)\right] \approx \frac{1}{n_{\text{sub}}} \sum_{i=1}^{n_{\text{sub}}} \hat{p}\!\left(\mathbf{x}_S, \mathbf{x}_C^{(i)}\right),$$

estimados sobre $n_{\text{sub}} = 500$ clientes sorteados de $\mathbf{X}_{\text{test}}$ em grade de $40$ pontos, sobrepostos às curvas *Individual Conditional Expectation* (ICE) para expor heterogeneidade entre indivíduos. A Figura 7 exibe o resultado.

![Curvas PDP (linha laranja tracejada) e ICE (linhas azuis) do modelo campeão (`XGBoost`) no conjunto de teste ($n_{\text{sub}} = 500$): (a) `PAY_0` e (b) `LIMIT_BAL`.](../outputs/figures/fig7_pdp_top_features.png){ width=84% }

Os dois painéis revelam exatamente a geometria não linear que refuta as premissas do modelo linear:

- **`PAY_0` (painel a) — quebra abrupta de patamar (*step-like regime shift*):** a dependência parcial não é linear nem suavemente exponencial. Para $\text{PAY\_0} \in \{-2, -1, 0\}$ (sem consumo, pagamento integral ou uso rotativo em dia), a probabilidade média permanece praticamente constante em $\approx 0{,}17$--$0{,}18$. Em $\text{PAY\_0} = 1$ (um mês de atraso), há elevação moderada para $\approx 0{,}23$. O ponto de ruptura crítico ocorre em $\text{PAY\_0} = 2$ (dois meses consecutivos de atraso), onde a probabilidade média salta abruptamente para $\approx 0{,}57$ e satura em um patamar elevado ($\approx 0{,}54$--$0{,}57$) para $\text{PAY\_0} \ge 2$. Esse degrau explica matematicamente o viés severo da Regressão Logística: uma função sigmoide linear em $\beta_{\text{PAY\_0}} \cdot \text{PAY\_0}$ subestima o salto em $\text{PAY\_0} = 2$ e superestima o risco nas caudas ($\text{PAY\_0} \ge 4$), gerando justamente a descalibração vista na Figura 5(a).
- **`LIMIT_BAL` (painel b) — decaimento côncavo com forte heterogeneidade nas curvas ICE:** a probabilidade média decresce de forma não linear com retornos decrescentes de proteção, caindo de $\approx 0{,}27$ para limites baixos ($\text{NT}\$\,10.000$--$20.000$) até $\approx 0{,}20$ perto de $\text{NT}\$\,160.000$--$220.000$ e estabilizando em $\approx 0{,}17$--$0{,}18$ acima de $\text{NT}\$\,280.000$. Ademais, a dispersão vertical pronunciada das curvas ICE (abrangendo de $< 0{,}05$ até $> 0{,}85$) evidencia interação expressiva com as demais covariáveis: clientes com histórico severo de atraso em `PAY_0` permanecem em faixa de alto risco independentemente de possuírem limite elevado.

## 5.4 Trade-off Prático: Desempenho Preditivo, Explicabilidade e Latência

Em crédito bancário sujeito a auditoria regulatória (exigência de justificativa de negativa de crédito), a substituição de um GLM transparente por um *ensemble* de $500$ árvores impõe um trade-off concreto entre explicabilidade intrínseca e eficiência econômica. Contudo, os números empíricos demonstram que o custo de permanecer em um modelo puramente linear é elevado: mesmo operando no limiar ótimo $\tau^* = 0{,}1667$, a `LogReg_L2` incorre em custo total de $4.173$ no teste frente a $3.354$ do `XGBoost` — um acréscimo de $+819$ unidades de perda ($+24{,}42\%$). Como o `XGBoost` alia o menor custo financeiro, excelente calibração nativa (`Brier Score` $= 0{,}1353$), tempos de treinamento na casa de segundos e latência de inferência em milissegundos para $6.000$ clientes (plenamente viável em produção, assim como os demais estimadores testados) e transparência operacional auditável via MDA e PDP/ICE, o ganho preditivo e financeiro justifica amplamente a adoção do *ensemble*.

# 6. Conclusões, Limitações e Trabalhos Futuros

## 6.1 Síntese dos Achados e Confronto com a Hipótese Prévia

Esta investigação conduziu o ciclo completo de aprendizado supervisionado sobre a base *UCI Credit Card Default* ($N = 30.000$, $d = 23$), aprovada no Gate de Sanidade ($\text{ROC-AUC} = 0{,}7272 \le 0{,}92$) e avaliada sem vazamento sob ambiente determinístico em `uv`.

O campeão foi o **`XGBoost`** ($M = 500$, $\eta = 0{,}01$, `max_depth` $= 7$, `subsample` $= 0{,}8$), liderando pontualmente no teste intocado ($N_{\text{test}} = 6.000$) em `PR-AUC` ($0{,}5563$, IC 95% $[0{,}5277;\, 0{,}5858]$), `ROC-AUC` ($0{,}7782$, $[0{,}7640;\, 0{,}7933]$), `Log-Loss` ($0{,}4304$) e `Brier Score` ($0{,}1353$), com menor custo sob Risco de Bayes ($3.354$, ou $0{,}5590$/cliente em $\tau^* = 0{,}1667$). `RandomForest` (`PR-AUC` $= 0{,}5550$, custo $3.408$) e `MLP_PyTorch` (`PR-AUC` $= 0{,}5460$, custo $3.444$) tiveram ICs de $95\%$ sobrepostos aos do `XGBoost`, consolidando calibração nativa e menor custo financeiro como critérios decisivos adicionais; todos os modelos treinaram em segundos e inferiram $6.000$ clientes em milissegundos, sendo viáveis em produção.

Confrontando os achados com o registro prévio da Seção 2.2, a **hipótese de decomposição de erro foi integralmente confirmada**, sem acionamento de critério de falseamento:

1. Modelos lineares (`LogReg_L2`, `LogReg_L1`, `LinearSVC_Calibrado`) estagnaram em `PR-AUC` $\approx 0{,}492$--$0{,}495$ por **viés estrutural**, explicado pelos PDPs (degrau em $\text{PAY\_0} = 2$ e concavidade em `LIMIT_BAL`).
2. A `CART_Sem_Poda` colapsou por **variância extrema** (`Log-Loss` $= 4{,}4600$ no teste e invariância ao limiar de Bayes).
3. Ambos os *ensembles* superaram modelos individuais por mecanismos distintos (Figuras 2 e 3): redução de variância via descorrelacionamento no `RandomForest` e redução controlada de viés com $\eta = 0{,}01$ no `XGBoost`.
4. A decisão sob Risco de Bayes reduziu o custo do `XGBoost` em $-25{,}48\%$ ($\tau = 0{,}5000 \to \tau^* = 0{,}1667$, e $-34{,}95\%$ frente à `LogReg_L2` em $\tau = 0{,}5000$), confirmando que $\tau^* = C_{\text{FP}}/(C_{\text{FP}} + C_{\text{FN}})$ coincide com o mínimo empírico apenas sob boa calibração.

## 6.2 Limitações do Estudo

Quatro limitações estruturais devem ser consideradas na interpretação prática dos resultados:

- **Janela temporal única:** a base cobre apenas seis meses em Taiwan (abril--setembro de 2005, desfecho em outubro), sem validação *out-of-time* nem avaliação contra *concept drift* macroeconômico.
- **Variáveis omitidas:** faltam renda declarada, patrimônio, endividamento externo em birôs de crédito e histórico superior a seis meses, originando parte da incerteza irreduzível (`Log-Loss` mínimo de $0{,}4304$).
- **Custos homogêneos:** assumiram-se $C_{\text{FN}} = 5$ e $C_{\text{FP}} = 1$ uniformes, embora na prática bancária a perda varie com a exposição ao calote (*Exposure at Default*, EAD) e a perda dado o calote (*Loss Given Default*, LGD).
- **Codificação e espaço bruto de atributos:** códigos não documentados em `EDUCATION` e `MARRIAGE` foram reagrupados em "Outros", e manteve-se o espaço bruto (sem engenharia manual de razões) para comparar as famílias em igualdade.

## 6.3 Trabalhos Futuros

Como desdobramentos diretos desta pesquisa, propõem-se quatro frentes:

1. **Engenharia de atributos e modelos aditivos:** criar razões financeiras ($\text{BILL\_AMT}_t / \text{LIMIT\_BAL}$, $\text{PAY\_AMT}_t / \text{BILL\_AMT}_{t+1}$ e contagem de atrasos) e avaliar se modelos aditivos generalizados ou regressões logísticas com *splines* aproximam o `XGBoost` com interpretabilidade intrínseca.
2. **Decisão sensível ao custo por instância:** parametrizar $C_{\text{FN}, i} = \text{EAD}_i \cdot \text{LGD}_i$, derivando limiares personalizados $\tau_i^* = C_{\text{FP}, i} / (C_{\text{FP}, i} + C_{\text{FN}, i})$ por cliente.
3. **Explicabilidade local e equidade:** integrar *SHapley Additive exPlanations* (SHAP) para justificativas individuais de recusa, restrições monotônicas em `PAY_0`/`LIMIT_BAL` e auditoria de *fairness* em `SEX`, `AGE` e `MARRIAGE`.
4. **Validação temporal e pós-calibração:** replicar o pipeline em coortes longitudinais com validação *out-of-time* em janelas deslizantes, testando *Temperature Scaling* e regressão isotônica para monitorar calibração.
