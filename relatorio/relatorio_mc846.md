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

# 1. Contextualização do Problema, Checagem e Sanidade dos Dados

## 1.1 Contexto de Negócio, Formulação Matemática e Matriz de Custos

A gestão do risco de crédito no varejo bancário exige decisões recorrentes sob incerteza: conceder, manter ou restringir limites rotativos de cartão de crédito com base no histórico comportamental recente de cada cliente. Em operações de larga escala, não identificar um cliente inadimplente gera perda direta de principal, custos de cobrança e provisão regulatória muito superiores ao custo de oportunidade de restringir preventivamente um cliente adimplente.

Este trabalho investiga o ciclo completo de modelagem supervisionada sobre a base real *Default of Credit Card Clients* (Yeh & Lien, 2009), do repositório da *University of California, Irvine* (UCI), referente a clientes de um banco emissor em Taiwan entre abril e setembro de 2005. A pergunta de pesquisa consiste em determinar: **(i)** qual família de estimadores supervisionados melhor se adequa à estrutura estatística do risco de inadimplência no mês seguinte (outubro de 2005); **(ii)** em que medida os *ensembles* superam os estimadores individuais por redução de variância ou de viés, separando o efeito de representação de atributos das interações multivariadas genuínas; e **(iii)** como traduzir probabilidades calibradas em decisões ótimas sob custos operacionais assimétricos.

Formalmente, dispõe-se do conjunto observacional $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$, com matriz de atributos brutos $\mathbf{X} \in \mathbb{R}^{N \times d}$ e vetor de respostas binárias $\mathbf{y} \in \mathcal{Y}^{N}$, onde $N = 30.000$ clientes, $d = 23$ atributos informativos (após remoção da coluna identificadora `ID`) e $\mathcal{Y} = \{0, 1\}$, com $y_i = 1$ indicando inadimplência no mês seguinte. Após a codificação *one-hot* com descarte da categoria de referência para as variáveis nominais, obtém-se $\tilde{\mathbf{X}} \in \mathbb{R}^{N \times d'}$ com $d' = 26$. O objetivo estatístico é estimar a probabilidade condicional $p(\mathbf{x}) = \mathbb{P}(Y = 1 \mid \mathbf{X} = \mathbf{x})$ via um estimador $\hat{p} : \mathbb{R}^{d'} \to (0, 1)$ ajustado por minimização do risco empírico regularizado (entropia cruzada binária ou perdas substitutas).

No nível decisório, busca-se uma regra $\delta(\mathbf{x}) = \mathbb{I}(\hat{p}(\mathbf{x}) \ge \tau)$ que minimize o risco financeiro esperado sob uma matriz de perdas assimétricas $L(y, \hat{y})$ com $L(0, 0) = L(1, 1) = 0$, $C_{\text{FN}} = L(1, 0) = 5$ e $C_{\text{FP}} = L(0, 1) = 1$. A razão $5 : 1$ reflete o padrão clássico da literatura de *credit scoring* (Hofmann, 1994, *Statlog German Credit*), em que a perda líquida por calote não detectado (exposição multiplicada pela perda dado o calote, tipicamente $40\%$--$70\%$ do saldo) equivale a cerca de cinco vezes a margem financeira líquida perdida ao restringir um bom pagador. Para garantir robustez contra a escolha pontual dessa razão, a Seção 5.2 conduz uma análise de sensibilidade completa para $C_{\text{FN}}/C_{\text{FP}} \in \{2, 3, 5, 10\}$.

## 1.2 Checagem de Sanidade e Análise Exploratória dos Dados

Os $d = 23$ atributos informativos organizam-se em três grupos estatísticos (Tabela 1): $14$ variáveis contínuas (limite de crédito, idade, seis faturas mensais e seis pagamentos mensais), $3$ categóricas nominais (sexo, escolaridade e estado civil) e $6$ variáveis discretas de status mensal de pagamento (`PAY_0` em setembro de 2005 até `PAY_6` em abril de 2005).

\begin{table}[H]
\centering
\caption{Resumo estrutural dos $d = 23$ atributos da base \textit{UCI Credit Card Default} ($N = 30.000$).}
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{lp{4.4cm}p{8.6cm}}
\toprule
Grupo Estatístico & Variáveis ($d = 23$) & Natureza, Escala e Particularidades Observadas \\
\midrule
Contínuas ($14$) & \texttt{LIMIT\_BAL}, \texttt{AGE}, \texttt{BILL\_AMT1}--\texttt{6}, \texttt{PAY\_AMT1}--\texttt{6} & Valores monetários em $\text{NT}\$$ e anos; forte heterogeneidade de escala (\texttt{LIMIT\_BAL}: $10^4$--$10^6$; \texttt{AGE}: $21$--$79$), faturas negativas (saldo credor) e cauda pesada em \texttt{PAY\_AMT}. \\
Categóricas ($3$) & \texttt{SEX}, \texttt{EDUCATION}, \texttt{MARRIAGE} & Códigos nominais de baixa cardinalidade; \textit{one-hot} (\texttt{drop="first"}) gera $6$ indicadores binários. \\
Status Mensal ($6$) & \texttt{PAY\_0}, \texttt{PAY\_2}--\texttt{PAY\_6} & Códigos $\{-2, -1, 0\}$ (sem consumo, pago integral, rotativo em dia — não estritamente ordinais) e $\{1, \dots, 8\}$ (meses de atraso). \\
\bottomrule
\end{tabular}
\end{table}

A inspeção sistemática de sanidade evidenciou cinco propriedades que condicionam diretamente as premissas dos modelos da Seção 2:

1. **Integridade e saneamento estrutural sem vazamento:** há $0$ valores ausentes em $30.000 \times 23$ entradas. Detectaram-se códigos não documentados em `EDUCATION` ($14$ com valor $0$, $280$ com valor $5$ e $51$ com valor $6$; total $345$) e `MARRIAGE` ($54$ com valor $0$). Por tratar-se de regra determinística de domínio independente do alvo e de estatísticas amostrais, consolidaram-se tais códigos nas categorias oficiais "Outros" (`EDUCATION` $\in \{0, 5, 6\} \mapsto 4$; `MARRIAGE` $= 0 \mapsto 3$) antes do particionamento.
2. **Desbalanceamento moderado do alvo:** conforme a Figura 1(a), há $23.364$ adimplentes ($77{,}88\%$) e $6.636$ inadimplentes ($22{,}12\%$), razão $3{,}52 : 1$. Um classificador majoritário atingiria $77{,}88\%$ de acurácia com sensibilidade nula, tornando a acurácia inadequada como métrica principal.
3. **Heterogeneidade de escalas, faturas negativas e cauda pesada:** `LIMIT_BAL` tem média $\text{NT}\$\,167.484{,}3 \pm 129.747{,}7$ (mediana $140.000$), enquanto `AGE` tem média $35{,}5 \pm 9{,}2$ anos. Adicionalmente, $1.930$ clientes ($590$ em `BILL_AMT1`, mínimo $-\text{NT}\$\,165.580$) apresentam faturas negativas (saldo credor ou estornos), e os pagamentos exibem cauda extremamente pesada (`PAY_AMT1` possui assimetria $14{,}67$, mediana $\text{NT}\$\,2.100$, percentil $99\%$ de $\text{NT}\$\,66.522$ e máximo de $\text{NT}\$\,873.552$). Isso indica que transformações logarítmicas com sinal podem beneficiar modelos lineares, hipótese testada na ablação da Seção 4.4.
4. **Não-ordinalidade parcial dos códigos `PAY_x`:** embora `PAY_0`--`PAY_6` sejam frequentemente tratados como ordinais numéricos no pipeline padrão (e padronizados no espaço principal $d'=26$), os códigos $-2$ (sem consumo), $-1$ (pago integralmente) e $0$ (uso rotativo em dia) representam regimes qualitativamente distintos e **não** distâncias lineares de risco em relação aos atrasos $1, 2, \dots, 8$. A Seção 4.4 testa explicitamente uma ablação recodificando `PAY_x` via *one-hot* para isolar esse efeito no desempenho dos modelos lineares.
5. **Multicolinearidade em bloco e indícios de não linearidade:** a Figura 1(b) mostra forte correlação de Spearman ($\rho_S$) entre `BILL_AMT1`--`6` ($\rho_S \in [0{,}7343;\, 0{,}9111]$) e entre `PAY_0`--`6` ($\rho_S \in [0{,}4639;\, 0{,}8222]$). As maiores correlações monotônicas com o alvo pertencem a `PAY_0` ($\rho_S = 0{,}2922$), `PAY_2` ($\rho_S = 0{,}2169$), `LIMIT_BAL` ($\rho_S = -0{,}1696$) e `PAY_AMT1` ($\rho_S = -0{,}1605$). Já `BILL_AMT1`--`6` exibem correlação marginal quase nula ($\rho_S \in [-0{,}0253;\, -0{,}0001]$), sugerindo que seu poder preditivo emerge via interações com atraso e limite.

![Análise exploratória e sanidade dos dados: (a) distribuição da variável alvo ($22{,}1\%$ de inadimplência) e (b) matriz de correlação de Spearman entre atributos numéricos e alvo.](../outputs/figures/fig1_eda_sanidade.png){ width=88% }

## 1.3 Métricas de Avaliação e Auditoria do Gate de Sanidade

Diante da prevalência de $22{,}12\%$ e da matriz de custos assimétricos, empregam-se métricas complementares: **PR-AUC** (*Average Precision*, métrica primária de seleção por focar na classe minoritária positiva, com baseline aleatório $0{,}2212$), **ROC-AUC** (discriminação global invariante à prevalência), regras estritamente próprias **Log-Loss** e **Brier Score** somadas ao **ECE** (*Expected Calibration Error*) para avaliar calibração probabilística, e **F1-Score / Custo Financeiro Esperado** em $\tau = 0{,}5000$ e $\tau^* = 1/6$.

Antes de qualquer sintonia, auditou-se o Gate de Sanidade com um baseline linear ingênuo (`LogisticRegression` padrão) em *5-Fold CV* sobre $\mathbf{X}_{\text{dev}}$ (`outputs/metrics/baseline_sanity.json`), resumido na Tabela 2.

\begin{table}[H]
\centering
\caption{Auditoria do Gate de Sanidade com baseline linear ingênuo em \textit{5-Fold CV} sobre $\mathbf{X}_{\text{dev}}$ ($N_{\text{dev}} = 24.000$).}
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
\texttt{F1-Weighted} / Acurácia (5-Fold CV) & $0{,}7729$ / $0{,}8108$ & $\le 0{,}92$ & Aprovado \\
\texttt{PR-AUC} (5-Fold CV) & $0{,}5068 \pm 0{,}0124$ & Referência ($> 0{,}2212$) & Referência \\
\texttt{Log-Loss} / \texttt{Brier Score} (5-Fold CV) & $0{,}4646 \pm 0{,}0061$ / $0{,}1444 \pm 0{,}0016$ & Referência probabilística & Referência \\
\bottomrule
\end{tabular}
\end{table}

A base é integralmente **aprovada** no Gate de Sanidade: embora a acurácia ($81{,}08\%$) supere levemente o classificador majoritário ($77{,}88\%$), `ROC-AUC` ($0{,}7272$) e `F1-Score` ($0{,}3644$) ficam muito abaixo do teto de trivialidade ($0{,}92$), garantindo espaço estatístico real para a investigação teórica e empírica.

# 2. Formalismo Teórico e Premissas dos Modelos

## 2.1 Hipóteses Teóricas e Probabilísticas das Famílias Candidatas

Foram selecionadas cinco famílias estatisticamente distintas de estimadores supervisionados, cobrindo modelos lineares probabilísticos, particionamento ortogonal não paramétrico, margem máxima, aproximação neural diferenciável e *ensembles* de redução de variância e viés.

**Família 1 — Modelos Lineares Generalizados (GLM): Regressão Logística $\ell_2$ e $\ell_1$.** Sob a família exponencial de Bernoulli com função de ligação canônica *logit*, assume-se $Y \mid \mathbf{x} \sim \text{Bernoulli}(\sigma(\beta_0 + \boldsymbol{\beta}^\top \mathbf{x}))$, com $\sigma(z) = (1 + e^{-z})^{-1}$, impondo linearidade aditiva estrita nas *log-odds* $\log \frac{p(\mathbf{x})}{1-p(\mathbf{x})} = \beta_0 + \boldsymbol{\beta}^\top \mathbf{x}$. A regularização possui interpretação bayesiana exata via *Maximum A Posteriori* (MAP): a penalização $\ell_2$ (`LogReg_L2`, Ridge) corresponde a uma priori Gaussiana isotrópica $\boldsymbol{\beta} \sim \mathcal{N}(\mathbf{0}, \lambda^{-1}\mathbf{I})$ ($C = 1/\lambda$), que distribui pesos entre variáveis colineares (`BILL_AMT1`--`6`, `PAY_0`--`6`) estabilizando a variância; já a penalização $\ell_1$ (`LogReg_L1`, Lasso) impõe priori de Laplace independente $p(\beta_j) \propto \exp(-\lambda |\beta_j|)$, induzindo esparsidade exata ($\hat{\beta}_j = 0$).

**Família 2 — Árvores de Decisão CART.** Árvores CART particionam recursivamente $\mathbb{R}^{d'}$ em $L$ regiões retangulares disjuntas $\{R_m\}_{m=1}^{L}$ mediante cortes binários gulosos ortogonais aos eixos, aproximando a densidade condicional por uma função constante por partes $\hat{p}_{\text{CART}}(\mathbf{x}) = \sum_{m=1}^{L} \hat{p}_m\,\mathbb{I}(\mathbf{x} \in R_m)$, onde $\hat{p}_m = \frac{1}{|R_m|}\sum_{i:\mathbf{x}_i \in R_m} y_i$ é o estimador de máxima verossimilhança de Bernoulli restrito à folha $R_m$. Do ponto de vista probabilístico, maximizar a redução de entropia equivale diretamente a maximizar a **log-verossimilhança de perfil** do modelo constante por partes, enquanto o critério de **Gini** $G(R_m) = 2\hat{p}_m(1 - \hat{p}_m)$ atua como sua aproximação quadrática de segunda ordem em torno de $1/2$ (além de coincidir com a variância da resposta de Bernoulli na folha). Testaram-se dois regimes: `CART_Sem_Poda` (baixo viés e variância extrema em folhas puras) e `CART_Podada` (regularizada por `max_depth` e `min_samples_leaf`).

**Família 3 — Classificador de Margem Máxima (SVM Linear).** O `LinearSVC` opera deliberadamente fora da formulação de verossimilhança probabilística direta: codificando $\tilde{y}_i \in \{-1, +1\}$, minimiza a perda *Hinge* regularizada $\frac{1}{2}\|\mathbf{w}\|_2^2 + C\sum_{i=1}^{n}\max(0, 1 - \tilde{y}_i(\mathbf{w}^\top \mathbf{x}_i + b))$. Como o escore bruto $s(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$ depende apenas dos vetores de suporte próximos à margem e não representa uma probabilidade calibrada, aplica-se calibração *a posteriori* via *Platt Scaling* ($\hat{p}_{\text{Platt}}(\mathbf{x}) = \sigma(a\,s(\mathbf{x}) + b_0)$ em CV interna de $5$ folds) e, como contraste não paramétrico na Seção 5.2, **Regressão Isotônica**. Reconhece-se como escolha de escopo que o SVM linear compartilha a premissa de hiperplano linear do GLM; um SVM com *kernel* RBF testaria margem máxima não linear, porém com custo quadrático/cúbico em $N_{\text{dev}} = 24.000$ durante busca em grade, ficando a não linearidade suave coberta pela família MLP.

**Família 4 — Rede Neural Artificial (*Multilayer Perceptron*, MLP).** O `MLP_PyTorch` modela explicitamente a resposta condicional como $Y \mid \mathbf{x} \sim \text{Bernoulli}(\sigma(f_{\boldsymbol{\theta}}(\mathbf{x})))$, onde $f_{\boldsymbol{\theta}} : \mathbb{R}^{d'} \to \mathbb{R}$ compõe transformações afins com duas camadas ocultas $(64, 32)$, normalização em lote (`BatchNorm1d`), ativações ReLU e `Dropout`, ajustando $\boldsymbol{\theta}$ por minimização da log-verossimilhança negativa (`BCEWithLogitsLoss`). Diferentemente do GLM convexo, o objetivo é **não convexo** (otimizado com Adam, *batch size* $256$, máximo de $60$ épocas e *early stopping* com paciência $8$ em $10\%$ de validação interna estratificada), possui **forte sensibilidade à escala** dos atributos (mitigada por padronização + `BatchNorm1d`), incorpora penalização $\ell_2$ (*weight decay*, análoga à priori Gaussiana sobre pesos) e impõe **viés indutivo de fronteiras contínuas e suaves por partes**, aprendendo representações combinadas sem se restringir a cortes paralelos aos eixos.

**Família 5 — *Ensembles* de Árvores: Random Forest (Bagging) e XGBoost (Boosting).** Os dois paradigmas atacam componentes complementares da decomposição do erro:

- **Random Forest:** agrega $M$ árvores profundas ajustadas em amostras *bootstrap* com subamostragem aleatória de atributos (`max_features`) em cada corte. Para estimadores de variância $\sigma^2$ e correlação par a par $\rho$, a variância da média $\hat{f}_{\text{RF}}(\mathbf{x}) = \frac{1}{M}\sum_{m=1}^{M} h_m(\mathbf{x})$ satisfaz $\text{Var}(\hat{f}_{\text{RF}}(\mathbf{x})) = \rho\sigma^2 + \frac{1-\rho}{M}\sigma^2$, preservando o baixo viés das árvores enquanto amortece drasticamente a variância ao reduzir $\rho$ e aumentar $M$.
- **XGBoost (*Extreme Gradient Boosting*):** constrói uma expansão aditiva sequencial $\hat{F}_M(\mathbf{x}) = \hat{F}_0 + \eta\sum_{m=1}^{M} h_m(\mathbf{x})$ via descida de gradiente funcional de segunda ordem sobre a *Log-Loss*, usando gradiente $g_i = \hat{p}_i - y_i$ e hessiana $h_i = \hat{p}_i(1 - \hat{p}_i)$ sob *shrinkage* $\eta$, subamostragem `subsample` e regularização $\ell_2$ nos pesos das folhas. Atua primariamente na redução de viés de aproximação ao corrigir sucessivamente resíduos no espaço de funções, controlando a variância via $\eta$ pequeno e profundidade moderada.

## 2.2 Discussão Crítica de Adequação às Premissas dos Dados

Confrontando as cinco famílias com os achados da Seção 1.2, observa-se um descompasso claro entre as premissas lineares e a geometria dos dados:

- **Modelos lineares (`LogReg_L2`, `LogReg_L1`, `LinearSVC`):** a linearidade estrita nas *log-odds* é violada por dois mecanismos distintos: **(a) não-linearidade univariada dos efeitos principais**, intensificada pela codificação ordinal de `PAY_0`--`6` (onde $\{-2, -1, 0\}$ não são ordinais e há provável quebra abrupta em $\text{PAY\_0} \ge 2$) e pela cauda pesada de `PAY_AMT`; e **(b) interações multivariadas não aditivas** entre atraso, fatura (`BILL_AMT1`, cuja correlação marginal é nula) e limite (`LIMIT_BAL`). Na Seção 4.4, uma ablação com `PAY_x` em *one-hot* e transformação logarítmica separa quantitativamente esses dois componentes.
- **Árvores CART:** dispensam suposições de linearidade e capturam naturalmente quebras de patamar e interações ortogonais, mas sem regularização sofrem colapso por variância amostral diante do ruído intrínseco do comportamento de crédito.
- **MLP (`MLP_PyTorch`):** constitui uma alternativa não linear promissora ao combinar variáveis contínuas colineares (`BILL_AMT`, `PAY_AMT`, `LIMIT_BAL`) em projeções suaves; contudo, seu viés indutivo contínuo tende a ser ligeiramente menos eficiente do que árvores na representação de degraus abruptos em variáveis discretas (`PAY_0`), além de depender da convergência estocástica em superfície não convexa.
- ***Ensembles* de árvores (`RandomForest` e `XGBoost`):** mostram-se *a priori* os mais adequados à geometria tabular mista do problema, pois herdam a flexibilidade de partições ortogonais para degraus e interações de alta ordem enquanto neutralizam a instabilidade das árvores individuais.

## 2.3 Registro Prévio de Hipótese e Critério de Falseamento

Antes da avaliação no conjunto de teste, formalizou-se o seguinte registro prévio comprometido com um diagnóstico dominante:

1. **Hipótese de Decomposição de Erro (diagnóstico dominante):** no espaço padronizado de atributos brutos ($d'=26$), o erro de generalização é **dominado por viés de aproximação** nos modelos lineares (devido a quebras de patamar em `PAY_0` e interações entre atraso, fatura e limite), sendo a variância amostral o gargalo secundário que compromete árvores individuais profundas.
2. **Previsão Observável:** **(i)** ambos os *ensembles* (`XGBoost` e `RandomForest`) superarão estatisticamente os modelos lineares e a `CART_Podada` em `PR-AUC`, `ROC-AUC`, `Log-Loss` e custo sob Risco de Bayes (verificado via *bootstrap* pareado); **(ii)** dado o diagnóstico dominante de viés de aproximação, prevê-se que o `XGBoost` supere estatisticamente o `RandomForest` no conjunto de teste por sua redução sequencial de viés funcional otimizando diretamente a *Log-Loss*.
3. **Critério de Falseamento:** a hipótese será **(a) integralmente refutada** caso algum modelo linear iguale ou supere os *ensembles* no teste (indicando fronteira de Bayes plana), ou **(b) parcialmente refutada** quanto ao mecanismo dominante caso o `XGBoost` não supere estatisticamente o `RandomForest` no teste (*bootstrap* pareado com $p \ge 0{,}05$ ou inversão), evidenciando que o erro remanescente é limitado pelo ruído irredutível nos atributos observados e que a redução de variância via Bagging já atinge o mesmo patamar do Boosting.

# 3. Protocolo Experimental e Validação Estatística

O desenho experimental segue quatro pilares formais de validade estatística:

- **Particionamento estratificado e teste rigorosamente intocado:** os $N = 30.000$ registros foram divididos em $80\%$ de desenvolvimento ($N_{\text{dev}} = 24.000$; $5.309$ inadimplentes, prevalência $22{,}12\%$) e $20\%$ de teste independente ($N_{\text{test}} = 6.000$; $1.327$ inadimplentes, $22{,}12\%$). Toda seleção de hiperparâmetros, curvas de diagnóstico e **a definição do modelo campeão** ocorreram exclusivamente em validação cruzada estratificada de $5$ partições (*5-Fold CV*) sobre $\mathbf{X}_{\text{dev}}$, mantendo $\mathbf{X}_{\text{test}}$ intocado até a avaliação final. Como todas as observações referem-se à mesma coorte transversal (outubro de 2005), a estratificação preserva a prevalência sem necessidade de corte temporal.
- **Garantia contra vazamento de dados (*data leakage*):** todas as transformações dependentes de parâmetros amostrais — `StandardScaler` nas $14$ variáveis contínuas e $6$ de status mensal, `OneHotEncoder(drop="first", handle_unknown="ignore")` nas $3$ categóricas e conversão densa para `float32` — foram encapsuladas em um `ColumnTransformer` dentro do `Pipeline` do `scikit-learn`. Médias, desvios-padrão e mapeamentos são ajustados estritamente nos *folds* de treino e apenas projetados sobre validação e teste. Além da exclusão de `ID`, confirmou-se que nenhum atributo registra informação posterior ao mês de referência (ausência de *lookahead bias*).
- **Estratégia de otimização de hiperparâmetros:** maximizou-se `PR-AUC` em *5-Fold CV* (registrando também o escore de treino via `return_train_score=True` para diagnosticar sobreajuste/subajuste). Empregou-se `GridSearchCV` para `LogReg_L2` ($C \in \{10^{-3}, 10^{-2}, 10^{-1}, 1, 10\}$), `LogReg_L1` ($C \in \{10^{-2}, 10^{-1}, 1, 10\}$, solver `saga`), `CART_Podada` (`max_depth` $\in \{3, 5, 8, 12, 16\}$, `min_samples_leaf` $\in \{10, 50, 100, 150\}$), `LinearSVC_Calibrado` ($C \in \{10^{-2}, 10^{-1}, 1, 10\}$, Platt em CV interna $5$-fold), `MLP_PyTorch` ($\text{lr} \in \{10^{-3}, 3\times 10^{-3}\}$, `weight_decay` $\in \{10^{-4}, 10^{-3}\}$, `dropout` $\in \{0{,}1, 0{,}2\}$) e `RandomForest` ($M \in \{100, 300\}$, `max_depth` $\in \{6, 10, 15, \text{None}\}$, `max_features` $\in \{\text{sqrt}, 0{,}5\}$). Para `XGBoost`, usou-se `RandomizedSearchCV` ($28$ combinações sobre $M \in \{100, 300, 500, 700\}$, $\eta \in \{0{,}005, 0{,}01, 0{,}05, 0{,}1\}$, `max_depth` $\in \{3, 5, 7\}$, `subsample` $\in \{0{,}8, 1{,}0\}$).
- **Ambiente reprodutível com `uv` e hardware de execução:** dependências travadas em `pyproject.toml`, `uv.lock` e `.python-version` (Python $3.12$), com semente global `RANDOM_SEED = 42` propagada para Python, NumPy, `scikit-learn`, `xgboost` e `torch` (`cudnn.deterministic = True`). Os experimentos foram executados em GPU **NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA 13.2)** para `XGBoost` e `MLP_PyTorch` e em CPU para os demais estimadores. Como implementações paralelas em GPU (`tree_method="hist"`, `device="cuda"` e kernels CUDA do PyTorch) diferem em ordem de redução de ponto flutuante frente ao fallback CPU, reexecuções em máquinas somente-CPU podem apresentar variações numéricas residuais ($\sim 10^{-3}$), preservando integralmente o ranqueamento e as conclusões estatísticas.

# 4. Modelagem, Teste de Ensembles e Decomposição de Erro

## 4.1 Modelos Base, Convergência, Curvas de Aprendizado e Diagnóstico de Bordas

A Tabela 3 consolida os oito estimadores ajustados em *5-Fold CV* sobre $\mathbf{X}_{\text{dev}}$, exibindo explicitamente o desempenho de **treino vs. validação** (com desvio-padrão entre *folds*) para fundamentar o diagnóstico empírico de viés e variância.

\begin{table}[H]
\centering
\caption{Seleção de modelos e hiperparâmetros via \textit{5-Fold CV} em $\mathbf{X}_{\text{dev}}$ ($N_{\text{dev}} = 24.000$, métrica \texttt{PR-AUC}). O modelo campeão é definido estritamente pelo maior \texttt{PR-AUC} de validação.}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcccl}
\toprule
Modelo & Família & Treino & Val. (CV $\pm$ dp) & Busca (s) & Melhores Hiperparâmetros \\
\midrule
\texttt{XGBoost} (Campeão CV) & Boosting & $0{,}7209$ & $\mathbf{0{,}5656 \pm 0{,}0053}$ & $72{,}6$ & $M=700$, $\eta=0{,}005$, \texttt{depth}$=7$, \texttt{sub}$=0{,}8$ \\
\texttt{RandomForest} & Bagging & $0{,}7503$ & $0{,}5617 \pm 0{,}0078$ & $117{,}8$ & $M=300$, \texttt{depth}$=10$, \texttt{max\_feat}$=0{,}5$ \\
\texttt{MLP\_PyTorch} & MLP & $0{,}5699$ & $0{,}5471 \pm 0{,}0096$ & $131{,}0$ & $\text{lr}=0{,}003$, \texttt{wd}$=10^{-4}$, \texttt{drop}$=0{,}2$ \\
\texttt{CART\_Podada} & CART & $0{,}5846$ & $0{,}5363 \pm 0{,}0106$ & $2{,}7$ & \texttt{max\_depth}$=12$, \texttt{min\_leaf}$=100$ \\
\texttt{LogReg\_L1} & Linear & $0{,}5084$ & $0{,}5071 \pm 0{,}0131$ & $6{,}2$ & $C=0{,}1$ \\
\texttt{LogReg\_L2} & Linear & $0{,}5085$ & $0{,}5068 \pm 0{,}0126$ & $4{,}2$ & $C=0{,}1$ \\
\texttt{LinearSVC\_Calibrado} & SVM & $0{,}5060$ & $0{,}5044 \pm 0{,}0131$ & $3{,}8$ & $C=1{,}0$ (Platt, CV interno $5$-fold) \\
\texttt{CART\_Sem\_Poda} & CART & $1{,}0000$ & $0{,}2884 \pm 0{,}0052$ & $1{,}0$ & \texttt{max\_depth}$=\text{None}$ (sem poda) \\
\bottomrule
\end{tabular}
\end{table}

Os números da Tabela 3 e as curvas de convergência/aprendizado (Figuras 2 e 3) estabelecem quatro diagnósticos claros:

1. **Subajuste estrutural dos modelos lineares:** `LogReg_L2`, `LogReg_L1` e `LinearSVC_Calibrado` exibem lacunas treino-validação praticamente nulas ($0{,}5085$ vs. $0{,}5068$; $\text{gap} = 0{,}0017$). Na curva de aprendizado da Figura 3(d), treino e validação colam sobre o mesmo platô horizontal desde $3.000$ até $19.200$ amostras: adicionar dados ou variar $C$ não melhora o modelo, confirmando viés puro de especificação no espaço $d'=26$.
2. **Colapso por variância e recuperação por poda na CART:** `CART_Sem_Poda` memoriza o treino (`PR-AUC` $= 1{,}0000$, `Log-Loss` $= 0{,}0006$) e colapsa na validação (`PR-AUC` $= 0{,}2884$, `Log-Loss` $= 9{,}9201$). A imposição de `min_samples_leaf` $= 100$ e `max_depth` $= 12$ eleva a `PR-AUC` em $+0{,}2479$ ($0{,}5363$), reduzindo o *gap* para $0{,}0483$.
3. **Convergência controlada do `MLP_PyTorch`:** a Figura 2 ilustra a dinâmica por época do MLP vencedor. O *early stopping* interrompe o treinamento selecionando a época $17$ (`Min Val Loss` $= 0{,}4315$, `Val PR-AUC` $= 0{,}5391$), antes que a divergência contínua da perda de treino provoque sobreajuste. Na curva de aprendizado (Figura 3c), o MLP exibe *gap* reduzido ($0{,}0212$) e curva de validação quase estabilizada em $0{,}5427$.
4. **Checagem de bordas da grade de busca:** na grade ampliada, `CART_Podada` (`max_depth` $= 12 \in \{3, 5, 8, 12, 16\}$; `min_samples_leaf` $= 100 \in \{10, 50, 100, 150\}$) e `RandomForest` (`max_depth` $= 10 \in \{6, 10, 15, \text{None}\}$) atingiram ótimos **interiores**. No `XGBoost`, o melhor ponto ocorreu na borda mais conservadora de *shrinkage* ($M=700, \eta=0{,}005$, `CV PR-AUC` $= 0{,}5656$), apenas $+0{,}0005$ acima de $M=500, \eta=0{,}01$ ($0{,}5651$), confirmando um platô raso de convergência (verificado na Seção 4.3). No `MLP_PyTorch`, `lr` $= 0{,}003$ e `weight_decay` $= 10^{-4}$ ficaram nos limites da grade enxuta, porém a regularização efetiva é dominada pelo *dropout* ($0{,}2$) e pelo *early stopping* interno (época $17$ de $60$).

![Dinâmica de treinamento e convergência do `MLP_PyTorch` por época: (a) função de perda `BCEWithLogitsLoss` e (b) `PR-AUC` com marcação do *early stopping* na época $17$.](../outputs/figures/fig8_treinamento_mlp_epocas.png){ width=88% }

![Curvas de aprendizado (*learning curves*, 5-Fold CV) por tamanho da amostra de treinamento para (a) `XGBoost`, (b) `RandomForest`, (c) `MLP_PyTorch` e (d) `LogReg_L2`.](../outputs/figures/fig9_learning_curve_amostras.png){ width=88% }

## 4.2 Análise Mecanística: Profundidade, Medida Direta de Variância e Efeito de $\rho$

A Figura 4 isola o comportamento de árvore individual, Bagging (`RandomForest`, $M=150$, `max_features` $=\text{sqrt}$) e Boosting (`XGBoost`, $M=150$, $\eta=0{,}05$, `subsample` $=0{,}8$) ao variar `max_depth` $\in \{2, 3, 4, 6, 8, 10, 14, 20\}$. Nota-se por que a CART ótima da Figura 4 ocorre em `max_depth` $= 6$ (sem restrição em `min_samples_leaf`), ao passo que a `CART_Podada` da Tabela 3 seleciona `max_depth` $= 12$: nesta última, o parâmetro `min_samples_leaf` $= 100$ impede a criação de folhas esparsas antes que a árvore atinja profundidade $12$, permitindo ramos mais profundos apenas em regiões densas.

![Curvas de viés-variância em *5-Fold CV* sobre $\mathbf{X}_{\text{dev}}$ variando `max_depth`: (a) `PR-AUC` e (b) `Log-Loss` para Árvore CART, Random Forest e XGBoost.](../outputs/figures/fig2_vies_variancia_curvas.png){ width=88% }

Na Figura 4: **(i)** a **CART** percorre os três regimes clássicos — subajuste (`depth` $2$--$3$, `PR-AUC` $\approx 0{,}43$--$0{,}47$), ótimo local (`depth` $= 6$, `PR-AUC` $\approx 0{,}515$) e explosão de variância (`depth` $\ge 8$, com `Log-Loss` $> 2{,}0$); **(ii)** o **Random Forest** neutraliza a explosão de variância mesmo em `depth` $= 20$ (validação estável em `PR-AUC` $\approx 0{,}55$--$0{,}56$ e `Log-Loss` $\approx 0{,}43$--$0{,}44$); e **(iii)** o **XGBoost** já atinge `PR-AUC` $> 0{,}55$ em `depth` $= 2$--$3$ (comprovando redução agressiva de viés com aprendizes rasos), mas exibe leve elevação da `Log-Loss` para `depth` $\ge 10$ sob $\eta = 0{,}05$ fixo ao ajustar resíduos ruidosos.

Para ir além da inferência indireta pelo *gap* treino-validação, realizaram-se duas medições mecanísticas diretas em $\mathbf{X}_{\text{dev}}$ (sem tocar em $\mathbf{X}_{\text{test}}$), consolidadas na Tabela 4: **(a)** decomposição direta do Brier Score via $B = 20$ reamostras *bootstrap* sobre $80\%/20\%$ interno de $\mathbf{X}_{\text{dev}}$, separando $\mathbb{E}[(\hat{p}_b - y)^2] = \mathbb{E}[(\bar{p} - y)^2] + \mathbb{E}[\text{Var}_b(\hat{p}_b)]$ (`outputs/metrics/bootstrap_variance_decomp.csv`); e **(b)** variação de `max_features` no Random Forest medindo explicitamente a correlação média par a par $\hat{\rho}$ entre as árvores do *ensemble* (`outputs/metrics/rf_rho_analysis.csv`).

\begin{table}[H]
\centering
\caption{Evidência mecanística direta em $\mathbf{X}_{\text{dev}}$: (a) decomposição do Brier Score em $B = 20$ bootstraps e (b) efeito de \texttt{max\_features} sobre a correlação par a par $\hat{\rho}$ entre árvores no Random Forest ($M = 150$, \texttt{max\_depth} $= 10$).}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lcccc|lccc}
\toprule
\multicolumn{5}{c|}{(a) Decomposição Direta de Variância ($B=20$)} & \multicolumn{4}{c}{(b) Efeito de \texttt{max\_features} no RF ($\hat{\rho}$)} \\
\cmidrule(lr){1-5} \cmidrule(lr){6-9}
Modelo & Brier & $\text{Bias}^2+\text{Ruído}$ & $\text{Var}(\hat{p})$ & \% Var. & \texttt{max\_features} & CV PR-AUC & CV LogLoss & $\hat{\rho}$ médio \\
\midrule
\texttt{LogReg\_L2} & $0{,}14656$ & $0{,}14634$ & $0{,}00022$ & $0{,}15\%$ & $0{,}10$ ($2$ atribs.) & $0{,}5530$ & $0{,}4326$ & $0{,}5205$ \\
\texttt{CART\_Sem\_Poda} & $0{,}27527$ & $0{,}14539$ & $0{,}12988$ & $47{,}18\%$ & \texttt{sqrt} ($5$ atribs.) & $0{,}5604$ & $0{,}4274$ & $0{,}5699$ \\
\texttt{CART\_Podada} & $0{,}14421$ & $0{,}13575$ & $0{,}00846$ & $5{,}87\%$ & $0{,}50$ ($13$ atribs.) & $0{,}5616$ & $\mathbf{0{,}4271}$ & $0{,}5917$ \\
\texttt{Bagging} (\texttt{mf=1.0}) & $0{,}13771$ & $0{,}13562$ & $0{,}00209$ & $1{,}52\%$ & $0{,}75$ ($19$ atribs.) & $0{,}5627$ & $0{,}4276$ & $0{,}5952$ \\
\texttt{RF} (\texttt{mf=sqrt}) & $\mathbf{0{,}13643}$ & $\mathbf{0{,}13534}$ & $0{,}00109$ & $0{,}80\%$ & $1{,}00$ (Bagging) & $\mathbf{0{,}5628}$ & $0{,}4276$ & $0{,}5966$ \\
\texttt{XGBoost} & $0{,}13686$ & $0{,}13544$ & $0{,}00142$ & $1{,}03\%$ & \multicolumn{4}{l}{\textit{Obs.:} menor \texttt{max\_features} reduz $\hat{\rho}$, mas eleva viés.} \\
\bottomrule
\end{tabular}
\end{table}

Os números da Tabela 4 materializam a teoria de decomposição de erro de forma inequívoca:

- Na `CART_Sem_Poda`, quase metade do erro quadrático ($47{,}18\%$, $\text{Var}(\hat{p}) = 0{,}12988$) provém de variância pura. O `Bagging` puro (`max_features` $= 1{,}0$) derruba essa variância em $62\times$ (para $0{,}00209$), e o descorrelacionamento por atributos no `RandomForest` (`max_features` $=\text{sqrt}$) reduz a variância quase pela **metade novamente** (para $0{,}00109$, ou $0{,}80\%$ do Brier), reduzindo a correlação média entre árvores de $\hat{\rho} = 0{,}5966$ para $\hat{\rho} = 0{,}5699$. Em contrapartida, restringir excessivamente `max_features` $= 0{,}10$ derruba $\hat{\rho}$ para $0{,}5205$, mas introduz viés nas árvores individuais (degradando `PR-AUC` para $0{,}5530$ e `Log-Loss` para $0{,}4326$), pois `PAY_0` deixa de entrar em muitos cortes iniciais.
- Na `LogReg_L2`, a variância preditiva representa apenas $0{,}15\%$ do Brier ($0{,}00022$), provando diretamente que $99{,}85\%$ de seu erro decorre de viés estrutural e ruído.
- `RandomForest` e `XGBoost` atingem ambos $\text{Bias}^2 + \text{Ruído} \approx 0{,}1353$--$0{,}1354$ e variância $\approx 0{,}0011$--$0{,}0014$, indicando convergência para um mesmo patamar dominado pelo ruído irredutível.

## 4.3 Sensibilidade do Boosting a $M$ e $\eta$

A Figura 5 analisa o efeito conjunto de $M \in [50, 500]$ e $\eta \in \{0{,}01, 0{,}05, 0{,}1\}$ no `XGBoost` usando a profundidade ótima selecionada na Tabela 3 (`max_depth` $= 7$, `subsample` $= 0{,}8$).

![Análise de sensibilidade do `XGBoost` (`max_depth` $= 7$, `subsample` $= 0{,}8$) em *5-Fold CV* variando $M$ e $\eta$: (a) `PR-AUC` e (b) `Log-Loss` com faixas de $\pm 1$ desvio-padrão.](../outputs/figures/fig3_sensibilidade_boosting.png){ width=88% }

Com $\eta = 0{,}1$, a `PR-AUC` de treino dispara rumo a $1{,}0$ enquanto a validação degrada monotonicamente (`Log-Loss` sobe de $0{,}429$ em $M=50$ para $\approx 0{,}493$ em $M=500$) pela amplificação de ruído nas árvores profundas (`depth` $= 7$). Com $\eta = 0{,}05$, o ótimo ocorre em $M \approx 100$ seguido de sobreajuste gradual. Já com $\eta = 0{,}01$, o modelo converge suavemente para o platô ótimo (`PR-AUC` $\approx 0{,}565$, `Log-Loss` $\approx 0{,}426$) entre $M = 300$ e $500$, justificando mecanisticamente a seleção de taxa conservadora ($\eta = 0{,}005$, $M = 700$) na busca aleatória.

## 4.4 Ablação de Representação Linear: Viés de Codificação vs. Interações

Para testar se a inferioridade da família linear decorria de interações multivariadas genuínas ou da codificação ordinal imposta a `PAY_0`--`6` (Seção 1.2), conduziu-se um experimento de ablação (\nolinkurl{outputs/metrics/ablation_linear_encoding.csv}) comparando `LogReg_L2` no espaço padrão ($d'=26$) contra duas representações enriquecidas: **(i)** `PAY_0`--`6` em *one-hot* ($d'=78$), permitindo que o GLM aprenda coeficientes independentes para cada patamar de atraso; e **(ii)** `PAY` *one-hot* combinado à transformação $\text{sign}(x)\log(1 + |x|)$ nas $13$ variáveis monetárias assimétricas (`LIMIT_BAL`, `BILL_AMT1`--`6`, `PAY_AMT1`--`6`). Os resultados constam na Tabela 5.

\begin{table}[H]
\centering
\caption{Ablação de representação para \texttt{LogReg\_L2} (otimização de $C$ em \textit{5-Fold CV} sobre $\mathbf{X}_{\text{dev}}$ e avaliação em $\mathbf{X}_{\text{test}}$, $N_{\text{test}} = 6.000$).}
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{lccccccc}
\toprule
Variante de \texttt{LogReg\_L2} & $d'$ & Melhor $C$ & CV PR-AUC & Teste PR-AUC & Teste ROC-AUC & Teste LogLoss & Custo ($\tau^*$) \\
\midrule
Baseline (\texttt{PAY} Ordinal) & $26$ & $0{,}1$ & $0{,}5068$ & $0{,}4949$ & $0{,}7097$ & $0{,}4704$ & $4.173$ \\
\texttt{PAY} One-Hot & $78$ & $1{,}0$ & $0{,}5431$ & $0{,}5268$ & $0{,}7584$ & $0{,}4422$ & $3.575$ \\
\texttt{PAY} One-Hot + SignedLog1p & $78$ & $1{,}0$ & $\mathbf{0{,}5494}$ & $\mathbf{0{,}5319}$ & $\mathbf{0{,}7633}$ & $\mathbf{0{,}4403}$ & $\mathbf{3.415}$ \\
\midrule
\textit{Referência: \texttt{XGBoost} (espaço bruto)} & $26$ & --- & $0{,}5656$ & $0{,}5543$ & $0{,}7788$ & $0{,}4303$ & $3.365$ \\
\bottomrule
\end{tabular}
\end{table}

Este achado refina substancialmente a interpretação teórica do problema: **mais da metade** do déficit aparente da Regressão Logística frente ao `XGBoost` ($+0{,}0370$ de $+0{,}0594$ em `PR-AUC`, $+0{,}0536$ de $+0{,}0691$ em `ROC-AUC`, e $93{,}8\%$ da diferença de custo em $\tau^*$: de $4.173$ para $3.415$) provinha de **não-linearidades univariadas nos efeitos principais** (o degrau de `PAY_x` e a cauda pesada monetária) bloqueadas pela codificação ordinal linear. Ainda assim, mesmo após remover completamente esse viés de codificação, permanece uma vantagem consistente dos *ensembles* ($+0{,}0224$ em `PR-AUC`, $+0{,}0155$ em `ROC-AUC` e $-0{,}0100$ em `Log-Loss`), que corresponde à parcela genuína das **interações multivariadas não aditivas** demonstradas na Seção 5.3.

# 5. Resultados, Calibração, Teoria de Decisão e Interpretabilidade

## 5.1 Avaliação Comparativa no Conjunto de Teste e *Bootstrap* Pareado

Fixados todos os hiperparâmetros e o modelo campeão (`XGBoost`) estritamente pela validação cruzada (Tabela 3), os oito modelos foram reajustados sobre $\mathbf{X}_{\text{dev}}$ ($24.000$) e avaliados uma única vez em $\mathbf{X}_{\text{test}}$ ($6.000$). A Tabela 6 apresenta as métricas com IC $95\%$ via $1.000$ reamostragens *bootstrap* e a Figura 6 exibe as curvas ROC e Precision-Recall.

\begin{table}[H]
\centering
\caption{Desempenho final no conjunto de teste intocado ($N_{\text{test}} = 6.000$) com IC 95\% via $1.000$ reamostragens \textit{bootstrap}.}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lcccc}
\toprule
Modelo & \texttt{ROC-AUC} [IC 95\%] & \texttt{PR-AUC} [IC 95\%] & \texttt{Log-Loss} [IC 95\%] & \texttt{Brier Score} [IC 95\%] \\
\midrule
\texttt{XGBoost} (Campeão CV) & $\mathbf{0{,}7788}$ $[0{,}7648;\, 0{,}7946]$ & $0{,}5543$ $[0{,}5243;\, 0{,}5838]$ & $\mathbf{0{,}4303}$ $[0{,}4155;\, 0{,}4441]$ & $\mathbf{0{,}1353}$ $[0{,}1295;\, 0{,}1406]$ \\
\texttt{RandomForest} & $0{,}7756$ $[0{,}7615;\, 0{,}7915]$ & $\mathbf{0{,}5550}$ $[0{,}5250;\, 0{,}5849]$ & $0{,}4317$ $[0{,}4165;\, 0{,}4458]$ & $0{,}1355$ $[0{,}1297;\, 0{,}1411]$ \\
\texttt{MLP\_PyTorch} & $0{,}7727$ $[0{,}7584;\, 0{,}7882]$ & $0{,}5460$ $[0{,}5161;\, 0{,}5746]$ & $0{,}4332$ $[0{,}4192;\, 0{,}4466]$ & $0{,}1362$ $[0{,}1308;\, 0{,}1415]$ \\
\texttt{CART\_Podada} & $0{,}7523$ $[0{,}7358;\, 0{,}7689]$ & $0{,}5193$ $[0{,}4909;\, 0{,}5496]$ & $0{,}4612$ $[0{,}4403;\, 0{,}4798]$ & $0{,}1411$ $[0{,}1350;\, 0{,}1467]$ \\
\texttt{LogReg\_L2} & $0{,}7097$ $[0{,}6925;\, 0{,}7277]$ & $0{,}4949$ $[0{,}4642;\, 0{,}5259]$ & $0{,}4704$ $[0{,}4553;\, 0{,}4851]$ & $0{,}1466$ $[0{,}1409;\, 0{,}1520]$ \\
\texttt{LogReg\_L1} & $0{,}7088$ $[0{,}6914;\, 0{,}7268]$ & $0{,}4940$ $[0{,}4635;\, 0{,}5247]$ & $0{,}4708$ $[0{,}4556;\, 0{,}4855]$ & $0{,}1468$ $[0{,}1410;\, 0{,}1522]$ \\
\texttt{LinearSVC\_Calibrado} & $0{,}7065$ $[0{,}6890;\, 0{,}7252]$ & $0{,}4922$ $[0{,}4623;\, 0{,}5235]$ & $0{,}4712$ $[0{,}4560;\, 0{,}4859]$ & $0{,}1468$ $[0{,}1410;\, 0{,}1522]$ \\
\texttt{CART\_Sem\_Poda} & $0{,}6078$ $[0{,}5937;\, 0{,}6217]$ & $0{,}2846$ $[0{,}2686;\, 0{,}3017]$ & $4{,}4600$ $[4{,}2849;\, 4{,}6348]$ & $0{,}2769$ $[0{,}2660;\, 0{,}2878]$ \\
\bottomrule
\end{tabular}
\end{table}

Como ICs marginais frequentemente se sobrepõem mesmo quando há diferenças pareadas reais (caso de `XGBoost` vs. `CART_Podada` em `PR-AUC`), a Tabela 7 reporta testes de ***bootstrap* pareado** sobre as mesmas $1.000$ reamostras (`outputs/metrics/paired_bootstrap.csv`).

\begin{table}[H]
\centering
\caption{Comparação estatística via \textit{bootstrap} pareado ($B = 1.000$ reamostras idênticas) no conjunto de teste ($N_{\text{test}} = 6.000$). Valores em negrito indicam diferença significativa ao nível de $95\%$.}
\scriptsize
\setlength{\tabcolsep}{2.8pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
Comparação ($A - B$) & $\Delta$\texttt{PR-AUC} [IC 95\%] ($p$) & $\Delta$\texttt{ROC-AUC} [IC 95\%] ($p$) & $\Delta$\texttt{Log-Loss} [IC 95\%] ($p$) & $\Delta$Custo ($\tau^*$) [IC 95\%] ($p$) \\
\midrule
\texttt{XGB} $-$ \texttt{RF} & $-0{,}0007$ $[-0{,}0065;\, +0{,}0048]$ ($0{,}778$) & $+0{,}0033$ $[-0{,}0003;\, +0{,}0065]$ ($0{,}068$) & $-0{,}0013$ $[-0{,}0030;\, +0{,}0006]$ ($0{,}168$) & $-43$ $[-119;\, +31]$ ($0{,}286$) \\
\texttt{XGB} $-$ \texttt{MLP} & $+0{,}0083$ $[-0{,}0065;\, +0{,}0234]$ ($0{,}276$) & $\mathbf{+0{,}0062}$ $[+0{,}0002;\, +0{,}0123]$ ($0{,}044$) & $-0{,}0029$ $[-0{,}0063;\, +0{,}0006]$ ($0{,}096$) & $-79$ $[-201;\, +38]$ ($0{,}200$) \\
\texttt{XGB} $-$ \texttt{CART\_P} & $\mathbf{+0{,}0350}$ $[+0{,}0228;\, +0{,}0476]$ ($<0{,}001$) & $\mathbf{+0{,}0265}$ $[+0{,}0178;\, +0{,}0341]$ ($<0{,}001$) & $\mathbf{-0{,}0309}$ $[-0{,}0433;\, -0{,}0197]$ ($<0{,}001$) & $\mathbf{-244}$ $[-383;\, -91]$ ($<0{,}001$) \\
\texttt{XGB} $-$ \texttt{LogReg} & $\mathbf{+0{,}0594}$ $[+0{,}0412;\, +0{,}0768]$ ($<0{,}001$) & $\mathbf{+0{,}0691}$ $[+0{,}0553;\, +0{,}0830]$ ($<0{,}001$) & $\mathbf{-0{,}0401}$ $[-0{,}0470;\, -0{,}0333]$ ($<0{,}001$) & $\mathbf{-808}$ $[-1.011;\, -609]$ ($<0{,}001$) \\
\texttt{RF} $-$ \texttt{CART\_P} & $\mathbf{+0{,}0357}$ $[+0{,}0230;\, +0{,}0492]$ ($<0{,}001$) & $\mathbf{+0{,}0233}$ $[+0{,}0150;\, +0{,}0307]$ ($<0{,}001$) & $\mathbf{-0{,}0296}$ $[-0{,}0419;\, -0{,}0185]$ ($<0{,}001$) & $\mathbf{-201}$ $[-331;\, -55]$ ($0{,}008$) \\
\texttt{RF} $-$ \texttt{LogReg} & $\mathbf{+0{,}0601}$ $[+0{,}0424;\, +0{,}0775]$ ($<0{,}001$) & $\mathbf{+0{,}0658}$ $[+0{,}0518;\, +0{,}0795]$ ($<0{,}001$) & $\mathbf{-0{,}0387}$ $[-0{,}0463;\, -0{,}0318]$ ($<0{,}001$) & $\mathbf{-765}$ $[-967;\, -560]$ ($<0{,}001$) \\
\bottomrule
\end{tabular}%
}
\end{table}

![Desempenho discriminativo no conjunto de teste intocado ($N_{\text{test}} = 6.000$): (a) curvas ROC e (b) curvas Precision-Recall frente ao baseline de prevalência ($0{,}221$).](../outputs/figures/fig4_roc_pr_curves.png){ width=88% }

O *bootstrap* pareado esclarece dois resultados essenciais: **(1)** ambos os *ensembles* superam de modo estatisticamente inequívoco tanto a `CART_Podada` quanto a `LogReg_L2` em todas as métricas ($p \le 0{,}008$); **(2)** entre **`XGBoost`** e **`RandomForest`**, ocorre **empate estatístico completo** em todas as métricas ($\Delta\text{PR-AUC} = -0{,}0007$, $p = 0{,}778$; $\Delta\text{ROC-AUC} = +0{,}0033$, $p = 0{,}068$; $\Delta\text{Log-Loss} = -0{,}0013$, $p = 0{,}168$; $\Delta\text{Custo} = -43$, $p = 0{,}286$), com o `MLP_PyTorch` também muito próximo (diferença significativa apenas em `ROC-AUC`, $p = 0{,}044$). Essa convergência de três arquiteturas radicalmente distintas (Boosting, Bagging e Rede Neural) para `Log-Loss` $\approx 0{,}430$--$0{,}433$ e `PR-AUC` $\approx 0{,}546$--$0{,}555$ constitui forte evidência de que o desempenho atingiu o **teto de ruído irredutível** imposto pelos atributos observados — de modo que `Log-Loss` $= 0{,}4303$ representa um **limite superior** para o risco de Bayes irredutível (entropia condicional $H(Y \mid \mathbf{X})$).

## 5.2 Calibração Probabilística, Regressão Isotônica e Risco de Bayes

Um estimador é calibrado quando $\mathbb{P}(Y = 1 \mid \hat{p}(\mathbf{X}) = q) = q$. Como *bins* uniformes sofrem elevada variância nas caudas esparsas de $\hat{p}$, a calibração foi avaliada quantitativamente por **ECE** (*Expected Calibration Error*) em $10$ *bins* por quantis ($\approx 600$ clientes/bin) e $10$ *bins* uniformes, além de `Brier Score` e `Log-Loss`, comparando ainda **Platt Scaling** vs. **Regressão Isotônica** no `LinearSVC` (`outputs/metrics/calibration_ece.csv`, Tabela 8 e Figura 7a).

\begin{table}[H]
\centering
\caption{Auditoria quantitativa de calibração no conjunto de teste ($N_{\text{test}} = 6.000$): ECE em $10$ \textit{bins} por quantis ($\approx 600$ clientes/bin) e uniformes, Brier Score e Log-Loss.}
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lcccc}
\toprule
Modelo / Método de Calibração & ECE (Quantis) & ECE (Uniforme) & Brier Score & Log-Loss \\
\midrule
\texttt{XGBoost} (nativo) & $\mathbf{0{,}0100}$ & $0{,}0113$ & $\mathbf{0{,}1353}$ & $\mathbf{0{,}4303}$ \\
\texttt{RandomForest} (nativo) & $0{,}0149$ & $\mathbf{0{,}0085}$ & $0{,}1355$ & $0{,}4317$ \\
\texttt{MLP\_PyTorch} (nativo) & $0{,}0150$ & $0{,}0091$ & $0{,}1362$ & $0{,}4332$ \\
\texttt{CART\_Podada} & $0{,}0354$ & $0{,}0349$ & $0{,}1411$ & $0{,}4612$ \\
\texttt{LogReg\_L2} (espaço padrão) & $0{,}0518$ & $0{,}0491$ & $0{,}1466$ & $0{,}4704$ \\
\texttt{LinearSVC} (Platt Scaling, CV 5-fold) & $0{,}0508$ & $0{,}0469$ & $0{,}1468$ & $0{,}4712$ \\
\texttt{LinearSVC} (Regressão Isotônica, CV 5-fold) & $0{,}0122$ & $0{,}0109$ & $0{,}1436$ & $0{,}4576$ \\
\texttt{LinearSVC} ($\sigma(s)$ sem escala — referência ilustrativa) & $0{,}1730$ & $0{,}1640$ & $0{,}1769$ & $0{,}5413$ \\
\bottomrule
\end{tabular}
\end{table}

Os números revelam um resultado instrutivo: **(1)** `XGBoost` ($\text{ECE}_q = 0{,}0100$), `RandomForest` ($0{,}0149$) e `MLP_PyTorch` ($0{,}0150$) já emergem nativamente bem calibrados ao longo de todos os decis; **(2)** aplicar $\sigma(s)$ sem ajuste de escala sobre a margem da perda Hinge (`Brier` $= 0{,}1769$, $\text{ECE}_q = 0{,}1730$) serve apenas como referência ilustrativa de que margens de SVM não são probabilidades; **(3)** mais revelador é o contraste entre *Platt Scaling* e **Regressão Isotônica** no `LinearSVC`: como o escore linear possui distorção não sigmoidal devido ao degrau em `PAY_0`, o Platt paramétrico estagna em $\text{ECE}_q = 0{,}0508$ (alinhado à `LogReg_L2`, $0{,}0518$), ao passo que a **Regressão Isotônica** (não paramétrica monotônica) derruba o $\text{ECE}_q$ para $0{,}0122$ e reduz a `Log-Loss` de $0{,}4712$ para $0{,}4576$ (sem alterar a ordenação ROC/PR).

Sob a matriz de custos assimétricos ($C_{\text{FN}} = 5$, $C_{\text{FP}} = 1$), o risco condicional esperado é $R(\hat{y} = 1 \mid \mathbf{x}) = C_{\text{FP}}(1 - p(\mathbf{x}))$ e $R(\hat{y} = 0 \mid \mathbf{x}) = C_{\text{FN}}\,p(\mathbf{x})$. A regra ótima de Bayes classifica $\hat{y} = 1$ se e somente se

$$C_{\text{FP}}(1 - p(\mathbf{x})) \le C_{\text{FN}}\,p(\mathbf{x}) \iff p(\mathbf{x}) \ge \tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{1}{1 + 5} = \frac{1}{6} \approx 0{,}1667.$$

A Figura 7(b) e a Tabela 9 comparam o limiar ingênuo $\tau = 0{,}5000$ ao limiar ótimo $\tau^* = 0{,}1667$ em $\mathbf{X}_{\text{test}}$ (`outputs/metrics/bayes_decision.csv`).

![Calibração probabilística e decisão sob Risco de Bayes no teste ($N_{\text{test}} = 6.000$): (a) diagrama de confiabilidade em $10$ decis com histograma de contagens e ECE, e (b) custo financeiro esperado por cliente vs. limiar $\tau$ ($C_{\text{FN}} = 5$, $C_{\text{FP}} = 1$).](../outputs/figures/fig5_calibracao_risco_bayes.png){ width=88% }

\begin{table}[H]
\centering
\caption{Impacto financeiro entre $\tau = 0{,}5000$ e o limiar ótimo de Bayes $\tau^* = 0{,}1667$ em $\mathbf{X}_{\text{test}}$ ($N_{\text{test}} = 6.000$, $C_{\text{FN}} = 5$, $C_{\text{FP}} = 1$).}
\footnotesize
\setlength{\tabcolsep}{3.8pt}
\begin{tabular}{lcrrrrrrrrr}
\toprule
Modelo & $\tau$ & TP & FP & FN & TN & Custo Tot. & Custo Méd. & Precisão & Recall & F1 \\
\midrule
\texttt{XGBoost} & $0{,}5000$ & $459$ & $232$ & $868$ & $4.441$ & $4.572$ & $0{,}7620$ & $0{,}6643$ & $0{,}3459$ & $0{,}4549$ \\
\texttt{XGBoost} & $\mathbf{0{,}1667}$ & $965$ & $1.555$ & $362$ & $3.118$ & $\mathbf{3.365}$ & $\mathbf{0{,}5608}$ & $0{,}3829$ & $0{,}7272$ & $0{,}5017$ \\
\texttt{RandomForest} & $0{,}5000$ & $464$ & $228$ & $863$ & $4.445$ & $4.543$ & $0{,}7572$ & $0{,}6705$ & $0{,}3497$ & $0{,}4596$ \\
\texttt{RandomForest} & $0{,}1667$ & $943$ & $1.488$ & $384$ & $3.185$ & $3.408$ & $0{,}5680$ & $0{,}3879$ & $0{,}7106$ & $\mathbf{0{,}5019}$ \\
\texttt{MLP\_PyTorch} & $0{,}5000$ & $452$ & $212$ & $875$ & $4.461$ & $4.587$ & $0{,}7645$ & $0{,}6807$ & $0{,}3406$ & $0{,}4540$ \\
\texttt{MLP\_PyTorch} & $0{,}1667$ & $996$ & $1.789$ & $331$ & $2.884$ & $3.444$ & $0{,}5740$ & $0{,}3576$ & $0{,}7506$ & $0{,}4844$ \\
\texttt{CART\_Podada} & $0{,}5000$ & $502$ & $284$ & $825$ & $4.389$ & $4.409$ & $0{,}7348$ & $0{,}6387$ & $0{,}3783$ & $0{,}4752$ \\
\texttt{CART\_Podada} & $0{,}1667$ & $964$ & $1.794$ & $363$ & $2.879$ & $3.609$ & $0{,}6015$ & $0{,}3495$ & $0{,}7265$ & $0{,}4720$ \\
\texttt{LogReg\_L2} & $0{,}5000$ & $324$ & $141$ & $1.003$ & $4.532$ & $5.156$ & $0{,}8593$ & $0{,}6968$ & $0{,}2442$ & $0{,}3616$ \\
\texttt{LogReg\_L2} & $0{,}1667$ & $1.002$ & $2.548$ & $325$ & $2.125$ & $4.173$ & $0{,}6955$ & $0{,}2823$ & $0{,}7551$ & $0{,}4109$ \\
\texttt{LinearSVC\_Calib.} & $0{,}1667$ & $999$ & $2.575$ & $328$ & $2.098$ & $4.215$ & $0{,}7025$ & $0{,}2795$ & $0{,}7528$ & $0{,}4077$ \\
\texttt{CART\_Sem\_Poda} & $0{,}1667$ & $533$ & $868$ & $794$ & $3.805$ & $4.838$ & $0{,}8063$ & $0{,}3804$ & $0{,}4017$ & $0{,}3908$ \\
\bottomrule
\end{tabular}
\end{table}

Migrar o `XGBoost` de $\tau = 0{,}5000$ para $\tau^* = 0{,}1667$ reduz o custo total de $4.572$ para $3.365$ ($-26{,}40\%$, economizando $1.207$ unidades; e $-34{,}74\%$ frente à `LogReg_L2` em $\tau = 0{,}50$). Como teste operacional de calibração na Figura 7(b), os modelos bem calibrados atingem seu mínimo empírico rente à reta teórica $\tau^* = 0{,}167$ (`XGBoost` em $\tau = 0{,}15$, `MLP` em $0{,}16$, `RandomForest` em $0{,}18$), enquanto a `LogReg_L2` desloca o mínimo para $\tau = 0{,}24$ devido à descalibração na faixa $\hat{p} \in [0{,}15;\, 0{,}30]$. Na `CART_Sem_Poda`, folhas puras ($\hat{p} \in \{0, 1\}$) tornam o modelo completamente invariante ao limiar ($4.838$ em ambos).

**Sensibilidade à razão de custos (`outputs/metrics/cost_sensitivity.csv`):** variando $C_{\text{FN}}/C_{\text{FP}} \in \{2, 3, 5, 10\}$ ($\tau^* \in \{0{,}3333;\, 0{,}2500;\, 0{,}1667;\, 0{,}0909\}$), o ganho do ajuste de Bayes no `XGBoost` escala monotonicamente de $-6{,}00\%$ ($1.968 \to 1.850$ em $2:1$), $-15{,}51\%$ ($2.836 \to 2.396$ em $3:1$), $-26{,}40\%$ ($5:1$) até $-52{,}14\%$ ($8.912 \to 4.265$ em $10:1$). Em todos os cenários, os três modelos não lineares permanecem virtualmente empatados (ex.: em $10:1$, `MLP` $4.249$, `RF` $4.257$, `XGB` $4.265$) e superam com folga a `LogReg_L2` ($5.058$ em $10:1$).

## 5.3 Interpretabilidade Pós-Ajuste: MDI vs. MDA, Contraste Linear, PDPs Top-3 e Interações

A Figura 8 contrasta a importância interna por ganho (**MDI**) e a importância fora de amostra por permutação (**MDA**, $15$ repetições em $\mathbf{X}_{\text{test}}$, queda em `PR-AUC`) do `XGBoost` com os coeficientes padronizados $|\beta_j|$ da `LogReg_L2`.

![Interpretabilidade global do modelo campeão (`XGBoost`) em contraste com `LogReg_L2`: (a) MDI interno, (b) MDA por permutação no teste ($15$ repetições) e (c) magnitudes $|\beta_j|$ da `LogReg_L2`.](../outputs/figures/fig6_interpretabilidade_mdi_mda.png){ width=92% }

- **MDI vs. MDA sob colinearidade:** `PAY_0` lidera ambos os critérios com folga extrema ($\text{MDI} \approx 0{,}50$; $\text{MDA} \approx 0{,}20$). Porém, no MDI as variáveis colineares `PAY_0`--`PAY_6` monopolizam as seis primeiras posições, enquanto `BILL_AMT1` sequer aparece no Top 10 e `LIMIT_BAL` cai para $9^{\circ}$. No **MDA** fora de amostra, `BILL_AMT1` salta para **$2^{\circ}$ lugar** ($\Delta\text{PR-AUC} \approx 0{,}018$) e `LIMIT_BAL` para **$3^{\circ}$** ($\approx 0{,}012$), enquanto `PAY_4` e `PAY_5` saem do Top 10 e `PAY_2` cai para $7^{\circ}$. A razão é mecanística: em variáveis fortemente correlacionadas (`PAY_2`--`6`, $\rho_S \in [0{,}46;\,0{,}82]$), a permutação isolada de uma delas é compensada pelas demais no teste, derrubando seu MDA; já `BILL_AMT1` e `LIMIT_BAL` carregam sinal não redundante via interações de exposição de crédito.
- **Contraste com $|\beta_j|$ da `LogReg_L2`:** na `LogReg_L2`, a maior magnitude pertence à *dummy* `EDUCATION_4` ($|\beta| \approx 0{,}84$, apenas $468$ registros, sem padronização em escala binária $\{0, 1\}$), seguida por outros indicadores demográficos (`MARRIAGE_2`, `EDUCATION_3`, `SEX_2`) irrelevantes no MDA do `XGBoost`. Quanto ao coeficiente negativo atribuído a `BILL_AMT1` ($\beta < 0$, $|\beta| \approx 0{,}30$), ele reflete **dois efeitos simultâneos**: (i) **instabilidade de sinais em blocos fortemente colineares** (`BILL_AMT1`--`6` têm $\rho_S$ até $0{,}91$, onde pesos individuais oscilam em sinais opostos mantendo a soma estável) e (ii) a impossibilidade de um modelo aditivo inverter o efeito da fatura conforme o regime de atraso.

Para inspecionar a forma funcional aprendida pelo `XGBoost` sobre os **três atributos mais influentes segundo o MDA** (`PAY_0`, `BILL_AMT1` e `LIMIT_BAL`), a Figura 9 apresenta os *Partial Dependence Plots* (PDP) de Friedman sobrepostos às curvas *Individual Conditional Expectation* (ICE) em $n_{\text{sub}} = 500$ clientes de $\mathbf{X}_{\text{test}}$.

![Curvas PDP (laranja tracejada) e ICE (azul) do `XGBoost` no conjunto de teste ($n_{\text{sub}} = 500$) para os três atributos líderes no MDA: (a) `PAY_0`, (b) `BILL_AMT1` e (c) `LIMIT_BAL`.](../outputs/figures/fig7_pdp_top_features.png){ width=94% }

Os três painéis, combinados ao diagnóstico quantitativo de interações (\nolinkurl{outputs/metrics/interaction_diagnostics.json}), comprovam **tanto a não-linearidade univariada quanto interações multivariadas genuínas**:

1. **`PAY_0` (degrau de regime):** platô estável em $\approx 0{,}17$--$0{,}18$ para $\text{PAY\_0} \in \{-2, -1, 0\}$, leve alta em `PAY_0` $= 1$ ($\approx 0{,}23$) e salto abrupto para $\approx 0{,}57$ em `PAY_0` $= 2$, saturando em $0{,}54$--$0{,}57$ para $\text{PAY\_0} \ge 2$ (amplitude PDP $= 0{,}4034$).
2. **`BILL_AMT1` (interação com inversão completa de sinal):** o PDP médio aparenta ser quase plano (amplitude de apenas $0{,}0381$), mas o desvio-padrão das curvas ICE centradas (`c-ICE`) atinge $0{,}0835$ (mais que o dobro da amplitude do PDP!), revelando efeitos individuais opostos que se cancelam na média. Condicionando pelo regime de atraso, elevar `BILL_AMT1` do percentil $10\%$ ao $90\%$ **reduz** levemente o risco para clientes em dia (`PAY_0` $\le 0$: $0{,}1583 \to 0{,}1390$, $\Delta = -0{,}0192$), mas **dispara** o risco em **$+24{,}87$ pontos percentuais** para clientes em atraso (`PAY_0` $\ge 2$: $0{,}4383 \to 0{,}6869$, $\Delta = +0{,}2487$). Nenhum GLM aditivo (mesmo com *one-hot* ou *splines* univariados) consegue inverter o sinal de `BILL_AMT1` condicionalmente a `PAY_0`.
3. **`LIMIT_BAL` (decaimento côncavo condicionado ao atraso):** a proteção de limites mais altos é pronunciada para clientes em dia (`PAY_0` $\le 0$: $0{,}1829 \to 0{,}1004$, $\Delta = -0{,}0826$), mas **desaparece totalmente** quando há atraso severo (`PAY_0` $\ge 2$: $0{,}6792 \to 0{,}6786$, $\Delta = -0{,}0005$), confirmado pela dispersão `c-ICE` ($0{,}0573$).

## 5.4 Trade-offs Práticos: Desempenho, Explicabilidade Regulatória e Custo Computacional

A Tabela 10 reporta explicitamente o **dispositivo de execução (`CUDA` vs. `CPU`)**, o tempo de treino, a latência em lote ($6.000$ clientes) e a latência medida diretamente em **requisição única ($1$ cliente, média de $50$ chamadas)** — eliminando extrapolações indevidas do lote para inferência em tempo real.

\begin{table}[H]
\centering
\caption{Custo computacional e latência por dispositivo em $\mathbf{X}_{\text{dev}}$/$N_{\text{test}}=6.000$ e em requisição individual ($1$ cliente).}
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{llcccc}
\toprule
Modelo & Dispositivo & \texttt{F1} ($\tau=0{,}50$) [IC 95\%] & Treino (s) & Lote $6.000$ (ms) & $1$ Cliente (ms) \\
\midrule
\texttt{XGBoost} & CUDA (RTX 3050) & $0{,}4549$ $[0{,}4289;\, 0{,}4832]$ & $1{,}697$ & $9{,}25$ & $4{,}74$ \\
\texttt{RandomForest} & CPU & $0{,}4596$ $[0{,}4339;\, 0{,}4873]$ & $16{,}504$ & $82{,}11$ & $10{,}71$ \\
\texttt{MLP\_PyTorch} & CUDA (RTX 3050) & $0{,}4540$ $[0{,}4261;\, 0{,}4834]$ & $3{,}828$ & $5{,}14$ & $2{,}88$ \\
\texttt{CART\_Podada} & CPU & $\mathbf{0{,}4752}$ $[0{,}4484;\, 0{,}5051]$ & $\mathbf{0{,}189}$ & $4{,}66$ & $2{,}58$ \\
\texttt{LogReg\_L2} & CPU & $0{,}3616$ $[0{,}3337;\, 0{,}3910]$ & $0{,}558$ & $11{,}20$ & $3{,}06$ \\
\texttt{LogReg\_L1} & CPU & $0{,}3595$ $[0{,}3310;\, 0{,}3894]$ & $1{,}387$ & $\mathbf{4{,}34}$ & $2{,}59$ \\
\texttt{LinearSVC\_Calib.} & CPU & $0{,}3592$ $[0{,}3307;\, 0{,}3866]$ & $0{,}345$ & $7{,}16$ & $4{,}25$ \\
\texttt{CART\_Sem\_Poda} & CPU & $0{,}3908$ $[0{,}3675;\, 0{,}4134]$ & $0{,}342$ & $5{,}11$ & $\mathbf{2{,}57}$ \\
\bottomrule
\end{tabular}
\end{table}

Todos os modelos inferem um cliente em $2{,}6$--$10{,}7\text{ ms}$ (onde boa parte do tempo de `1 Cliente` reflete o *overhead* do `ColumnTransformer` do Pandas), viabilizando operação em tempo real e em lote; ressalta-se que `XGBoost` e `MLP_PyTorch` beneficiaram-se de aceleração CUDA frente à execução em CPU do `RandomForest`. No plano de governança e explicabilidade, a ablação da Tabela 5 revela um *trade-off* muito mais nuançado do que a comparação ingênua sugeriria: frente à `LogReg_L2` padrão ($4.173$), o `XGBoost` economiza $808$ unidades ($-19{,}36\%$); porém, frente à **`LogReg_L2 (PAY One-Hot + SignedLog1p)`** ($3.415$), a economia cai para $50$ unidades ($-1{,}46\%$). Além disso, MDA e PDP/ICE fornecem apenas interpretabilidade **global**, não atendendo por si sós à exigência regulatória de justificativa **individual** de recusa de crédito. Assim, em ambientes de altíssima exigência de transparência intrínseca, um GLM bem especificado em `PAY` *one-hot* + transformação logarítmica oferece alternativa competitiva; já quando se busca maximizar discriminação (`PR-AUC` $+0{,}0224$) e calibração nativa ($\text{ECE}_q = 0{,}0100$), o `XGBoost` justifica-se desde que acoplado a explicabilidade local (*TreeSHAP*).

# 6. Conclusão e Diagnóstico Crítico

## 6.1 Síntese dos Achados e Confronto com a Hipótese Prévia

Este estudo executou o ciclo completo de modelagem supervisionada sobre a base *UCI Credit Card Default* ($N = 30.000$, $d = 23$), aprovada no Gate de Sanidade (`ROC-AUC` $= 0{,}7272 \le 0{,}92$) e conduzida sem vazamento sob ambiente reprodutível em `uv`. Selecionado estritamente em validação cruzada (`CV PR-AUC` $= 0{,}5656$), o **`XGBoost`** ($M = 700$, $\eta = 0{,}005$, `max_depth` $= 7$, `subsample` $= 0{,}8$) obteve no teste intocado os melhores valores pontuais de `ROC-AUC` ($0{,}7788$), `Log-Loss` ($0{,}4303$), `Brier Score` ($0{,}1353$), $\text{ECE}_q$ ($0{,}0100$) e custo sob Risco de Bayes ($3.365$, economia de $-26{,}40\%$ frente a $\tau = 0{,}50$).

Confrontando rigorosamente os resultados com o registro prévio da Seção 2.3, a hipótese inicial foi **confirmada apenas parcialmente**, com acionamento do critério de falseamento parcial (b):

1. **O que se confirmou:** ambos os *ensembles* (`XGBoost` e `RandomForest`) superaram estatisticamente ($p \le 0{,}008$ no *bootstrap* pareado) os modelos lineares padrão e a `CART_Podada` em todas as métricas. As medições diretas comprovaram os mecanismos teóricos distintos: redução de variância em $119\times$ no `RandomForest` via descorrelacionamento ($\hat{\rho}$ reduzido de $0{,}5966$ para $0{,}5699$) e eliminação de viés com árvores rasas sob *shrinkage* conservador no `XGBoost`.
2. **O que foi refutado e o que aprendemos:** contrariamente à previsão de superioridade do Boosting sobre o Bagging, `XGBoost` e `RandomForest` **empataram estatisticamente** em todas as métricas no teste ($\Delta\text{PR-AUC} = -0{,}0007$, $p = 0{,}778$; $\Delta\text{Custo} = -43$, $p = 0{,}286$), com o `MLP_PyTorch` também no mesmo patamar (`Log-Loss` $\approx 0{,}430$--$0{,}433$). Aprendemos duas lições centrais: **(i)** o erro remanescente é dominado pelo **ruído irredutível** com os atributos observados (sendo `Log-Loss` $= 0{,}4303$ um limite superior para a incerteza intrínseca), razão pela qual reduzir ainda mais o viés funcional via Boosting não desloca o teto já alcançado pelo Bagging; e **(ii)** a ablação demonstrou que mais da metade do déficit inicial da Regressão Logística vinha da codificação ordinal de `PAY_x` e da escala monetária — embora as interações multivariadas genuínas (como a inversão de sinal de `BILL_AMT1` sob `PAY_0` $\ge 2$) preservem a vantagem final dos *ensembles*.

## 6.2 Limitações e Trabalhos Futuros

Cinco limitações estruturais delimitam o alcance prático deste estudo: **(1) janela temporal única** (abril--outubro de 2005 em Taiwan), sem validação *out-of-time* nem avaliação de *concept drift*; **(2) variáveis confundidoras omitidas** (renda, patrimônio, comprometimento externo em birôs), que impõem o limite superior de `Log-Loss` $\approx 0{,}430$; **(3) custos homogêneos** ($C_{\text{FN}} = 5, C_{\text{FP}} = 1$ uniformes), ignorando heterogeneidade de exposição ($\text{EAD}_i$) e severidade ($\text{LGD}_i$); **(4) dimensões éticas, legais e regulatórias**: a inclusão direta de atributos protegidos (`SEX`, `MARRIAGE`, `AGE`) em modelos de concessão de crédito acarreta riscos de discriminação algorítmica e inconformidade legal (e.g., LGPD e legislações de crédito justo), e a interpretabilidade adotada (MDI, MDA, PDP/ICE) é global, não substituindo justificativas individuais de recusa; e **(5) restrição do SVM ao *kernel* linear**, deixando a margem máxima não linear fora da grade principal.

Como trabalhos futuros concretos, propõe-se: **(i)** engenharia de razões financeiras ($\text{BILL\_AMT}_t/\text{LIMIT\_BAL}$, $\text{PAY\_AMT}_t/\text{BILL\_AMT}_{t+1}$) e avaliação de modelos aditivos generalizados com interações pareadas ($GA^2M$) frente ao `XGBoost`; **(ii)** decisão sensível ao custo por instância ($\tau_i^* = C_{\text{FP}, i}/(C_{\text{FP}, i} + \text{EAD}_i \cdot \text{LGD}_i)$); **(iii)** integração de *TreeSHAP* para explicações locais, restrições monotônicas e auditoria de *fairness* com exclusão de atributos protegidos; e **(iv)** replicação em coortes longitudinais com validação *out-of-time* e testes de *SVM-RBF* / pós-calibração isotônica.

\newpage

# Referências {.unnumbered}

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5--32.
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785--794.
- Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. *Annals of Statistics*, 29(5), 1189--1232.
- Goldstein, A., Kapelner, A., Bleich, J., & Pitkin, E. (2015). Peeking Inside the Black Box: Visualizing Statistical Learning With Plots of Individual Conditional Expectation. *Journal of Computational and Graphical Statistics*, 24(1), 44--65.
- Hofmann, H. (1994). Statlog (German Credit Data). *UCI Machine Learning Repository*. \url{https://doi.org/10.24432/C5NC77}.
- Niculescu-Mizil, A., & Caruana, R. (2005). Predicting Good Probabilities with Supervised Learning. *Proceedings of the 22nd International Conference on Machine Learning (ICML)*, 625--632.
- Paszke, A., Gross, S., Massa, F., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems (NeurIPS)*, 32.
- Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825--2830.
- Platt, J. C. (1999). Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. In *Advances in Large Margin Classifiers*, MIT Press, 61--74.
- Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473--2480.

**Declaração de Bibliotecas e Ferramentas de Assistência:** O código experimental foi desenvolvido em Python $3.12$ com as bibliotecas de código aberto `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `torch`, `matplotlib` e `seaborn`, gerenciadas via `uv`. Ferramentas de assistência baseadas em modelos de linguagem (LLMs) foram utilizadas como apoio na revisão de texto, estruturação modular de scripts e verificação da aderência à rubrica da disciplina, sendo todas as decisões metodológicas, execuções empíricas e interpretações verificadas pelos autores.

# Apêndice A — Reprodutibilidade com `uv` {.unnumbered}

Todo o código-fonte, a base de dados (`data/raw/UCI_Credit_Card.csv`), a especificação de dependências (`pyproject.toml`, `uv.lock`, `.python-version`) e as visualizações complementares (Figuras 8 a 13, incluindo estabilidade por *fold*, heatmaps de hiperparâmetros e fronteira de Pareto) encontram-se versionados em:

> `https://github.com/Allyshow-unicamp/projeto-final-aprendizado-supervisionado`

Para reproduzir integralmente todas as tabelas, testes estatísticos e figuras do relatório a partir da raiz do repositório:

```bash
# 1. Sincronizar ambiente determinístico (Python 3.12 via uv.lock)
uv sync

# 2. Executar o pipeline completo ponta a ponta (Fases 0 a 4, RANDOM_SEED = 42)
uv run python src/main.py
```

**Ambiente de referência da execução:** Python $3.12$, semente global `RANDOM_SEED = 42`, GPU NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA $13.2$) para `XGBoost` e `MLP_PyTorch` (com *fallback* automático para CPU caso não haja GPU disponível). Todos os artefatos numéricos utilizados nas Tabelas 2 a 10 são exportados automaticamente em `outputs/metrics/` (\nolinkurl{baseline_sanity.json}, \nolinkurl{cv_model_selection.csv}, \nolinkurl{rf_rho_analysis.csv}, \nolinkurl{bootstrap_variance_decomp.csv}, \nolinkurl{ablation_linear_encoding.csv}, \nolinkurl{test_results.csv}, \nolinkurl{paired_bootstrap.csv}, \nolinkurl{calibration_ece.csv}, \nolinkurl{bayes_decision.csv}, \nolinkurl{cost_sensitivity.csv} e \nolinkurl{interaction_diagnostics.json}) e os gráficos em `outputs/figures/` ($300\text{ dpi}$).
