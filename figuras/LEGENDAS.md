# Legendas das figuras suplementares

Salvo indicação em contrário, a fonte de todas as figuras é: **resultados
originais da pesquisa**. Figuras marcadas com ↔ correspondem a versões em
alta resolução de figuras do artigo (numeração da versão revisada); as
demais são exclusivas do repositório.

As análises SHAP constituem material complementar de interpretabilidade,
não descritas no artigo, disponibilizadas para aprofundamento do leitor.

## conceituais/ — figuras citadas no texto do artigo

| Arquivo | Legenda |
|---|---|
| [`figura_S1_random_forest.png`](conceituais/figura_S1_random_forest.png) | Figura S1. Funcionamento geral do algoritmo Random Forest. Fonte: elaboração própria (2026), adaptada de Khozeimeh et al. (2022). |
| [`figura_S2_gradient_boosting.png`](conceituais/figura_S2_gradient_boosting.png) | Figura S2. Estrutura conceitual do algoritmo Gradient Boosting [XGBoost]. Fonte: elaboração própria (2026). |

## exploratoria/ — análise exploratória dos dados

| Arquivo | Legenda |
|---|---|
| [`matriz_correlacao_variaveis.png`](exploratoria/matriz_correlacao_variaveis.png) | Matriz de correlação entre as variáveis |
| [`distribuicao_valor_parcelamento_p99.png`](exploratoria/distribuicao_valor_parcelamento_p99.png) | Distribuição do valor do parcelamento (até o percentil 99) |
| [`boxplot_valor_divida_parcelada.png`](exploratoria/boxplot_valor_divida_parcelada.png) | Boxplot do valor da dívida parcelada (eixo limitado ao percentil 99; ver nota de sigilo no README) |
| [`valor_parcelamento_por_situacao.png`](exploratoria/valor_parcelamento_por_situacao.png) | Valor do parcelamento por situação do parcelamento |
| [`distribuicao_acumulada_valor_parcelamento.png`](exploratoria/distribuicao_acumulada_valor_parcelamento.png) | Distribuição acumulada do valor do parcelamento |
| [`distribuicao_valor_parcelamento_faixa_operacional.png`](exploratoria/distribuicao_valor_parcelamento_faixa_operacional.png) | Distribuição do valor do parcelamento (faixa operacional) |

## modelos_com_variavel/ — modelos com a variável Quantidade de Parcelas

| Arquivo | Legenda |
|---|---|
| [`arvore_decisao_com_variavel.png`](modelos_com_variavel/arvore_decisao_com_variavel.png) | Árvore de decisão com a variável Quantidade de Parcelas ↔ Figura 3 do artigo |
| [`top15_importancia_arvore.png`](modelos_com_variavel/top15_importancia_arvore.png) | Top 15 variáveis mais importantes — Árvore de Decisão |
| [`top15_importancia_random_forest.png`](modelos_com_variavel/top15_importancia_random_forest.png) | Top 15 variáveis mais importantes — Random Forest |
| [`top15_importancia_xgboost.png`](modelos_com_variavel/top15_importancia_xgboost.png) | Top 15 variáveis mais importantes — XGBoost |
| [`matriz_confusao_treino_arvore.png`](modelos_com_variavel/matriz_confusao_treino_arvore.png) | Matriz de confusão — Árvore de Decisão (treino); apoia a verificação de sobreajuste da Tabela 4 do artigo |
| [`matriz_confusao_treino_random_forest.png`](modelos_com_variavel/matriz_confusao_treino_random_forest.png) | Matriz de confusão — Random Forest (treino); apoia a verificação de sobreajuste da Tabela 4 do artigo |
| [`matriz_confusao_treino_xgboost.png`](modelos_com_variavel/matriz_confusao_treino_xgboost.png) | Matriz de confusão — XGBoost (treino); apoia a verificação de sobreajuste da Tabela 4 do artigo |
| [`curva_precision_recall_3_modelos.png`](modelos_com_variavel/curva_precision_recall_3_modelos.png) | Comparação da curva Precision-Recall dos três modelos |
| [`matrizes_confusao_3_modelos.png`](modelos_com_variavel/matrizes_confusao_3_modelos.png) | Matrizes de confusão dos três modelos (teste) ↔ Figura 4 do artigo |
| [`curva_roc_3_modelos.png`](modelos_com_variavel/curva_roc_3_modelos.png) | Curva ROC — comparação dos três modelos ↔ Figura 5 do artigo |
| [`comparacao_metricas_3_modelos.png`](modelos_com_variavel/comparacao_metricas_3_modelos.png) | Comparação de métricas dos três modelos (sensibilidade, especificidade, precisão, F1, AUC) |

## modelos_sem_variavel/ — modelos sem a variável Quantidade de Parcelas

| Arquivo | Legenda |
|---|---|
| [`arvore_decisao_sem_variavel.png`](modelos_sem_variavel/arvore_decisao_sem_variavel.png) | Árvore de decisão sem a variável Quantidade de Parcelas ↔ Figura 6 do artigo |
| [`top15_importancia_arvore_sem_variavel.png`](modelos_sem_variavel/top15_importancia_arvore_sem_variavel.png) | Top 15 variáveis mais importantes — Árvore de Decisão, sem a variável |
| [`top15_importancia_random_forest_sem_variavel.png`](modelos_sem_variavel/top15_importancia_random_forest_sem_variavel.png) | Top 15 variáveis mais importantes — Random Forest, sem a variável |
| [`top15_importancia_xgboost_sem_variavel.png`](modelos_sem_variavel/top15_importancia_xgboost_sem_variavel.png) | Top 15 variáveis mais importantes — XGBoost, sem a variável |
| [`matriz_confusao_treino_arvore_sem_variavel.png`](modelos_sem_variavel/matriz_confusao_treino_arvore_sem_variavel.png) | Matriz de confusão — Árvore de Decisão (treino), sem a variável; apoia a Tabela 7 do artigo |
| [`matriz_confusao_treino_random_forest_sem_variavel.png`](modelos_sem_variavel/matriz_confusao_treino_random_forest_sem_variavel.png) | Matriz de confusão — Random Forest (treino), sem a variável; apoia a Tabela 7 do artigo |
| [`matriz_confusao_treino_xgboost_sem_variavel.png`](modelos_sem_variavel/matriz_confusao_treino_xgboost_sem_variavel.png) | Matriz de confusão — XGBoost (treino), sem a variável; apoia a Tabela 7 do artigo |
| [`curva_precision_recall_3_modelos_sem_variavel.png`](modelos_sem_variavel/curva_precision_recall_3_modelos_sem_variavel.png) | Comparação da curva Precision-Recall dos três modelos, sem a variável |
| [`matrizes_confusao_3_modelos_sem_variavel.png`](modelos_sem_variavel/matrizes_confusao_3_modelos_sem_variavel.png) | Matrizes de confusão dos três modelos (teste), sem a variável ↔ Figura 7 do artigo |
| [`curva_roc_3_modelos_sem_variavel.png`](modelos_sem_variavel/curva_roc_3_modelos_sem_variavel.png) | Curva ROC — comparação dos três modelos, sem a variável ↔ Figura 8 do artigo |
| [`comparacao_metricas_3_modelos_sem_variavel.png`](modelos_sem_variavel/comparacao_metricas_3_modelos_sem_variavel.png) | Comparação de métricas dos três modelos, sem a variável (sensibilidade, especificidade, precisão, F1, AUC) |

## shap/ — análises de interpretabilidade (exclusivas do repositório)

| Arquivo | Legenda |
|---|---|
| [`shap_importancia_global_comparacao_modelos.png`](shap/shap_importancia_global_comparacao_modelos.png) | Importância global das variáveis (SHAP) — comparação entre os três modelos |
| [`shap_distribuicao_valores_arvore.png`](shap/shap_distribuicao_valores_arvore.png) | Distribuição dos valores SHAP — Árvore de Decisão |
| [`shap_distribuicao_valores_random_forest.png`](shap/shap_distribuicao_valores_random_forest.png) | Distribuição dos valores SHAP — Random Forest |
| [`shap_distribuicao_valores_xgboost.png`](shap/shap_distribuicao_valores_xgboost.png) | Distribuição dos valores SHAP — XGBoost |
| [`shap_dependence_qtde_parcelas.png`](shap/shap_dependence_qtde_parcelas.png) | SHAP dependence plot — Quantidade de Parcelas |
| [`shap_dependence_qtde_parcelas_cor_divida_ativa.png`](shap/shap_dependence_qtde_parcelas_cor_divida_ativa.png) | SHAP dependence plot — Quantidade de Parcelas (cor: Dívida Ativa) |
| [`shap_importancia_global_comparacao_modelos_sem_variavel.png`](shap/shap_importancia_global_comparacao_modelos_sem_variavel.png) | Importância global das variáveis (SHAP) — comparação entre os três modelos, sem a variável Quantidade de Parcelas |
| [`shap_distribuicao_valores_arvore_sem_variavel.png`](shap/shap_distribuicao_valores_arvore_sem_variavel.png) | Distribuição dos valores SHAP — Árvore de Decisão, sem a variável |
| [`shap_distribuicao_valores_random_forest_sem_variavel.png`](shap/shap_distribuicao_valores_random_forest_sem_variavel.png) | Distribuição dos valores SHAP — Random Forest, sem a variável |
| [`shap_distribuicao_valores_xgboost_sem_variavel.png`](shap/shap_distribuicao_valores_xgboost_sem_variavel.png) | Distribuição dos valores SHAP — XGBoost, sem a variável |
| [`shap_dependence_divida_x_faturamento_sem_variavel.png`](shap/shap_dependence_divida_x_faturamento_sem_variavel.png) | SHAP dependence plot — Dívida × Faturamento, sem a variável |
| [`shap_dependence_divida_x_faturamento_cor_divida_ativa_sem_variavel.png`](shap/shap_dependence_divida_x_faturamento_cor_divida_ativa_sem_variavel.png) | SHAP dependence plot — Dívida × Faturamento (cor: Dívida Ativa), sem a variável |
