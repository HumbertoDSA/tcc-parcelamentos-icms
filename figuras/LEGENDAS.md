# Legendas das figuras suplementares

Salvo indicação em contrário, a fonte de todas as figuras é: **resultados
originais da pesquisa**. Figuras marcadas com ↔ correspondem a versões em
alta resolução de figuras do artigo (numeração da versão revisada); as
demais são exclusivas do repositório.

As análises SHAP constituem material complementar de interpretabilidade,
não descritas no artigo, disponibilizadas para aprofundamento do leitor.

## conceituais/ — figuras citadas no texto do artigo

|Arquivo|Legenda|
|-|-|
|`figura\\\_S1\\\_random\\\_forest.png`|Figura S1. Funcionamento geral do algoritmo Random Forest. Fonte: elaboração própria (2026), adaptada de Khozeimeh et al. (2022).|
|`figura\\\_S2\\\_gradient\\\_boosting.png`|Figura S2. Estrutura conceitual do algoritmo Gradient Boosting \[XGBoost]. Fonte: elaboração própria (2026).|

## exploratoria/ — análise exploratória dos dados

|Arquivo|Legenda|
|-|-|
|`matriz\\\_correlacao\\\_variaveis.png`|Matriz de correlação entre as variáveis|
|`distribuicao\\\_valor\\\_parcelamento\\\_p99.png`|Distribuição do valor do parcelamento (até o percentil 99)|
|`boxplot\\\_valor\\\_divida\\\_parcelada.png`|Boxplot do valor da dívida parcelada (eixo limitado ao percentil 99; ver nota de sigilo no README)|
|`valor\\\_parcelamento\\\_por\\\_situacao.png`|Valor do parcelamento por situação do parcelamento|
|`distribuicao\\\_acumulada\\\_valor\\\_parcelamento.png`|Distribuição acumulada do valor do parcelamento|
|`distribuicao\\\_valor\\\_parcelamento\\\_faixa\\\_operacional.png`|Distribuição do valor do parcelamento (faixa operacional)|

## modelos\_com\_variavel/ — modelos com a variável Quantidade de Parcelas

|Arquivo|Legenda|
|-|-|
|`arvore\\\_decisao\\\_com\\\_variavel.png`|Árvore de decisão com a variável Quantidade de Parcelas ↔ Figura 3 do artigo|
|`top15\\\_importancia\\\_arvore.png`|Top 15 variáveis mais importantes — Árvore de Decisão|
|`top15\\\_importancia\\\_random\\\_forest.png`|Top 15 variáveis mais importantes — Random Forest|
|`top15\\\_importancia\\\_xgboost.png`|Top 15 variáveis mais importantes — XGBoost|
|`matriz\\\_confusao\\\_treino\\\_arvore.png`|Matriz de confusão — Árvore de Decisão (treino); apoia a verificação de sobreajuste da Tabela 4 do artigo|
|`matriz\\\_confusao\\\_treino\\\_random\\\_forest.png`|Matriz de confusão — Random Forest (treino); apoia a verificação de sobreajuste da Tabela 4 do artigo|
|`matriz\\\_confusao\\\_treino\\\_xgboost.png`|Matriz de confusão — XGBoost (treino); apoia a verificação de sobreajuste da Tabela 4 do artigo|
|`curva\\\_precision\\\_recall\\\_3\\\_modelos.png`|Comparação da curva Precision-Recall dos três modelos|
|`matrizes\\\_confusao\\\_3\\\_modelos.png`|Matrizes de confusão dos três modelos (teste) ↔ Figura 4 do artigo|
|`curva\\\_roc\\\_3\\\_modelos.png`|Curva ROC — comparação dos três modelos ↔ Figura 5 do artigo|
|`comparacao\\\_metricas\\\_3\\\_modelos.png`|Comparação de métricas dos três modelos (sensibilidade, especificidade, precisão, F1, AUC)|

## modelos\_sem\_variavel/ — modelos sem a variável Quantidade de Parcelas

|Arquivo|Legenda|
|-|-|
|`arvore\\\_decisao\\\_sem\\\_variavel.png`|Árvore de decisão sem a variável Quantidade de Parcelas ↔ Figura 6 do artigo|
|`top15\\\_importancia\\\_arvore\\\_sem\\\_variavel.png`|Top 15 variáveis mais importantes — Árvore de Decisão, sem a variável|
|`top15\\\_importancia\\\_random\\\_forest\\\_sem\\\_variavel.png`|Top 15 variáveis mais importantes — Random Forest, sem a variável|
|`top15\\\_importancia\\\_xgboost\\\_sem\\\_variavel.png`|Top 15 variáveis mais importantes — XGBoost, sem a variável|
|`matriz\\\_confusao\\\_treino\\\_arvore\\\_sem\\\_variavel.png`|Matriz de confusão — Árvore de Decisão (treino), sem a variável; apoia a Tabela 7 do artigo|
|`matriz\\\_confusao\\\_treino\\\_random\\\_forest\\\_sem\\\_variavel.png`|Matriz de confusão — Random Forest (treino), sem a variável; apoia a Tabela 7 do artigo|
|`matriz\\\_confusao\\\_treino\\\_xgboost\\\_sem\\\_variavel.png`|Matriz de confusão — XGBoost (treino), sem a variável; apoia a Tabela 7 do artigo|
|`curva\\\_precision\\\_recall\\\_3\\\_modelos\\\_sem\\\_variavel.png`|Comparação da curva Precision-Recall dos três modelos, sem a variável|
|`matrizes\\\_confusao\\\_3\\\_modelos\\\_sem\\\_variavel.png`|Matrizes de confusão dos três modelos (teste), sem a variável ↔ Figura 7 do artigo|
|`curva\\\_roc\\\_3\\\_modelos\\\_sem\\\_variavel.png`|Curva ROC — comparação dos três modelos, sem a variável ↔ Figura 8 do artigo|
|`comparacao\\\_metricas\\\_3\\\_modelos\\\_sem\\\_variavel.png`|Comparação de métricas dos três modelos, sem a variável (sensibilidade, especificidade, precisão, F1, AUC)|

## shap/ — análises de interpretabilidade (exclusivas do repositório)

|Arquivo|Legenda|
|-|-|
|`shap\\\_importancia\\\_global\\\_comparacao\\\_modelos.png`|Importância global das variáveis (SHAP) — comparação entre os três modelos|
|`shap\\\_distribuicao\\\_valores\\\_arvore.png`|Distribuição dos valores SHAP — Árvore de Decisão|
|`shap\\\_distribuicao\\\_valores\\\_random\\\_forest.png`|Distribuição dos valores SHAP — Random Forest|
|`shap\\\_distribuicao\\\_valores\\\_xgboost.png`|Distribuição dos valores SHAP — XGBoost|
|`shap\\\_dependence\\\_qtde\\\_parcelas.png`|SHAP dependence plot — Quantidade de Parcelas|
|`shap\\\_dependence\\\_qtde\\\_parcelas\\\_cor\\\_divida\\\_ativa.png`|SHAP dependence plot — Quantidade de Parcelas (cor: Dívida Ativa)|
|`shap\\\_importancia\\\_global\\\_comparacao\\\_modelos\\\_sem\\\_variavel.png`|Importância global das variáveis (SHAP) — comparação entre os três modelos, sem a variável Quantidade de Parcelas|
|`shap\\\_distribuicao\\\_valores\\\_arvore\\\_sem\\\_variavel.png`|Distribuição dos valores SHAP — Árvore de Decisão, sem a variável|
|`shap\\\_distribuicao\\\_valores\\\_random\\\_forest\\\_sem\\\_variavel.png`|Distribuição dos valores SHAP — Random Forest, sem a variável|
|`shap\\\_distribuicao\\\_valores\\\_xgboost\\\_sem\\\_variavel.png`|Distribuição dos valores SHAP — XGBoost, sem a variável|
|`shap\\\_dependence\\\_divida\\\_x\\\_faturamento\\\_sem\\\_variavel.png`|SHAP dependence plot — Dívida × Faturamento, sem a variável|
|`shap\\\_dependence\\\_divida\\\_x\\\_faturamento\\\_cor\\\_divida\\\_ativa\\\_sem\\\_variavel.png`|SHAP dependence plot — Dívida × Faturamento (cor: Dívida Ativa), sem a variável|



