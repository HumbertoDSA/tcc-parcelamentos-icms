# TCC MBA Data Science e Analytics USP/ESALQ - DSA242
# Título: Predição da inadimplência de parcelamentos de dívidas tributárias
# Autor: Humberto Pinheiro de Oliveira
# Orientador: Lauro Marques Vicari

#%% Instalação dos pacotes

#!pip install pandas
#!pip install numpy
#!pip install matplotlib
#!pip install scikit-learn
#!pip install xgboost

#%% Importação dos pacotes

import os
import pandas as pd
import numpy as np
import seaborn as sns
import shap

from matplotlib import pyplot as plt
from matplotlib import rcParams
from matplotlib.ticker import FuncFormatter
from sklearn import tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree 
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import precision_score
from sklearn.metrics import auc
from sklearn.metrics import f1_score
from sklearn.metrics import make_scorer
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split
from sklearn.tree import export_text
from xgboost import XGBClassifier

#%% Importação do banco de dados

dados = pd.read_csv('dataset_ICMS_Final_v2.txt', 
                    delimiter=";", 
                    encoding="latin1")

#%% Estatísticas descritivas das variáveis

dados.describe(include='all')

dados['Cancelado'].value_counts()

dados['Cancelado'].value_counts(normalize=True)

#%% Tratamento dos dados

# Corrigir valor da variável 'Divida_X_Faturamento'

dados['Divida_X_Faturamento'] = (
    dados['Divida_X_Faturamento']
    .str.replace(',', '.', regex=False)
    .astype(float)
)

# Corrigir valor da variável 'Valor_da_Divida_Parcelada'

dados['Valor_da_Divida_Parcelada'] = (
    dados['Valor_da_Divida_Parcelada']
    .str.replace(',', '.', regex=False)
    .astype(float)
)

#Transformação das variáveis explicativas qualitativas para o tipo 'object'
dados['Nmr_Parcelamento'] = dados['Nmr_Parcelamento'].astype('object')
dados['PARCELAMENTO'] = dados['PARCELAMENTO'].astype('object')

#Guardar a variável "PARCELAMENTO"
nr_parcelamento = dados['PARCELAMENTO']

# Remover a variável "Nmr_Parcelamento", "PARCELAMENTO", "Situacao_Cadastral_Nao_Cadastrado"
dados.drop(columns=['Nmr_Parcelamento', 'PARCELAMENTO', 'Situacao_Cadastral_Nao_Cadastrado', 'Qtde_De_Parcelas_Pagas'], inplace=True)

# Gera dummies das variáveis categóricas:

#Segmento_Economico
dados = pd.get_dummies(dados, 
                       columns=['Segmento_Economico'],
                       prefix='seg',
                       drop_first=True,
                       dtype='int')

dados.info()

dados.describe()

#%% ANÁLISES DE CORRELAÇÃO ENTRE AS VARIÁVEIS

# Distribuição da variável y
dados['Cancelado'].value_counts()


# Análise de correlação entre a variável y e demais variáveis:
dados_corr = pd.DataFrame(dados.corr(numeric_only=True)['Cancelado'].sort_values(ascending=False))

# calcular matriz de correlação apenas entre variáveis numéricas
corr_matrix = dados.corr(numeric_only=True)

corr_matrix

# Visualização no gráfico heatmap

plt.figure(figsize=(12,8))

sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Matriz de Correlação entre as Variáveis")
plt.show()

#%% Corte por percentil (exploratória)

p99 = dados['Valor_da_Divida_Parcelada'].quantile(0.99)

plt.figure()
plt.hist(
    dados[dados['Valor_da_Divida_Parcelada'] <= p99]['Valor_da_Divida_Parcelada'],
    bins='auto',
    density=True
)
plt.xlabel('Valor_da_Divida_Parcelada (até P99)')
plt.ylabel('Densidade')
plt.title('Distribuição do Valor do Parcelamento (até o percentil 99)')
plt.show()

#%% Descrição estatística da variável Valor_da_Divida_Parcelada

v = dados['Valor_da_Divida_Parcelada']

stats = {
    "mínimo": np.min(v),
    "p1": np.percentile(v,1),
    "p5": np.percentile(v,5),
    "p25": np.percentile(v,25),
    "mediana": np.median(v),
    "p75": np.percentile(v,75),
    "p95": np.percentile(v,95),
    "p99": np.percentile(v,99),
    "máximo": np.max(v),
    "média": np.mean(v),
    "desvio padrão": np.std(v)
}

df_stats_geral = pd.DataFrame.from_dict(stats, orient='index', columns=['geral'])

df_stats_geral = df_stats_geral.round(2)

df_stats_geral

# Descrição estatística por classe

def resumo_estatistico(v):
    return pd.Series({
        "mínimo": np.min(v),
        "p1": np.percentile(v,1),
        "p5": np.percentile(v,5),
        "p25": np.percentile(v,25),
        "mediana": np.median(v),
        "p75": np.percentile(v,75),
        "p95": np.percentile(v,95),
        "p99": np.percentile(v,99),
        "máximo": np.max(v),
        "média": np.mean(v),
        "desvio padrão": np.std(v)
    })

tabela_stats = dados.groupby('Cancelado')['Valor_da_Divida_Parcelada'].apply(resumo_estatistico)

tabela_stats.unstack()

df_stats = tabela_stats.unstack().round(2)
df_stats

# Transpor a tabela 'df_stats'
df_stats = df_stats.T

tabela_completa = pd.concat([df_stats_geral, df_stats], axis=1)

tabela_completa

tabela_completa.to_excel('estatisticas_valor_parcelamento.xlsx')

#%% Descrição estatística da variável Qtde_De_Parcelas

v = dados['Qtde_De_Parcelas']

stats = {
    "mínimo": np.min(v),
    "p1": np.percentile(v,1),
    "p5": np.percentile(v,5),
    "p25": np.percentile(v,25),
    "mediana": np.median(v),
    "p75": np.percentile(v,75),
    "p95": np.percentile(v,95),
    "p99": np.percentile(v,99),
    "máximo": np.max(v),
    "média": np.mean(v),
    "desvio padrão": np.std(v)
}

df_stats_geral = pd.DataFrame.from_dict(stats, orient='index', columns=['geral'])

df_stats_geral = df_stats_geral.round(2)

df_stats_geral

# Descrição estatística por classe

def resumo_estatistico(v):
    return pd.Series({
        "mínimo": np.min(v),
        "p1": np.percentile(v,1),
        "p5": np.percentile(v,5),
        "p25": np.percentile(v,25),
        "mediana": np.median(v),
        "p75": np.percentile(v,75),
        "p95": np.percentile(v,95),
        "p99": np.percentile(v,99),
        "máximo": np.max(v),
        "média": np.mean(v),
        "desvio padrão": np.std(v)
    })

tabela_stats = dados.groupby('Cancelado')['Qtde_De_Parcelas'].apply(resumo_estatistico)

tabela_stats.unstack()

df_stats = tabela_stats.unstack().round(2)
df_stats

# Transpor a tabela 'df_stats'
df_stats = df_stats.T

tabela_completa = pd.concat([df_stats_geral, df_stats], axis=1)

tabela_completa

tabela_completa.to_excel('estatisticas_Qtde_De_Parcelas.xlsx')

#%% Gráficos 

# ---------------- configurações gerais ----------------

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 100,
})

PASTA_SAIDA = os.path.join(os.getcwd(), "figuras", "exploratoria")
os.makedirs(PASTA_SAIDA, exist_ok=True)
NOTA_P99 = "Eixo limitado ao percentil 99; cauda superior caracterizada na Tabela S1."

p99 = dados["Valor_da_Divida_Parcelada"].quantile(0.99)
dados_p99 = dados[dados["Valor_da_Divida_Parcelada"] <= p99]


def fmt_mil(x, _):
    """Formata o eixo em R$ mil, padrão brasileiro (ex.: 1.500)."""
    return f"{x / 1000:,.0f}".replace(",", ".")


def salvar(nome):
    plt.figtext(0.99, 0.01, NOTA_P99, ha="right", fontsize=7.5,
                style="italic", color="#555555")
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    plt.savefig(f"{PASTA_SAIDA}/{nome}", dpi=300, bbox_inches="tight",
                facecolor="white")
    plt.show()

# %% Boxplot geral do valor da dívida parcelada (até o p99, sem outliers individuais)

plt.figure(figsize=(8, 4.5))
sns.boxplot(x=dados_p99["Valor_da_Divida_Parcelada"], showfliers=False,
            color="#7fa8d0")
plt.gca().xaxis.set_major_formatter(FuncFormatter(fmt_mil))
# Eixo autoajustado aos bigodes (1,5 x IQR): estatísticas agregadas, sem
# valores individuais; forçar o eixo até o p99 esmagaria a caixa na origem.
plt.xlabel("Valor da dívida parcelada (R$ mil)")
plt.title("Boxplot do valor da dívida parcelada")
salvar("boxplot_valor_divida_parcelada.png")

# %% Boxplot por situação do parcelamento (até o p99, sem outliers individuais)

plt.figure(figsize=(8, 5))
sns.boxplot(x="Cancelado", y="Valor_da_Divida_Parcelada", data=dados_p99,
            showfliers=False, hue="Cancelado", legend=False,
            palette=["#7fa8d0", "#e8a87c"])
plt.gca().yaxis.set_major_formatter(FuncFormatter(fmt_mil))
# Eixo autoajustado aos bigodes (ver comentário do boxplot geral)
plt.xticks([0, 1], ["Quitado (0)", "Cancelado (1)"])
plt.xlabel("Situação do parcelamento")
plt.ylabel("Valor da dívida parcelada (R$ mil)")
plt.title("Valor do parcelamento por situação do parcelamento")
salvar("valor_parcelamento_por_situacao.png")

# %% Distribuição acumulada (curva completa, eixo truncado no p99)
# A CDF é calculada sobre a base completa - a curva exibida é exata -
# mas o eixo para no p99: a fração restante (1%) fica fora da área visível
# e está caracterizada na Tabela S1. Nenhum valor individual é legível.

v = np.sort(dados["Valor_da_Divida_Parcelada"].to_numpy())
p = np.arange(1, len(v) + 1) / len(v)
plt.figure(figsize=(8, 4.5))
plt.plot(v, p, color="#1f4e79", lw=1.8)
plt.axhline(0.99, color="#b71c1c", lw=0.8, ls="--")
plt.text(p99 * 0.02, 0.955, "99% da carteira", fontsize=8.5, color="#b71c1c")
plt.gca().xaxis.set_major_formatter(FuncFormatter(fmt_mil))
plt.xlim(0, p99)
plt.ylim(0, 1.02)
plt.xlabel("Valor da dívida parcelada (R$ mil)")
plt.ylabel("Probabilidade acumulada")
plt.title("Distribuição acumulada do valor do parcelamento")
salvar("distribuicao_acumulada_valor_parcelamento.png")

# %% Histograma truncado (faixa operacional, até 200 mil)

limite = 200_000
subset = dados[dados["Valor_da_Divida_Parcelada"] <= limite]
plt.figure(figsize=(8, 4.5))
plt.hist(subset["Valor_da_Divida_Parcelada"], bins=40,
         color="#1f77b4", edgecolor="white", linewidth=0.3)
ax = plt.gca()
ax.xaxis.set_major_formatter(FuncFormatter(fmt_mil))
ax.set_xticks(np.arange(0, limite + 1, 25_000))
plt.xlabel("Valor do parcelamento (R$ mil, até 200 mil)")
plt.ylabel("Frequência")
plt.title("Distribuição do valor do parcelamento (faixa operacional)")
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/distribuicao_valor_parcelamento_faixa_operacional.png",
            dpi=300, bbox_inches="tight", facecolor="white")
plt.show()

#%% Separando as variáveis X e y

X = dados.drop(columns=['Cancelado'])

y = dados['Cancelado']

#%% Separando as amostras de treino e teste

# Serão selecionadas 70% das observações para treino e 30% para teste
X_train, X_test, y_train, y_test = train_test_split(X, y, 
                                                    test_size=0.3, 
                                                    random_state=42)

#%%######################### Árvore de Decisão ################################
###############################################################################

# Árvore baseline

tree_clf = DecisionTreeClassifier(max_depth=4, random_state=42)
tree_clf.fit(X_train, y_train)

tree_clf.classes_

#%% Plotando a árvore

plt.figure(figsize=(20,10), dpi=600)
plot_tree(tree_clf,
          feature_names=X.columns.tolist(),
          class_names=['Quitado','Cancelado'],
          proportion=False,
          filled=True,
          node_ids=True)
plt.show()

#%% Extraindo as regras da árvore diretamente do modelo

regras = export_text(tree_clf, feature_names=list(X.columns))
print(regras)

#%% Analisando os resultados dos splits

tree_split = pd.DataFrame(tree_clf.cost_complexity_pruning_path(X_train, y_train))
tree_split.sort_index(ascending=False, inplace=True)

print(tree_split)

#%% Importância das variáveis preditoras

tree_features = pd.DataFrame({'features':X.columns.tolist(),
                              'importance':tree_clf.feature_importances_})

print(tree_features)

#%% Obtendo os valores preditos pela árvore

# Predict na base de treinamento
tree_pred_train_class = tree_clf.predict(X_train)
tree_pred_train_prob = tree_clf.predict_proba(X_train)[:, 1]

# Predict na base de testes
tree_pred_test_class = tree_clf.predict(X_test)
tree_pred_test_prob = tree_clf.predict_proba(X_test)[:, 1]

#%% Matriz de confusão (base de treino)
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm = confusion_matrix(
    y_train,
    tree_pred_train_class,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm = cm.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='RdYlGn',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – Árvore de Decisão (Treino)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

acc_tree_train = accuracy_score(y_train, tree_pred_train_class)
sens_tree_train = recall_score(y_train, tree_pred_train_class, pos_label=1)
espec_tree_train = recall_score(y_train, tree_pred_train_class, pos_label=0)
prec_tree_train = precision_score(y_train, tree_pred_train_class)

print("Avaliação da Árvore (Base de Treino)")
print(f"Acurácia: {acc_tree_train:.1%}")
print(f"Sensibilidade: {sens_tree_train:.1%}")
print(f"Especificidade: {espec_tree_train:.1%}")
print(f"Precision: {prec_tree_train:.1%}")

#%% Matriz de confusão (base de teste)
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm_t = confusion_matrix(
    y_test,
    tree_pred_test_class,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm_t = cm_t.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm_t,
    annot=True,
    fmt='d',
    cmap='Blues', #'RdYlGn',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – Árvore de Decisão (Teste)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

acc_tree_test = accuracy_score(y_test, tree_pred_test_class)
sens_tree_test = recall_score(y_test, tree_pred_test_class, pos_label=1)
espec_tree_test = recall_score(y_test, tree_pred_test_class, pos_label=0)
prec_tree_test = precision_score(y_test, tree_pred_test_class)

print("Avaliação da Árvore (Base de Teste)")
print(f"Acurácia: {acc_tree_test:.1%}")
print(f"Sensibilidade: {sens_tree_test:.1%}")
print(f"Especificidade: {espec_tree_test:.1%}")
print(f"Precision: {prec_tree_test:.1%}")

#%% Curva ROC (base de teste)

# Parametrizando a função da curva ROC (real vs. previsto)
fpr_tree, tpr_tree, thresholds_tree = roc_curve(y_test, tree_pred_test_prob, pos_label=1)
roc_auc_tree = auc(fpr_tree, tpr_tree)

# Plotando a curva ROC
plt.figure(figsize=(15,10), dpi=600)
plt.plot(fpr_tree, tpr_tree, color='blue', linewidth=4)
plt.plot(fpr_tree, fpr_tree, color='gray', linestyle='dashed')
plt.title('AUC-ROC Árvore de Decisão: %g' % round(roc_auc_tree, 3), fontsize=22)
plt.xlabel('1 - Especificidade', fontsize=20)
plt.ylabel('Sensibilidade', fontsize=20)
plt.xticks(np.arange(0, 1.1, 0.2), fontsize=14)
plt.yticks(np.arange(0, 1.1, 0.2), fontsize=14)
plt.show()

#%% Curva ROC formatada conforme regas do TCC

# === Formatação global (fonte, cores) ===
rcParams['font.family']  = 'Arial'
rcParams['font.size']    = 11
rcParams['text.color']   = 'black'
rcParams['axes.labelcolor'] = 'black'
rcParams['xtick.color']  = 'black'
rcParams['ytick.color']  = 'black'

# Cálculo da curva ROC
fpr_tree, tpr_tree, thresholds_tree = roc_curve(y_test, tree_pred_test_prob)
roc_auc_tree = auc(fpr_tree, tpr_tree)

# === Figura ===
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

# Curva ROC
ax.plot(
    fpr_tree, tpr_tree, 
    color='blue', 
    linewidth=2.0, 
    label=f'AUC = {roc_auc_tree:.3f}'
)

# Linha do modelo aleatório
ax.plot(
    [0, 1], [0, 1], 
    color='gray', 
    linestyle='--', 
    linewidth=1.2,
    label='Aleatório'
)

# Rótulos dos eixos
ax.set_xlabel('1 - Especificidade')
ax.set_ylabel('Sensibilidade')

# === Estilo dos eixos (spines) ===
ax.spines['left'].set_linewidth(1.5)
ax.spines['left'].set_color('black')
ax.spines['bottom'].set_linewidth(1.5)
ax.spines['bottom'].set_color('black')

# Remover linhas superior e direita
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

print(classification_report(y_test, tree_pred_test_class))
print("AUC Teste:", roc_auc_score(y_test, tree_pred_test_prob))

#%% Otimização dos hiperparâmetros com GridSearchCV

param_grid = {
    "max_depth": [3,4,5,6],
    "min_samples_leaf": [50,100,300],
    "class_weight": [None, "balanced"]
}

tree = DecisionTreeClassifier(random_state=42)

#Aplicar validação cruzada

grid = GridSearchCV(
    estimator=tree,
    param_grid=param_grid,
    cv=5,
    scoring="recall",
    n_jobs=-1
)

grid.fit(X_train, y_train)

grid.best_params_

best_tree = grid.best_estimator_

y_pred = best_tree.predict(X_test)

#Importância das variáveis no melhor modelo

best_tree_features = pd.DataFrame({'features':X.columns.tolist(),
                              'importance':best_tree.feature_importances_})
best_tree_features

best_tree.classes_
#%% Plotando a árvore

plt.figure(figsize=(20,10), dpi=600)
plot_tree(best_tree,
          feature_names=X.columns.tolist(),
          class_names=['Quitado','Cancelado'],
          proportion=True,
          filled=True,
          rounded=True,
          node_ids=True)
plt.show()

#%% Plot da árvore para inserir TCC

plt.figure(figsize=(11.69, 8.27), dpi=300)

tree.plot_tree(
    best_tree,                    
    feature_names=X.columns,    
    class_names=['Quitado', 'Cancelado'],
    filled=True,
    rounded=True,
    fontsize=8,                  
    max_depth=2                  
)

plt.tight_layout()
plt.show()

#%% Avaliação no conjunto de treino

y_pred_tree_train = best_tree.predict(X_train)
y_proba_tree_train = best_tree.predict_proba(X_train)[:, 1]

acc_tree_train = accuracy_score(y_train, y_pred_tree_train)
sens_tree_train = recall_score(y_train, y_pred_tree_train, pos_label=1)
espec_tree_train = recall_score(y_train, y_pred_tree_train, pos_label=0)
prec_tree_train = precision_score(y_train, y_pred_tree_train)

print("Avaliação Árvore de Decisão (Base de Treino)")
print(f"Acurácia: {acc_tree_train:.1%}")
print(f"Sensibilidade: {sens_tree_train:.1%}")
print(f"Especificidade: {espec_tree_train:.1%}")
print(f"Precision: {prec_tree_train:.1%}")

print(classification_report(y_train, y_pred_tree_train))
print("AUC Treino:", roc_auc_score(y_train, y_proba_tree_train))

#%% Avaliação no conjunto de teste

y_pred_tree_test = best_tree.predict(X_test)
y_proba_tree_test = best_tree.predict_proba(X_test)[:, 1]

acc_tree_test = accuracy_score(y_test, y_pred_tree_test)
sens_tree_test = recall_score(y_test, y_pred_tree_test, pos_label=1)
espec_tree_test = recall_score(y_test, y_pred_tree_test, pos_label=0)
prec_tree_test = precision_score(y_test, y_pred_tree_test)

print("Avaliação Árvore de Decisão (Base de Teste)")
print(f"Acurácia: {acc_tree_test:.1%}")
print(f"Sensibilidade: {sens_tree_test:.1%}")
print(f"Especificidade: {espec_tree_test:.1%}")
print(f"Precision: {prec_tree_test:.1%}")

print(classification_report(y_test, y_pred_tree_test))
print("AUC Teste:", roc_auc_score(y_test, y_proba_tree_test))

#%% Analisando os resultados dos splits

tree_split = pd.DataFrame(best_tree.cost_complexity_pruning_path(X_train, y_train))
tree_split.sort_index(ascending=False, inplace=True)

print(tree_split)

#%% Importância das variáveis preditoras

importances_tree = best_tree.feature_importances_
indices_tree = np.argsort(importances_tree)[::-1]

feature_importance_tree = pd.DataFrame({
    'Variavel': X_train.columns,
    'Importancia': importances_tree
}).sort_values(by='Importancia', ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x='Importancia',
            y='Variavel',
            data=feature_importance_tree.head(15))

plt.title('Top 15 Variáveis Mais Importantes - Árvore')
plt.show()
#%% Obtendo os valores preditos pela árvore

# Predict na base de treinamento
tree_pred_train_class = best_tree.predict(X_train)
tree_pred_train_prob = best_tree.predict_proba(X_train)[:,1]

# Predict na base de testes
tree_pred_test_class = best_tree.predict(X_test)
tree_pred_test_prob = best_tree.predict_proba(X_test)[:,1]

#%% Extraindo as regras da árvore diretamente do modelo

regras = export_text(best_tree, feature_names=list(X.columns))
print(regras)

#%% Matriz de confusão (base de treino)
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm = confusion_matrix(
    y_train,
    tree_pred_train_class,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm = cm.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='RdYlGn',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – Árvore de Decisão (Treino)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

acc_tree_train = accuracy_score(y_train, tree_pred_train_class)
sens_tree_train = recall_score(y_train, tree_pred_train_class, pos_label=1)
espec_tree_train = recall_score(y_train, tree_pred_train_class, pos_label=0)
prec_tree_train = precision_score(y_train, tree_pred_train_class)

print("Avaliação da Árvore (Base de Treino)")
print(f"Acurácia: {acc_tree_train:.1%}")
print(f"Sensibilidade: {sens_tree_train:.1%}")
print(f"Especificidade: {espec_tree_train:.1%}")
print(f"Precision: {prec_tree_train:.1%}")

#%% Matriz de confusão (base de teste)
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm_t = confusion_matrix(
    y_test,
    tree_pred_test_class,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm_t = cm_t.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm_t,
    annot=True,
    fmt='d',
    cmap='Blues', #'RdYlGn',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – Árvore de Decisão (Teste)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

acc_tree_test = accuracy_score(y_test, tree_pred_test_class)
sens_tree_test = recall_score(y_test, tree_pred_test_class, pos_label=1)
espec_tree_test = recall_score(y_test, tree_pred_test_class, pos_label=0)
prec_tree_test = precision_score(y_test, tree_pred_test_class)

print("Avaliação da Árvore (Base de Teste)")
print(f"Acurácia: {acc_tree_test:.1%}")
print(f"Sensibilidade: {sens_tree_test:.1%}")
print(f"Especificidade: {espec_tree_test:.1%}")
print(f"Precision: {prec_tree_test:.1%}")

#%% Curva ROC (base de teste)

# Parametrizando a função da curva ROC (real vs. previsto)
fpr_tree, tpr_tree, thresholds_tree = roc_curve(y_test, tree_pred_test_prob, pos_label=1)
roc_auc_tree = auc(fpr_tree, tpr_tree)

# Plotando a curva ROC
plt.figure(figsize=(15,10), dpi=600)
plt.plot(fpr_tree, tpr_tree, color='blue', linewidth=4)
plt.plot(fpr_tree, fpr_tree, color='gray', linestyle='dashed')
plt.title('AUC-ROC Árvore de Decisão: %g' % round(roc_auc_tree, 3), fontsize=22)
plt.xlabel('1 - Especificidade', fontsize=20)
plt.ylabel('Sensibilidade', fontsize=20)
plt.xticks(np.arange(0, 1.1, 0.2), fontsize=14)
plt.yticks(np.arange(0, 1.1, 0.2), fontsize=14)
plt.show()

#%% Curva ROC formatada conforme regas do TCC

# === Formatação global (fonte, cores) ===
rcParams['font.family']  = 'Arial'
rcParams['font.size']    = 11
rcParams['text.color']   = 'black'
rcParams['axes.labelcolor'] = 'black'
rcParams['xtick.color']  = 'black'
rcParams['ytick.color']  = 'black'

# Cálculo da curva ROC
fpr_tree, tpr_tree, thresholds_tree = roc_curve(y_test, tree_pred_test_prob)
roc_auc_tree = auc(fpr_tree, tpr_tree)

# === Figura ===
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

# Curva ROC
ax.plot(
    fpr_tree, tpr_tree, 
    color='blue', 
    linewidth=2.0, 
    label=f'AUC = {roc_auc_tree:.3f}'
)

# Linha do modelo aleatório
ax.plot(
    [0, 1], [0, 1], 
    color='gray', 
    linestyle='--', 
    linewidth=1.2,
    label='Aleatório'
)

# Rótulos dos eixos
ax.set_xlabel('1 - Especificidade')
ax.set_ylabel('Sensibilidade')

# === Estilo dos eixos (spines) ===
ax.spines['left'].set_linewidth(1.5)
ax.spines['left'].set_color('black')
ax.spines['bottom'].set_linewidth(1.5)
ax.spines['bottom'].set_color('black')

# Remover linhas superior e direita
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

print(classification_report(y_test, tree_pred_test_class))
print("AUC Teste:", roc_auc_score(y_test, tree_pred_test_prob))

#%%######################### Random Forest ####################################
###############################################################################
#%% Estimando o modelo Random Forest

rf_clf = RandomForestClassifier(n_estimators=300,
                                max_depth=6,
                                min_samples_split=50,
                                min_samples_leaf=50,
                                max_features='sqrt',
                                bootstrap=True,
                                oob_score=True,
                                n_jobs=-1,
                                random_state=42
                                )

rf_clf.fit(X_train, y_train)

## Hiperparâmetros:

# n_estimators = 300
# 300 estabiliza a variância.
# Com 58 mil registros, custo computacional é aceitável.
# A partir de 300, ganhos são marginais.
# - Equilíbrio entre estabilidade e eficiência - 

# max_depth = 6
# Árvores individuais podem ser um pouco mais profundas.
# RF controla overfitting via bagging.
# Permite capturar interações que a árvore depth=4 não capturou.
# - Leve aumento de complexidade, mas controlado. -

# min_samples_split = 50 e min_samples_leaf = 20
# Impedem árvores muito fragmentadas.
# Reduzem ruído.
# Mantêm estabilidade das regras.
# Em dataset grande, esses valores são conservadores e seguros.

# max_features = 'sqrt'
# Padrão clássico do Random Forest:
# Introduz aleatoriedade entre árvores.
# Reduz correlação entre elas.
# Melhora generalização.

# bootstrap = True
# Bagging padrão.
# Fundamental para RF.

# oob_score = True
# Permite estimar erro.
# Fornece estimativa adicional além do k-fold.

# n_jobs = -1
# Usa todos os núcleos.
# Apenas eficiência.

#%% Obtendo os valores preditos pela RF

# Predict na base de treinamento
rf_pred_train_class = rf_clf.predict(X_train)
rf_pred_train_prob = rf_clf.predict_proba(X_train)

# Predict na base de testes
rf_pred_test_class = rf_clf.predict(X_test)
rf_pred_test_prob = rf_clf.predict_proba(X_test)

#%% Matriz de confusão (base de treino)
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm_rf_tr = confusion_matrix(
    y_train,
    rf_pred_train_class,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm_rf_tr = cm_rf_tr.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm_rf_tr,
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – Random Forest (Treino)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

acc_rf_train = accuracy_score(y_train, rf_pred_train_class)
sens_rf_train = recall_score(y_train, rf_pred_train_class, pos_label=1)
espec_rf_train = recall_score(y_train, rf_pred_train_class, pos_label=0)
prec_rf_train = precision_score(y_train, rf_pred_train_class)

print("Avaliação da RF (Base de Treino)")
print(f"Acurácia: {acc_rf_train:.1%}")
print(f"Sensibilidade: {sens_rf_train:.1%}")
print(f"Especificidade: {espec_rf_train:.1%}")
print(f"Precision: {prec_rf_train:.1%}")

#%% Matriz de confusão (base de teste)
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm_rf_te = confusion_matrix(
    y_test,
    rf_pred_test_class,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm_rf_te = cm_rf_te.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm_rf_te,
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – Random Forest (Teste)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

acc_rf_test = accuracy_score(y_test, rf_pred_test_class)
sens_rf_test = recall_score(y_test, rf_pred_test_class, pos_label=1)
espec_rf_test = recall_score(y_test, rf_pred_test_class, pos_label=0)
prec_rf_test = precision_score(y_test, rf_pred_test_class)

print("Avaliação da RF (Base de Teste)")
print(f"Acurácia: {acc_rf_test:.1%}")
print(f"Sensibilidade: {sens_rf_test:.1%}")
print(f"Especificidade: {espec_rf_test:.1%}")
print(f"Precision: {prec_rf_test:.1%}")

#%% Grid Search

# Definição da validação cruzada

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Métricas de avaliação

scoring = {
    'recall_cancelado': make_scorer(recall_score, pos_label=1),
    'recall_quitado': make_scorer(recall_score, pos_label=0),
    'precision_cancelado': make_scorer(precision_score, pos_label=1),
    'precision_quitado': make_scorer(precision_score, pos_label=0),
    'roc_auc': 'roc_auc',
    'accuracy': 'accuracy'
}

# Grid enxuto

param_grid = {
    'n_estimators': [300],
    'max_depth': [6, 8, 10],
    'min_samples_leaf': [5, 10, 20],
    'max_features': ['sqrt', 0.5]
}

# Definição do modelo base

rf = RandomForestClassifier(
    bootstrap=True,
    oob_score=True,
    n_jobs=-1,
    random_state=42
)

# GridSearchCV completo

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    scoring=scoring,
    refit='recall_cancelado',
    cv=cv,
    n_jobs=-1,
    verbose=2,
    return_train_score=False
)

# Executar o Grid

grid_search.fit(X_train, y_train)

# Melhor modelo encontrado

print("Melhores parâmetros encontrados:")
print(grid_search.best_params_)

print("\nMelhor recall (não quitado) médio na CV:")
print(grid_search.best_score_)


# Tabela completa de resultados

results_df = pd.DataFrame(grid_search.cv_results_)

cols_importantes = [
    'params',
    'mean_test_recall_cancelado',
    'mean_test_precision_cancelado',
    'mean_test_roc_auc',
    'mean_test_accuracy'
]

results_df = results_df[cols_importantes].sort_values(
    by='mean_test_recall_cancelado',
    ascending=False
)

results_df.head(10)

#%% Avaliação no conjunto de treino

best_rf = grid_search.best_estimator_

y_pred_rf_train = best_rf.predict(X_train)
y_proba_rf_train = best_rf.predict_proba(X_train)[:, 1]

acc_rf_train = accuracy_score(y_train, y_pred_rf_train)
sens_rf_train = recall_score(y_train, y_pred_rf_train, pos_label=1)
espec_rf_train = recall_score(y_train, y_pred_rf_train, pos_label=0)
prec_rf_train = precision_score(y_train, y_pred_rf_train)

print("Avaliação da RF (Base de Treino)")
print(f"Acurácia: {acc_rf_train:.1%}")
print(f"Sensibilidade: {sens_rf_train:.1%}")
print(f"Especificidade: {espec_rf_train:.1%}")
print(f"Precision: {prec_rf_train:.1%}")

print(classification_report(y_train, y_pred_rf_train))
print("AUC Treino:", roc_auc_score(y_train, y_proba_rf_train))

#%% Avaliação no conjunto de teste

y_pred_rf_test = best_rf.predict(X_test)
y_proba_rf_test = best_rf.predict_proba(X_test)[:, 1]

acc_rf_test = accuracy_score(y_test, y_pred_rf_test)
sens_rf_test = recall_score(y_test, y_pred_rf_test, pos_label=1)
espec_rf_test = recall_score(y_test, y_pred_rf_test, pos_label=0)
prec_rf_test = precision_score(y_test, y_pred_rf_test)

print("Avaliação da RF (Base de Teste)")
print(f"Acurácia: {acc_rf_test:.1%}")
print(f"Sensibilidade: {sens_rf_test:.1%}")
print(f"Especificidade: {espec_rf_test:.1%}")
print(f"Precision: {prec_rf_test:.1%}")

print(classification_report(y_test, y_pred_rf_test))
print("AUC Teste:", roc_auc_score(y_test, y_proba_rf_test))

#%% 1. Avaliação completa do Random Forest

tree_baseline = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)

# Matriz de Confusão (RF)

# Previsões
y_pred_rf = best_rf.predict(X_test)


# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm_rf_te = confusion_matrix(
    y_test,
    y_pred_rf,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm_rf_te = cm_rf_te.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm_rf_te,
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – Random Forest (Teste)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

#Importância das Variáveis

importances = best_rf.feature_importances_

indices = np.argsort(importances)[::-1]

feature_importance_df = pd.DataFrame({
    'Variavel': X_train.columns,
    'Importancia': importances
}).sort_values(by='Importancia', ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x='Importancia',
            y='Variavel',
            data=feature_importance_df.head(15))

plt.title('Top 15 Variáveis Mais Importantes - RF')
plt.show()


#Curva ROC (RF)

y_proba_rf = best_rf.predict_proba(X_test)[:,1]

fpr_rf, tpr_rf, _ = roc_curve(y_test, y_proba_rf)
auc_rf = roc_auc_score(y_test, y_proba_rf)

plt.figure(figsize=(6,6))
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {auc_rf:.3f})')
plt.plot([0,1],[0,1],'--')
plt.xlabel('FPR')
plt.ylabel('TPR')
plt.title('Curva ROC - Random Forest')
plt.legend()
plt.show()

feature_importance_df

# Curva Precision-Recall (RF)

precision_rf, recall_rf, _ = precision_recall_curve(y_test, y_proba_rf)
ap_rf = average_precision_score(y_test, y_proba_rf)

plt.figure(figsize=(6,6))
plt.plot(recall_rf, precision_rf, label=f'RF (AP = {ap_rf:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Curva Precision-Recall - Random Forest')
plt.legend()
plt.show()

#%%######################### XGBoost ##########################################
###############################################################################
#%% Estimando o modelo XGBoost

# Configuração inicial (baseline XGB)

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0,
    min_child_weight=1,
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)

xgb_model.fit(X_train, y_train)

#%% Obtendo os valores preditos XGBoost

# Predict na base de treinamento
y_pred_xgb_train_class = xgb_model.predict(X_train)
y_pred_xgb_train_prob = xgb_model.predict_proba(X_train)[:,1]

# Predict na base de testes
y_pred_xgb_test_class = xgb_model.predict(X_test)
y_pred_xgb_test_prob = xgb_model.predict_proba(X_test)[:,1]

#%% Matriz de confusão (base de treino)
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm = confusion_matrix(
    y_train,
    y_pred_xgb_train_class,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm = cm.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='RdYlGn',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – XGBoost (Treino)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

acc_xgb_train = accuracy_score(y_train, y_pred_xgb_train_class)
sens_xgb_train = recall_score(y_train, y_pred_xgb_train_class, pos_label=1)
espec_xgb_train = recall_score(y_train, y_pred_xgb_train_class, pos_label=0)
prec_xgb_train = precision_score(y_train, y_pred_xgb_train_class)

print("Avaliação do XGB (Base de Treino)")
print(f"Acurácia: {acc_xgb_train:.1%}")
print(f"Sensibilidade: {sens_xgb_train:.1%}")
print(f"Especificidade: {espec_xgb_train:.1%}")
print(f"Precision: {prec_xgb_train:.1%}")

#%% Matriz de confusão (base de teste)
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm_t = confusion_matrix(
    y_test,
    y_pred_xgb_test_class,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm_t = cm_t.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm_t,
    annot=True,
    fmt='d',
    cmap='Blues', #'RdYlGn',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – XGBoost (Teste)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

acc_xgb_test = accuracy_score(y_test, y_pred_xgb_test_class)
sens_xgb_test = recall_score(y_test, y_pred_xgb_test_class, pos_label=1)
espec_xgb_test = recall_score(y_test, y_pred_xgb_test_class, pos_label=0)
prec_xgb_test = precision_score(y_test, y_pred_xgb_test_class)

print("Avaliação do XGB (Base de Teste)")
print(f"Acurácia: {acc_xgb_test:.1%}")
print(f"Sensibilidade: {sens_xgb_test:.1%}")
print(f"Especificidade: {espec_xgb_test:.1%}")
print(f"Precision: {prec_xgb_test:.1%}")

print(classification_report(y_test, y_pred_xgb_test_class))
print("AUC:", roc_auc_score(y_test, y_pred_xgb_test_prob))

#%% Grid Search estratégico para XGB

param_grid_xgb = {
    'max_depth': [3, 4, 6],
    'learning_rate': [0.03, 0.05, 0.1],
    'n_estimators': [200, 300],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

# GridSearchCV completo para XGB

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scoring = {
    'recall_cancelado': make_scorer(recall_score),
    'roc_auc': 'roc_auc',
    'accuracy': 'accuracy'
}

grid_xgb = GridSearchCV(
    estimator=XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    ),
    param_grid=param_grid_xgb,
    scoring=scoring,
    refit='recall_cancelado',
    cv=cv,
    verbose=2,
    n_jobs=-1
)

grid_xgb.fit(X_train, y_train)

# Avaliação final do melhor XGB

best_xgb = grid_xgb.best_estimator_

y_pred_xgb = best_xgb.predict(X_test)
y_proba_xgb = best_xgb.predict_proba(X_test)[:,1]

grid_xgb.best_params_

#%% Avaliação no conjunto de treino

y_pred_xgb_train = best_xgb.predict(X_train)
y_proba_xgb_train = best_xgb.predict_proba(X_train)[:, 1]

acc_xgb_train = accuracy_score(y_train, y_pred_xgb_train)
sens_xgb_train = recall_score(y_train, y_pred_xgb_train, pos_label=1)
espec_xgb_train = recall_score(y_train, y_pred_xgb_train, pos_label=0)
prec_xgb_train = precision_score(y_train, y_pred_xgb_train)

print("Avaliação XGBoot (Base de Treino)")
print(f"Acurácia: {acc_xgb_train:.1%}")
print(f"Sensibilidade: {sens_xgb_train:.1%}")
print(f"Especificidade: {espec_xgb_train:.1%}")
print(f"Precision: {prec_xgb_train:.1%}")

print(classification_report(y_train, y_pred_xgb_train))
print("AUC Treino:", roc_auc_score(y_train, y_proba_xgb_train))

#%% Avaliação no conjunto de teste

y_pred_xgb_test = best_xgb.predict(X_test)
y_proba_xgb_test = best_xgb.predict_proba(X_test)[:, 1]

acc_xgb_test = accuracy_score(y_test, y_pred_xgb_test)
sens_xgb_test = recall_score(y_test, y_pred_xgb_test, pos_label=1)
espec_xgb_test = recall_score(y_test, y_pred_xgb_test, pos_label=0)
prec_xgb_test = precision_score(y_test, y_pred_xgb_test)

print("Avaliação XGBoost (Base de Teste)")
print(f"Acurácia: {acc_xgb_test:.1%}")
print(f"Sensibilidade: {sens_xgb_test:.1%}")
print(f"Especificidade: {espec_xgb_test:.1%}")
print(f"Precision: {prec_xgb_test:.1%}")

print(classification_report(y_test, y_pred_xgb_test))
print("AUC Teste:", roc_auc_score(y_test, y_proba_xgb_test))

#%% Métricas
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm_xgb_te = confusion_matrix(
    y_test,
    y_pred_xgb,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm_xgb_te = cm_xgb_te.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm_xgb_te,
    annot=True,
    fmt='d',
    cmap='Oranges',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – XGBoost (Teste)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

print(classification_report(y_test, y_pred_xgb))
print("AUC:", roc_auc_score(y_test, y_proba_xgb))

#Importância das Variáveis

importances_xgb = best_xgb.feature_importances_
indices_xgb = np.argsort(importances_xgb)[::-1]

feature_importance_xgb = pd.DataFrame({
    'Variavel': X_train.columns,
    'Importancia': importances_xgb
}).sort_values(by='Importancia', ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x='Importancia',
            y='Variavel',
            data=feature_importance_xgb.head(15))

plt.title('Top 15 Variáveis Mais Importantes - XGB')
plt.show()

feature_importance_xgb

# Curva Precision-Recall (XGBoost)

precision_xgb, recall_xgb, _ = precision_recall_curve(y_test, y_proba_xgb)
ap_xgb = average_precision_score(y_test, y_proba_xgb)

plt.figure(figsize=(6,6))
plt.plot(recall_xgb, precision_xgb, label=f'XGB (AP = {ap_xgb:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Curva Precision-Recall - XGBoost')
plt.legend()
plt.show()

#%%Importância das variáveis com SHAP para os três modelos
#%% SHAP - Comparação entre os três modelos

modelos = {
    'Árvore de Decisão': best_tree,
    'Random Forest': best_rf,
    'XGBoost': best_xgb
}

# Dicionário para armazenar os valores SHAP de cada modelo
shap_values_dict = {}
explainers_dict = {}

for nome, modelo in modelos.items():
    explainer = shap.TreeExplainer(modelo)
    shap_values = explainer.shap_values(X_test)

    # Trata o caso de retorno em lista (classificação binária em versões mais antigas do SHAP)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    # Trata o caso de retorno 3D (versões mais recentes do SHAP)
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    shap_values_dict[nome] = shap_values
    explainers_dict[nome] = explainer

print('Valores SHAP calculados para os três modelos.')

#%% SHAP - Gráfico de Importância Global Comparativo (barras lado a lado)
fig, axes = plt.subplots(1, 3, figsize=(20, 7), sharey=False)

for ax, (nome, shap_values) in zip(axes, shap_values_dict.items()):
    importancia_media = np.abs(shap_values).mean(axis=0)
    df_importancia = pd.DataFrame({
        'Variavel': X_test.columns,
        'Importancia': importancia_media
    }).sort_values(by='Importancia', ascending=True).tail(15)

    ax.barh(df_importancia['Variavel'], df_importancia['Importancia'], color='steelblue')
    ax.set_title(nome)
    ax.set_xlabel('Média |SHAP value|')

plt.suptitle('Importância Global das Variáveis (SHAP) - Comparação entre Modelos', fontsize=14)
plt.tight_layout()
plt.show()

#%% SHAP - Beeswarm (dispersão) individual para cada modelo
for nome, shap_values in shap_values_dict.items():
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.title(f'Distribuição dos Valores SHAP - {nome}')
    plt.tight_layout()
    plt.show()

#%% SHAP - Dependence Plot da variável mais importante (comparação entre modelos)
# Usa a variável mais importante segundo o primeiro modelo (Árvore) como referência
top_feature = pd.DataFrame({
    'Variavel': X_test.columns,
    'Importancia': np.abs(list(shap_values_dict.values())[0]).mean(axis=0)
}).sort_values(by='Importancia', ascending=False).iloc[0]['Variavel']

fig, axes = plt.subplots(1, 3, figsize=(20, 6))

for ax, (nome, shap_values) in zip(axes, shap_values_dict.items()):
    shap.dependence_plot(top_feature, shap_values, X_test, ax=ax, show=False)
    ax.set_title(nome)

plt.suptitle(f'SHAP Dependence Plot - {top_feature}', fontsize=14)
plt.tight_layout()
plt.show()

#%% SHAP - Dependence Plot da variável mais importante (comparação entre modelos) - Variável de interação fixada manualmente
# Usa a variável mais importante segundo o primeiro modelo (Árvore) como referência
top_feature = pd.DataFrame({
    'Variavel': X_test.columns,
    'Importancia': np.abs(list(shap_values_dict.values())[0]).mean(axis=0)
}).sort_values(by='Importancia', ascending=False).iloc[0]['Variavel']

# Variável de interação fixada manualmente para permitir comparação justa entre os modelos
# (evita que o SHAP escolha automaticamente uma variável de interação diferente em cada modelo)
interacao_fixa = 'Divida_Ativa'

fig, axes = plt.subplots(1, 3, figsize=(20, 6))

for ax, (nome, shap_values) in zip(axes, shap_values_dict.items()):
    shap.dependence_plot(
        top_feature,
        shap_values,
        X_test,
        interaction_index=interacao_fixa,
        ax=ax,
        show=False
    )
    ax.set_title(nome)

plt.suptitle(f'SHAP Dependence Plot - {top_feature} (cor: {interacao_fixa})', fontsize=14)
plt.tight_layout()
plt.show()

#%% Comparação Visual Completa Árvore vs RF vs XGBoost

#Curva ROC Comparativa

# Probabilidades da árvore
y_proba_tree = best_tree.predict_proba(X_test)[:,1]

fpr_tree, tpr_tree, _ = roc_curve(y_test, y_proba_tree)
auc_tree = roc_auc_score(y_test, y_proba_tree)

# Probabilidades do XGBoost
y_proba_xgb = best_xgb.predict_proba(X_test)[:,1]

fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_proba_xgb)
auc_xgb = roc_auc_score(y_test, y_proba_xgb)

# Curva Precision-Recall Comparativa

precision_tree, recall_tree, _ = precision_recall_curve(y_test, y_proba_tree)
ap_tree = average_precision_score(y_test, y_proba_tree)

plt.figure(figsize=(7,7))
plt.plot(recall_tree, precision_tree, label=f'Árvore (AP = {ap_tree:.3f})')
plt.plot(recall_rf, precision_rf, label=f'Random Forest (AP = {ap_rf:.3f})')
plt.plot(recall_xgb, precision_xgb, label=f'XGBoost (AP = {ap_xgb:.3f})')

plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Comparação Curva Precision-Recall')
plt.legend()
plt.show()

# Tabela Comparativa Final

comparison = pd.DataFrame({
    'Modelo': ['Árvore', 'Random Forest', 'XGBoost'],
    'Accuracy': [
        accuracy_score(y_test, tree_baseline.predict(X_test)),
        accuracy_score(y_test, y_pred_rf),
        accuracy_score(y_test, y_pred_xgb)
    ],
    
    'Recall_Cancelado': [
        recall_score(y_test, tree_baseline.predict(X_test), pos_label=1),
        recall_score(y_test, y_pred_rf, pos_label=1),
        recall_score(y_test, y_pred_xgb, pos_label=1)
    ],
    'Precision_Cancelado': [
        precision_score(y_test, tree_baseline.predict(X_test), pos_label=1),
        precision_score(y_test, y_pred_rf, pos_label=1),
        precision_score(y_test, y_pred_xgb, pos_label=1)
    ],
    'AUC': [auc_tree, auc_rf, auc_xgb]
})

comparison

#%% COMPARAÇÕES DOS MODELOS - mc em uma única imagem

def cm_padrao(y_true, y_pred):
    """
    Retorna matriz no padrão:
    linhas = Predito
    colunas = Real
    ordem = [1 (Cancelado), 0 (Quitado)]
    """
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[1, 0]
    )
    return cm.T

# Predicts
y_pred_tree = best_tree.predict(X_test)
y_pred_rf = best_rf.predict(X_test)
y_pred_xgb = best_xgb.predict(X_test)

# Gerando as matrizes novamente

cm_tree = cm_padrao(y_test, y_pred_tree)
cm_rf   = cm_padrao(y_test, y_pred_rf)
cm_xgb  = cm_padrao(y_test, y_pred_xgb)

fig, axs = plt.subplots(1, 3, figsize=(18, 5))

sns.heatmap(
    cm_tree,
    annot=True,
    fmt='d',
    cmap='Blues',
    ax=axs[0],
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']
)
axs[0].set_title('Árvore de Decisão')

sns.heatmap(
    cm_rf,
    annot=True,
    fmt='d',
    cmap='Greens',
    ax=axs[1],
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']
)
axs[1].set_title('Random Forest')

sns.heatmap(
    cm_xgb,
    annot=True,
    fmt='d',
    cmap='Oranges',
    ax=axs[2],
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']
)
axs[2].set_title('XGBoost')

for ax in axs:
    ax.set_xlabel('Observado (Real)')
    ax.set_ylabel('Predito (Modelo)')

plt.tight_layout()
plt.show()

#%% Curva ROC sobrepostas

plt.figure(figsize=(10, 7))

plt.plot(fpr_tree, tpr_tree, label=f'Árvore de Decisão (AUC={auc_tree:.3f})')
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC={auc_rf:.3f})')
plt.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC={auc_xgb:.3f})')

plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)

plt.xlabel('1 - Especificidade')
plt.ylabel('Sensibilidade')
plt.title('Curva ROC – Comparação de Modelos')
plt.legend()
plt.show()

#%% Barplot

def calcular_metricas(y_true, y_pred, y_prob):
    """
    Classe positiva = 1 (Cancelado)
    Classe negativa = 0 (Quitado)
    """

    # Matriz padrão: linhas = Real, colunas = Previsto
    cm = confusion_matrix(y_true, y_pred, labels=[1, 0])

    # Extração explícita
    TP = cm[0, 0]
    FN = cm[0, 1]
    FP = cm[1, 0]
    TN = cm[1, 1]

    sensibilidade = TP / (TP + FN)
    especificidade = TN / (TN + FP)

    precisao = precision_score(y_true, y_pred, pos_label=1)
    f1 = f1_score(y_true, y_pred, pos_label=1)
    auc = roc_auc_score(y_true, y_prob)

    return sensibilidade, especificidade, precisao, f1, auc

# Predicts

#Árvore de Decisão
tree_pred_test = best_tree.predict(X_test)
tree_prob_test = best_tree.predict_proba(X_test)[:, 1]

#Random Forest
rf_pred_test = best_rf.predict(X_test)
rf_prob_test = best_rf.predict_proba(X_test)[:, 1]

#XGBoost
xgb_pred_test = best_xgb.predict(X_test)
xgb_prob_test = best_xgb.predict_proba(X_test)[:, 1]

# Árvore de Decisão
rec_tree, spec_tree, prec_tree, f1_tree, auc_tree = calcular_metricas(
    y_test,
    tree_pred_test,
    tree_prob_test
)

# Random Forest
rec_rf, spec_rf, prec_rf, f1_rf, auc_rf = calcular_metricas(
    y_test,
    rf_pred_test,
    rf_prob_test
)

# XGBoost
rec_xgb, spec_xgb, prec_xgb, f1_xgb, auc_xgb = calcular_metricas(
    y_test,
    xgb_pred_test,
    xgb_prob_test
)

# Métricas

metrics = pd.DataFrame({
    'Árvore de Decisão': [rec_tree, spec_tree, prec_tree, f1_tree, auc_tree],
    'Random Forest': [rec_rf, spec_rf, prec_rf, f1_rf, auc_rf],
    'XGBoost': [rec_xgb, spec_xgb, prec_xgb, f1_xgb, auc_xgb]
}, index=[
    'Sensibilidade',
    'Especificidade',
    'Precisão',
    'F1',
    'AUC'
])

metrics.plot(kind='bar', figsize=(12,6))
plt.title('Comparação de Métricas – Modelos')
plt.xticks(rotation=0)
plt.ylabel('Valor da Métrica')
plt.ylim(0, 1)
plt.show()

#%% Realizando previsões para observações de fora da amostra

dados_pred = pd.read_csv('dataset_pred.txt', 
                    delimiter=";", 
                    encoding="latin1")

#AJUSTES NA BASE NOVA

# Identificar colunas que possuem NaN
colunas_com_nan = dados_pred.columns[dados_pred.isna().any()].tolist()

print("Colunas com valores NaN:", colunas_com_nan)

# Tratar colunas com dados faltantes:

# Categoria 'Segmento_Economico'

dados_pred['Segmento_Economico'] = (
    dados_pred['Segmento_Economico']
    .fillna('Não Especificado')
)
    
dados_pred['Segmento_Economico'].isna().sum()

# 'Qtde_Processos_Parcelados' = 1
dados_pred['Qtde_Processos_Parcelados'] = (
    dados_pred['Qtde_Processos_Parcelados']
    .fillna(1)
)

dados_pred['Qtde_Processos_Parcelados'].isna().sum()

# Restante das colunas: ['Situacao_Cadastral_Ativo', 'Regime_Normal',  
# 'Solidarios', 'TARE', 'Divida_Ativa', 'Ajuizado'] = 0

dados_pred = dados_pred.fillna(0)

print("\nDataFrame após substituição:")
print(dados_pred)

dados_pred.info()

# Corrigir valor da variável 'Divida_X_Faturamento'

dados_pred['Divida_X_Faturamento'] = (
    dados_pred['Divida_X_Faturamento']
    .str.replace(',', '.', regex=False)
    .astype(float)
)

# Corrigir valor da variável 'Valor_da_Divida_Parcelada'

dados_pred['Valor_da_Divida_Parcelada'] = (
    dados_pred['Valor_da_Divida_Parcelada']
    .str.replace(',', '.', regex=False)
    .astype(float)
)

#Converter variáveis categóricas em object

# Transformação das variáveis explicativas qualitativas para o tipo 'object'
dados_pred['Nmr_Parcelamento'] = dados_pred['Nmr_Parcelamento'].astype('object')
dados_pred['PARCELAMENTO'] = dados_pred['PARCELAMENTO'].astype('object')

#Guardar a variável "PARCELAMENTO"
nr_parcelamento_dados_pred = dados_pred['PARCELAMENTO']

dados_pred_X = dados_pred.drop(columns=['Nmr_Parcelamento', 'PARCELAMENTO'])

# Gera dummies das variáveis categóricas:
    # variável Segmento_Economico
dados_pred_X = pd.get_dummies(dados_pred_X, 
                       columns=['Segmento_Economico'],
                       prefix='seg',
                       drop_first=True,
                       dtype='int')

#%% Reorganiza a ordem das colunas

def reorganizar_colunas(df):
    cols = ['Tipo_Pessoa_2'] + [c for c in df.columns if c != 'Tipo_Pessoa_2']
    return df[cols]

dados_pred_X = reorganizar_colunas(dados_pred_X)

features = [
    'Tipo_Pessoa_2', 
    'Situacao_Cadastral_Ativo', 
    'Regime_Normal',
    'Qtde_Processos_Parcelados', 
    'Solidarios', 
    'TARE',
    'Divida_X_Faturamento', 
    'Quantidade_de_Inadimplencias',
    'Qtde_De_Parcelamentos_Quitados', 
    'Qtde_De_Processos_Quitados',
    'Valor_da_Divida_Parcelada', 
    'Qtde_De_Parcelas', 'Anistia',
    'Metodo_Elaboracao_Pedido', 
    'Divida_Ativa', 
    'Ajuizado', 
    'seg_Extração',
    'seg_Indústria', 
    'seg_Não Especificado', 
    'seg_Prestação de serviços',
    'seg_Produção agropecuária', 
    'seg_Varejo'
]

dados_pred_X = dados_pred_X[features]
    
#%% Roda o modelo para gerar as previsões na nova base

dados_pred_tree = pd.DataFrame({
    'pred_tree': best_tree.predict(dados_pred_X),
    'prob_tree': best_tree.predict_proba(dados_pred_X)[:,1]
})

dados_pred_rf = pd.DataFrame({
    'pred_rf': best_rf.predict(dados_pred_X),
    'prob_rf': best_rf.predict_proba(dados_pred_X)[:,1]
})

dados_pred_xgb = pd.DataFrame({
    'pred_xgb': best_xgb.predict(dados_pred_X),
    'prob_xgb': best_xgb.predict_proba(dados_pred_X)[:,1]
})

# Converter nr_parcelamento_dados_pred em dataframe

nr_parcelamento_dados_pred = pd.DataFrame({
    'nr_parcelamento': nr_parcelamento_dados_pred
})

#%% Retorna o número do parcelamento para os datasets com as previsões

dados_pred_tree = dados_pred_tree.merge(
    nr_parcelamento_dados_pred[['nr_parcelamento']],
    left_index=True,
    right_index=True
)

dados_pred_rf = dados_pred_rf.merge(
    nr_parcelamento_dados_pred[['nr_parcelamento']],
    left_index=True,
    right_index=True
)

dados_pred_xgb = dados_pred_xgb.merge(
    nr_parcelamento_dados_pred[['nr_parcelamento']],
    left_index=True,
    right_index=True
)

#%% Reorganiza a ordem das colunas

def reorganizar_colunas(df):
    cols = ['nr_parcelamento'] + [c for c in df.columns if c != 'nr_parcelamento']
    return df[cols]

dados_pred_tree = reorganizar_colunas(dados_pred_tree)
dados_pred_rf = reorganizar_colunas(dados_pred_rf)
dados_pred_xgb = reorganizar_colunas(dados_pred_xgb)

#%% Cria dataset único com resultados dos 3 modelos

df_tree = dados_pred_tree[['nr_parcelamento', 'pred_tree', 'prob_tree']]
df_rf   = dados_pred_rf[['nr_parcelamento','pred_rf', 'prob_rf']]
df_xgb  = dados_pred_xgb[['nr_parcelamento','pred_xgb', 'prob_xgb']]

# Faz o merge dos 3 modelos
df_comparacao = df_tree.merge(
    df_rf,
    on='nr_parcelamento',
    how='left'
).merge(
    df_xgb,
    on='nr_parcelamento',
    how='left'
)
        
#%% Exportar dataset com as previsões

df_comparacao.to_csv('modelosPredicaoParcelamento_ativos_icms_202604.csv', index=False)


#%%##################ESTIMAÇÃO DOS MODELOS SEM A VARIÁVEL 'QUANTIDADE DE PARCELAS'################################################
##################################################################################################################################

#%%######################### Árvore de Decisão ################################
###############################################################################

# Árvore baseline

###############################################################################
# Testes de árvore simples sem a variável 'Qtde_De_Parcelas' - max_depth=4#####
###############################################################################

# Remover a variável "Qtde_De_Parcelas"

X.drop(columns=['Qtde_De_Parcelas'], inplace=True)
X_train.drop(columns=['Qtde_De_Parcelas'], inplace=True)
X_test.drop(columns=['Qtde_De_Parcelas'], inplace=True)

tree_clf = DecisionTreeClassifier(max_depth=4, random_state=42)
tree_clf.fit(X_train, y_train)

tree_clf.classes_

#%% Plotando a árvore

plt.figure(figsize=(20,10), dpi=600)
plot_tree(tree_clf,
          feature_names=X.columns.tolist(),
          class_names=['Quitado','Cancelado'],
          proportion=False,
          filled=True,
          node_ids=True)
plt.show()

#%% Extraindo as regras da árvore diretamente do modelo

regras = export_text(tree_clf, feature_names=list(X.columns))
print(regras)

#%% Analisando os resultados dos splits

tree_split = pd.DataFrame(tree_clf.cost_complexity_pruning_path(X_train, y_train))
tree_split.sort_index(ascending=False, inplace=True)

print(tree_split)

#%% Importância das variáveis preditoras

tree_features = pd.DataFrame({'features':X.columns.tolist(),
                              'importance':tree_clf.feature_importances_})

print(tree_features)

#%% Obtendo os valores preditos pela árvore

# Predict na base de treinamento
tree_pred_train_class = tree_clf.predict(X_train)
tree_pred_train_prob = tree_clf.predict_proba(X_train)[:, 1]

# Predict na base de testes
tree_pred_test_class = tree_clf.predict(X_test)
tree_pred_test_prob = tree_clf.predict_proba(X_test)[:, 1]

#%% Matriz de confusão (base de treino)
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm = confusion_matrix(
    y_train,
    tree_pred_train_class,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm = cm.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='RdYlGn',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – Árvore de Decisão sem variável Qtde de Parcelas (Treino)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

acc_tree_train = accuracy_score(y_train, tree_pred_train_class)
sens_tree_train = recall_score(y_train, tree_pred_train_class, pos_label=1)
espec_tree_train = recall_score(y_train, tree_pred_train_class, pos_label=0)
prec_tree_train = precision_score(y_train, tree_pred_train_class)

print("Avaliação da Árvore (Base de Treino)")
print(f"Acurácia: {acc_tree_train:.1%}")
print(f"Sensibilidade: {sens_tree_train:.1%}")
print(f"Especificidade: {espec_tree_train:.1%}")
print(f"Precision: {prec_tree_train:.1%}")

#%% Matriz de confusão (base de teste)
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm_t = confusion_matrix(
    y_test,
    tree_pred_test_class,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm_t = cm_t.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm_t,
    annot=True,
    fmt='d',
    cmap='Blues', #'RdYlGn',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – Árvore de Decisão sem variável Qtde de Parcelas (Teste)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

acc_tree_test = accuracy_score(y_test, tree_pred_test_class)
sens_tree_test = recall_score(y_test, tree_pred_test_class, pos_label=1)
espec_tree_test = recall_score(y_test, tree_pred_test_class, pos_label=0)
prec_tree_test = precision_score(y_test, tree_pred_test_class)

print("Avaliação da Árvore (Base de Teste)")
print(f"Acurácia: {acc_tree_test:.1%}")
print(f"Sensibilidade: {sens_tree_test:.1%}")
print(f"Especificidade: {espec_tree_test:.1%}")
print(f"Precision: {prec_tree_test:.1%}")

#%% Curva ROC (base de teste)

# Parametrizando a função da curva ROC (real vs. previsto)
fpr_tree, tpr_tree, thresholds_tree = roc_curve(y_test, tree_pred_test_prob, pos_label=1)
roc_auc_tree = auc(fpr_tree, tpr_tree)

# Plotando a curva ROC
plt.figure(figsize=(15,10), dpi=600)
plt.plot(fpr_tree, tpr_tree, color='blue', linewidth=4)
plt.plot(fpr_tree, fpr_tree, color='gray', linestyle='dashed')
plt.title('AUC-ROC Árvore de Decisão sem variável Qtde de Parcelas: %g' % round(roc_auc_tree, 3), fontsize=22)
plt.xlabel('1 - Especificidade', fontsize=20)
plt.ylabel('Sensibilidade', fontsize=20)
plt.xticks(np.arange(0, 1.1, 0.2), fontsize=14)
plt.yticks(np.arange(0, 1.1, 0.2), fontsize=14)
plt.show()

#%% Curva ROC formatada conforme regas do TCC

# === Formatação global (fonte, cores) ===
rcParams['font.family']  = 'Arial'
rcParams['font.size']    = 11
rcParams['text.color']   = 'black'
rcParams['axes.labelcolor'] = 'black'
rcParams['xtick.color']  = 'black'
rcParams['ytick.color']  = 'black'

# Cálculo da curva ROC
fpr_tree, tpr_tree, thresholds_tree = roc_curve(y_test, tree_pred_test_prob)
roc_auc_tree = auc(fpr_tree, tpr_tree)

# === Figura ===
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

# Curva ROC
ax.plot(
    fpr_tree, tpr_tree, 
    color='blue', 
    linewidth=2.0, 
    label=f'AUC = {roc_auc_tree:.3f}'
)

# Linha do modelo aleatório
ax.plot(
    [0, 1], [0, 1], 
    color='gray', 
    linestyle='--', 
    linewidth=1.2,
    label='Aleatório'
)

# Rótulos dos eixos
ax.set_xlabel('1 - Especificidade')
ax.set_ylabel('Sensibilidade')

# === Estilo dos eixos (spines) ===
ax.spines['left'].set_linewidth(1.5)
ax.spines['left'].set_color('black')
ax.spines['bottom'].set_linewidth(1.5)
ax.spines['bottom'].set_color('black')

# Remover linhas superior e direita
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

print(classification_report(y_test, tree_pred_test_class))
print("AUC Teste:", roc_auc_score(y_test, tree_pred_test_prob))

#%% Otimização dos hiperparâmetros com GridSearchCV

param_grid = {
    "max_depth": [3,4,5,6],
    "min_samples_leaf": [50,100,300],
    "class_weight": [None, "balanced"]
}

tree = DecisionTreeClassifier(random_state=42)

#Aplicar validação cruzada

grid = GridSearchCV(
    estimator=tree,
    param_grid=param_grid,
    cv=5,
    scoring="recall",
    n_jobs=-1
)

grid.fit(X_train, y_train)

grid.best_params_

best_tree = grid.best_estimator_

y_pred = best_tree.predict(X_test)

#Importância das variáveis no melhor modelo

best_tree_features = pd.DataFrame({'features':X.columns.tolist(),
                              'importance':best_tree.feature_importances_})
best_tree_features

best_tree.classes_
#%% Plotando a árvore

plt.figure(figsize=(20,10), dpi=600)
plot_tree(best_tree,
          feature_names=X.columns.tolist(),
          class_names=['Quitado','Cancelado'],
          proportion=True,
          filled=True,
          rounded=True,
          node_ids=True)
plt.show()

#%% Plot da árvore para inserir TCC

plt.figure(figsize=(11.69, 8.27), dpi=300)

tree.plot_tree(
    best_tree,                    
    feature_names=X.columns,    
    class_names=['Quitado', 'Cancelado'],
    filled=True,
    rounded=True,
    fontsize=8,                  
    max_depth=2                  
)

plt.tight_layout()
plt.show()

#%% Avaliação no conjunto de treino

y_pred_tree_train = best_tree.predict(X_train)
y_proba_tree_train = best_tree.predict_proba(X_train)[:, 1]

acc_tree_train = accuracy_score(y_train, y_pred_tree_train)
sens_tree_train = recall_score(y_train, y_pred_tree_train, pos_label=1)
espec_tree_train = recall_score(y_train, y_pred_tree_train, pos_label=0)
prec_tree_train = precision_score(y_train, y_pred_tree_train)

print("Avaliação Árvore de Decisão (Base de Treino)")
print(f"Acurácia: {acc_tree_train:.1%}")
print(f"Sensibilidade: {sens_tree_train:.1%}")
print(f"Especificidade: {espec_tree_train:.1%}")
print(f"Precision: {prec_tree_train:.1%}")

print(classification_report(y_train, y_pred_tree_train))
print("AUC Treino:", roc_auc_score(y_train, y_proba_tree_train))

#%% Avaliação no conjunto de teste

y_pred_tree_test = best_tree.predict(X_test)
y_proba_tree_test = best_tree.predict_proba(X_test)[:, 1]

acc_tree_test = accuracy_score(y_test, y_pred_tree_test)
sens_tree_test = recall_score(y_test, y_pred_tree_test, pos_label=1)
espec_tree_test = recall_score(y_test, y_pred_tree_test, pos_label=0)
prec_tree_test = precision_score(y_test, y_pred_tree_test)

print("Avaliação Árvore de Decisão (Base de Teste)")
print(f"Acurácia: {acc_tree_test:.1%}")
print(f"Sensibilidade: {sens_tree_test:.1%}")
print(f"Especificidade: {espec_tree_test:.1%}")
print(f"Precision: {prec_tree_test:.1%}")

print(classification_report(y_test, y_pred_tree_test))
print("AUC Teste:", roc_auc_score(y_test, y_proba_tree_test))

#%% Analisando os resultados dos splits

tree_split = pd.DataFrame(best_tree.cost_complexity_pruning_path(X_train, y_train))
tree_split.sort_index(ascending=False, inplace=True)

print(tree_split)

#%% Importância das variáveis preditoras

importances_tree = best_tree.feature_importances_
indices_tree = np.argsort(importances_tree)[::-1]

feature_importance_tree = pd.DataFrame({
    'Variavel': X_train.columns,
    'Importancia': importances_tree
}).sort_values(by='Importancia', ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x='Importancia',
            y='Variavel',
            data=feature_importance_tree.head(15))

plt.title('Top 15 Variáveis Mais Importantes - Árvore sem variável Qtde de Parcelas')
plt.show()
#%% Obtendo os valores preditos pela árvore

# Predict na base de treinamento
tree_pred_train_class = best_tree.predict(X_train)
tree_pred_train_prob = best_tree.predict_proba(X_train)[:,1]

# Predict na base de testes
tree_pred_test_class = best_tree.predict(X_test)
tree_pred_test_prob = best_tree.predict_proba(X_test)[:,1]

#%% Extraindo as regras da árvore diretamente do modelo

regras = export_text(best_tree, feature_names=list(X.columns))
print(regras)

#%% Matriz de confusão (base de treino)
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm = confusion_matrix(
    y_train,
    tree_pred_train_class,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm = cm.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='RdYlGn',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – Árvore de Decisão sem variável Qtde de Parcelas (Treino)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

acc_tree_train = accuracy_score(y_train, tree_pred_train_class)
sens_tree_train = recall_score(y_train, tree_pred_train_class, pos_label=1)
espec_tree_train = recall_score(y_train, tree_pred_train_class, pos_label=0)
prec_tree_train = precision_score(y_train, tree_pred_train_class)

print("Avaliação da Árvore (Base de Treino)")
print(f"Acurácia: {acc_tree_train:.1%}")
print(f"Sensibilidade: {sens_tree_train:.1%}")
print(f"Especificidade: {espec_tree_train:.1%}")
print(f"Precision: {prec_tree_train:.1%}")

#%% Matriz de confusão (base de teste)
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm_t = confusion_matrix(
    y_test,
    tree_pred_test_class,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm_t = cm_t.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm_t,
    annot=True,
    fmt='d',
    cmap='Blues', #'RdYlGn',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – Árvore de Decisão sem variável Qtde de Parcelas (Teste)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

acc_tree_test = accuracy_score(y_test, tree_pred_test_class)
sens_tree_test = recall_score(y_test, tree_pred_test_class, pos_label=1)
espec_tree_test = recall_score(y_test, tree_pred_test_class, pos_label=0)
prec_tree_test = precision_score(y_test, tree_pred_test_class)

print("Avaliação da Árvore (Base de Teste)")
print(f"Acurácia: {acc_tree_test:.1%}")
print(f"Sensibilidade: {sens_tree_test:.1%}")
print(f"Especificidade: {espec_tree_test:.1%}")
print(f"Precision: {prec_tree_test:.1%}")

#%% Curva ROC (base de teste)

# Parametrizando a função da curva ROC (real vs. previsto)
fpr_tree, tpr_tree, thresholds_tree = roc_curve(y_test, tree_pred_test_prob, pos_label=1)
roc_auc_tree = auc(fpr_tree, tpr_tree)

# Plotando a curva ROC
plt.figure(figsize=(15,10), dpi=600)
plt.plot(fpr_tree, tpr_tree, color='blue', linewidth=4)
plt.plot(fpr_tree, fpr_tree, color='gray', linestyle='dashed')
plt.title('AUC-ROC Árvore de Decisão sem variável Qtde de Parcelas: %g' % round(roc_auc_tree, 3), fontsize=22)
plt.xlabel('1 - Especificidade', fontsize=20)
plt.ylabel('Sensibilidade', fontsize=20)
plt.xticks(np.arange(0, 1.1, 0.2), fontsize=14)
plt.yticks(np.arange(0, 1.1, 0.2), fontsize=14)
plt.show()

#%% Curva ROC formatada conforme regas do TCC

# === Formatação global (fonte, cores) ===
rcParams['font.family']  = 'Arial'
rcParams['font.size']    = 11
rcParams['text.color']   = 'black'
rcParams['axes.labelcolor'] = 'black'
rcParams['xtick.color']  = 'black'
rcParams['ytick.color']  = 'black'

# Cálculo da curva ROC
fpr_tree, tpr_tree, thresholds_tree = roc_curve(y_test, tree_pred_test_prob)
roc_auc_tree = auc(fpr_tree, tpr_tree)

# === Figura ===
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

# Curva ROC
ax.plot(
    fpr_tree, tpr_tree, 
    color='blue', 
    linewidth=2.0, 
    label=f'AUC = {roc_auc_tree:.3f}'
)

# Linha do modelo aleatório
ax.plot(
    [0, 1], [0, 1], 
    color='gray', 
    linestyle='--', 
    linewidth=1.2,
    label='Aleatório'
)

# Rótulos dos eixos
ax.set_xlabel('1 - Especificidade')
ax.set_ylabel('Sensibilidade')

# === Estilo dos eixos (spines) ===
ax.spines['left'].set_linewidth(1.5)
ax.spines['left'].set_color('black')
ax.spines['bottom'].set_linewidth(1.5)
ax.spines['bottom'].set_color('black')

# Remover linhas superior e direita
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

print(classification_report(y_test, tree_pred_test_class))
print("AUC Teste:", roc_auc_score(y_test, tree_pred_test_prob))

#%%######################### Random Forest ####################################
###############################################################################
#%% Estimando o modelo Random Forest

rf_clf = RandomForestClassifier(n_estimators=300,
                                max_depth=6,
                                min_samples_split=50,
                                min_samples_leaf=50,
                                max_features='sqrt',
                                bootstrap=True,
                                oob_score=True,
                                n_jobs=-1,
                                random_state=42
                                )

rf_clf.fit(X_train, y_train)

## Hiperparâmetros:

# n_estimators = 300
# 300 estabiliza a variância.
# Com 58 mil registros, custo computacional é aceitável.
# A partir de 300, ganhos são marginais.
# - Equilíbrio entre estabilidade e eficiência - 

# max_depth = 6
# Árvores individuais podem ser um pouco mais profundas.
# RF controla overfitting via bagging.
# Permite capturar interações que a árvore depth=4 não capturou.
# - Leve aumento de complexidade, mas controlado. -

# min_samples_split = 50 e min_samples_leaf = 20
# Impedem árvores muito fragmentadas.
# Reduzem ruído.
# Mantêm estabilidade das regras.
# Em dataset grande, esses valores são conservadores e seguros.

# max_features = 'sqrt'
# Padrão clássico do Random Forest:
# Introduz aleatoriedade entre árvores.
# Reduz correlação entre elas.
# Melhora generalização.

# bootstrap = True
# Bagging padrão.
# Fundamental para RF.

# oob_score = True
# Permite estimar erro.
# Fornece estimativa adicional além do k-fold.

# n_jobs = -1
# Usa todos os núcleos.
# Apenas eficiência.

#%% Obtendo os valores preditos pela RF

# Predict na base de treinamento
rf_pred_train_class = rf_clf.predict(X_train)
rf_pred_train_prob = rf_clf.predict_proba(X_train)

# Predict na base de testes
rf_pred_test_class = rf_clf.predict(X_test)
rf_pred_test_prob = rf_clf.predict_proba(X_test)

#%% Matriz de confusão (base de treino)
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm_rf_tr = confusion_matrix(
    y_train,
    rf_pred_train_class,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm_rf_tr = cm_rf_tr.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm_rf_tr,
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – Random Forest sem variável Qtde de Parcelas (Treino)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

acc_rf_train = accuracy_score(y_train, rf_pred_train_class)
sens_rf_train = recall_score(y_train, rf_pred_train_class, pos_label=1)
espec_rf_train = recall_score(y_train, rf_pred_train_class, pos_label=0)
prec_rf_train = precision_score(y_train, rf_pred_train_class)

print("Avaliação da RF (Base de Treino)")
print(f"Acurácia: {acc_rf_train:.1%}")
print(f"Sensibilidade: {sens_rf_train:.1%}")
print(f"Especificidade: {espec_rf_train:.1%}")
print(f"Precision: {prec_rf_train:.1%}")

#%% Matriz de confusão (base de teste)
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm_rf_te = confusion_matrix(
    y_test,
    rf_pred_test_class,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm_rf_te = cm_rf_te.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm_rf_te,
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – Random Forest sem variável Qtde de Parcelas (Teste)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

acc_rf_test = accuracy_score(y_test, rf_pred_test_class)
sens_rf_test = recall_score(y_test, rf_pred_test_class, pos_label=1)
espec_rf_test = recall_score(y_test, rf_pred_test_class, pos_label=0)
prec_rf_test = precision_score(y_test, rf_pred_test_class)

print("Avaliação da RF (Base de Teste)")
print(f"Acurácia: {acc_rf_test:.1%}")
print(f"Sensibilidade: {sens_rf_test:.1%}")
print(f"Especificidade: {espec_rf_test:.1%}")
print(f"Precision: {prec_rf_test:.1%}")

#%% Grid Search

# Definição da validação cruzada

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Métricas de avaliação

scoring = {
    'recall_cancelado': make_scorer(recall_score, pos_label=1),
    'recall_quitado': make_scorer(recall_score, pos_label=0),
    'precision_cancelado': make_scorer(precision_score, pos_label=1),
    'precision_quitado': make_scorer(precision_score, pos_label=0),
    'roc_auc': 'roc_auc',
    'accuracy': 'accuracy'
}

# Grid enxuto

param_grid = {
    'n_estimators': [300],
    'max_depth': [6, 8, 10],
    'min_samples_leaf': [5, 10, 20],
    'max_features': ['sqrt', 0.5]
}

# Definição do modelo base

rf = RandomForestClassifier(
    bootstrap=True,
    oob_score=True,
    n_jobs=-1,
    random_state=42
)

# GridSearchCV completo

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    scoring=scoring,
    refit='recall_cancelado',
    cv=cv,
    n_jobs=-1,
    verbose=2,
    return_train_score=False
)

# Executar o Grid

grid_search.fit(X_train, y_train)

# Melhor modelo encontrado

print("Melhores parâmetros encontrados:")
print(grid_search.best_params_)

print("\nMelhor recall (não quitado) médio na CV:")
print(grid_search.best_score_)


# Tabela completa de resultados

results_df = pd.DataFrame(grid_search.cv_results_)

cols_importantes = [
    'params',
    'mean_test_recall_cancelado',
    'mean_test_precision_cancelado',
    'mean_test_roc_auc',
    'mean_test_accuracy'
]

results_df = results_df[cols_importantes].sort_values(
    by='mean_test_recall_cancelado',
    ascending=False
)

results_df.head(10)

#%% Avaliação no conjunto de treino

best_rf = grid_search.best_estimator_

y_pred_rf_train = best_rf.predict(X_train)
y_proba_rf_train = best_rf.predict_proba(X_train)[:, 1]

acc_rf_train = accuracy_score(y_train, y_pred_rf_train)
sens_rf_train = recall_score(y_train, y_pred_rf_train, pos_label=1)
espec_rf_train = recall_score(y_train, y_pred_rf_train, pos_label=0)
prec_rf_train = precision_score(y_train, y_pred_rf_train)

print("Avaliação do RF sem variável Qtde de Parcelas (Base de Treino)")
print(f"Acurácia: {acc_rf_train:.1%}")
print(f"Sensibilidade: {sens_rf_train:.1%}")
print(f"Especificidade: {espec_rf_train:.1%}")
print(f"Precision: {prec_rf_train:.1%}")

print(classification_report(y_train, y_pred_rf_train))
print("AUC Treino:", roc_auc_score(y_train, y_proba_rf_train))

#%% Avaliação no conjunto de teste

y_pred_rf_test = best_rf.predict(X_test)
y_proba_rf_test = best_rf.predict_proba(X_test)[:, 1]

acc_rf_test = accuracy_score(y_test, y_pred_rf_test)
sens_rf_test = recall_score(y_test, y_pred_rf_test, pos_label=1)
espec_rf_test = recall_score(y_test, y_pred_rf_test, pos_label=0)
prec_rf_test = precision_score(y_test, y_pred_rf_test)

print("Avaliação do RF sem variável Qtde de Parcelas (Base de Teste)")
print(f"Acurácia: {acc_rf_test:.1%}")
print(f"Sensibilidade: {sens_rf_test:.1%}")
print(f"Especificidade: {espec_rf_test:.1%}")
print(f"Precision: {prec_rf_test:.1%}")

print(classification_report(y_test, y_pred_rf_test))
print("AUC Teste:", roc_auc_score(y_test, y_proba_rf_test))

#%% 1. Avaliação completa do Random Forest

tree_baseline = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)

# Matriz de Confusão (RF)

# Previsões
y_pred_rf = best_rf.predict(X_test)


# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm_rf_te = confusion_matrix(
    y_test,
    y_pred_rf,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm_rf_te = cm_rf_te.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm_rf_te,
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – Random Forest sem variável Qtde de Parcelas (Teste)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

#Importância das Variáveis

importances = best_rf.feature_importances_

indices = np.argsort(importances)[::-1]

feature_importance_df = pd.DataFrame({
    'Variavel': X_train.columns,
    'Importancia': importances
}).sort_values(by='Importancia', ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x='Importancia',
            y='Variavel',
            data=feature_importance_df.head(15))

plt.title('Top 15 Variáveis Mais Importantes - RF sem variável Qtde de Parcelas')
plt.show()


#Curva ROC (RF)

y_proba_rf = best_rf.predict_proba(X_test)[:,1]

fpr_rf, tpr_rf, _ = roc_curve(y_test, y_proba_rf)
auc_rf = roc_auc_score(y_test, y_proba_rf)

plt.figure(figsize=(6,6))
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {auc_rf:.3f})')
plt.plot([0,1],[0,1],'--')
plt.xlabel('FPR')
plt.ylabel('TPR')
plt.title('Curva ROC - Random Forest sem variável Qtde de Parcelas')
plt.legend()
plt.show()

feature_importance_df

# Curva Precision-Recall (RF)

precision_rf, recall_rf, _ = precision_recall_curve(y_test, y_proba_rf)
ap_rf = average_precision_score(y_test, y_proba_rf)

plt.figure(figsize=(6,6))
plt.plot(recall_rf, precision_rf, label=f'RF (AP = {ap_rf:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Curva Precision-Recall - Random Forest sem variável Qtde de Parcelas')
plt.legend()
plt.show()

#%%######################### XGBoost ##########################################
###############################################################################
#%% Estimando o modelo XGBoost

# Configuração inicial (baseline XGB)

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0,
    min_child_weight=1,
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)

xgb_model.fit(X_train, y_train)

#%% Obtendo os valores preditos XGBoost

# Predict na base de treinamento
y_pred_xgb_train_class = xgb_model.predict(X_train)
y_pred_xgb_train_prob = xgb_model.predict_proba(X_train)[:,1]

# Predict na base de testes
y_pred_xgb_test_class = xgb_model.predict(X_test)
y_pred_xgb_test_prob = xgb_model.predict_proba(X_test)[:,1]

#%% Matriz de confusão (base de treino)
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm = confusion_matrix(
    y_train,
    y_pred_xgb_train_class,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm = cm.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='RdYlGn',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – XGBoost sem variável Qtde de Parcelas (Treino)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

acc_xgb_train = accuracy_score(y_train, y_pred_xgb_train_class)
sens_xgb_train = recall_score(y_train, y_pred_xgb_train_class, pos_label=1)
espec_xgb_train = recall_score(y_train, y_pred_xgb_train_class, pos_label=0)
prec_xgb_train = precision_score(y_train, y_pred_xgb_train_class)

print("Avaliação do XGB (Base de Treino)")
print(f"Acurácia: {acc_xgb_train:.1%}")
print(f"Sensibilidade: {sens_xgb_train:.1%}")
print(f"Especificidade: {espec_xgb_train:.1%}")
print(f"Precision: {prec_xgb_train:.1%}")

#%% Matriz de confusão (base de teste)
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm_t = confusion_matrix(
    y_test,
    y_pred_xgb_test_class,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm_t = cm_t.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm_t,
    annot=True,
    fmt='d',
    cmap='Blues', #'RdYlGn',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – XGBoost sem variável Qtde de Parcelas (Teste)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

acc_xgb_test = accuracy_score(y_test, y_pred_xgb_test_class)
sens_xgb_test = recall_score(y_test, y_pred_xgb_test_class, pos_label=1)
espec_xgb_test = recall_score(y_test, y_pred_xgb_test_class, pos_label=0)
prec_xgb_test = precision_score(y_test, y_pred_xgb_test_class)

print("Avaliação do XGB (Base de Teste)")
print(f"Acurácia: {acc_xgb_test:.1%}")
print(f"Sensibilidade: {sens_xgb_test:.1%}")
print(f"Especificidade: {espec_xgb_test:.1%}")
print(f"Precision: {prec_xgb_test:.1%}")

print(classification_report(y_test, y_pred_xgb_test_class))
print("AUC:", roc_auc_score(y_test, y_pred_xgb_test_prob))

#%% Grid Search estratégico para XGB

param_grid_xgb = {
    'max_depth': [3, 4, 6],
    'learning_rate': [0.03, 0.05, 0.1],
    'n_estimators': [200, 300],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

# GridSearchCV completo para XGB

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scoring = {
    'recall_cancelado': make_scorer(recall_score),
    'roc_auc': 'roc_auc',
    'accuracy': 'accuracy'
}

grid_xgb = GridSearchCV(
    estimator=XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    ),
    param_grid=param_grid_xgb,
    scoring=scoring,
    refit='recall_cancelado',
    cv=cv,
    verbose=2,
    n_jobs=-1
)

grid_xgb.fit(X_train, y_train)

# Avaliação final do melhor XGB

best_xgb = grid_xgb.best_estimator_

y_pred_xgb = best_xgb.predict(X_test)
y_proba_xgb = best_xgb.predict_proba(X_test)[:,1]

grid_xgb.best_params_

#%% Avaliação no conjunto de treino

y_pred_xgb_train = best_xgb.predict(X_train)
y_proba_xgb_train = best_xgb.predict_proba(X_train)[:, 1]

acc_xgb_train = accuracy_score(y_train, y_pred_xgb_train)
sens_xgb_train = recall_score(y_train, y_pred_xgb_train, pos_label=1)
espec_xgb_train = recall_score(y_train, y_pred_xgb_train, pos_label=0)
prec_xgb_train = precision_score(y_train, y_pred_xgb_train)

print("Avaliação XGBoot (Base de Treino)")
print(f"Acurácia: {acc_xgb_train:.1%}")
print(f"Sensibilidade: {sens_xgb_train:.1%}")
print(f"Especificidade: {espec_xgb_train:.1%}")
print(f"Precision: {prec_xgb_train:.1%}")

print(classification_report(y_train, y_pred_xgb_train))
print("AUC Treino:", roc_auc_score(y_train, y_proba_xgb_train))

#%% Avaliação no conjunto de teste

y_pred_xgb_test = best_xgb.predict(X_test)
y_proba_xgb_test = best_xgb.predict_proba(X_test)[:, 1]

acc_xgb_test = accuracy_score(y_test, y_pred_xgb_test)
sens_xgb_test = recall_score(y_test, y_pred_xgb_test, pos_label=1)
espec_xgb_test = recall_score(y_test, y_pred_xgb_test, pos_label=0)
prec_xgb_test = precision_score(y_test, y_pred_xgb_test)

print("Avaliação XGBoost (Base de Teste)")
print(f"Acurácia: {acc_xgb_test:.1%}")
print(f"Sensibilidade: {sens_xgb_test:.1%}")
print(f"Especificidade: {espec_xgb_test:.1%}")
print(f"Precision: {prec_xgb_test:.1%}")

print(classification_report(y_test, y_pred_xgb_test))
print("AUC Teste:", roc_auc_score(y_test, y_proba_xgb_test))

#%% Métricas
# Matriz ajustada

# Matriz padrão: linhas = Real, colunas = Previsto
cm_xgb_te = confusion_matrix(
    y_test,
    y_pred_xgb,
    labels=[1, 0]  # [Cancelado (Sim), Quitado (Não)]
)

# Transpor: linhas = Previsto, colunas = Real
cm_xgb_te = cm_xgb_te.T

plt.figure(figsize=(6,5))
sns.heatmap(
    cm_xgb_te,
    annot=True,
    fmt='d',
    cmap='Oranges',
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],   # Real
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']    # Previsto
)

plt.title('Matriz de Confusão – XGBoost sem variável Qtde de Parcelas (Teste)')
plt.xlabel('Observado (Real)')
plt.ylabel('Predito (Modelo)')
plt.show()

print(classification_report(y_test, y_pred_xgb))
print("AUC:", roc_auc_score(y_test, y_proba_xgb))

#Importância das Variáveis

importances_xgb = best_xgb.feature_importances_
indices_xgb = np.argsort(importances_xgb)[::-1]

feature_importance_xgb = pd.DataFrame({
    'Variavel': X_train.columns,
    'Importancia': importances_xgb
}).sort_values(by='Importancia', ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x='Importancia',
            y='Variavel',
            data=feature_importance_xgb.head(15))

plt.title('Top 15 Variáveis Mais Importantes - XGB')
plt.show()

feature_importance_xgb

# Curva Precision-Recall (XGBoost)

precision_xgb, recall_xgb, _ = precision_recall_curve(y_test, y_proba_xgb)
ap_xgb = average_precision_score(y_test, y_proba_xgb)

plt.figure(figsize=(6,6))
plt.plot(recall_xgb, precision_xgb, label=f'XGB (AP = {ap_xgb:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Curva Precision-Recall - XGBoost')
plt.legend()
plt.show()

#%%Importância das variáveis com SHAP para os três modelos
#%% SHAP - Comparação entre os três modelos

modelos = {
    'Árvore de Decisão': best_tree,
    'Random Forest': best_rf,
    'XGBoost': best_xgb
}

# Dicionário para armazenar os valores SHAP de cada modelo
shap_values_dict = {}
explainers_dict = {}

for nome, modelo in modelos.items():
    explainer = shap.TreeExplainer(modelo)
    shap_values = explainer.shap_values(X_test)

    # Trata o caso de retorno em lista (classificação binária em versões mais antigas do SHAP)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    # Trata o caso de retorno 3D (versões mais recentes do SHAP)
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    shap_values_dict[nome] = shap_values
    explainers_dict[nome] = explainer

print('Valores SHAP calculados para os três modelos.')

#%% SHAP - Gráfico de Importância Global Comparativo (barras lado a lado)
fig, axes = plt.subplots(1, 3, figsize=(20, 7), sharey=False)

for ax, (nome, shap_values) in zip(axes, shap_values_dict.items()):
    importancia_media = np.abs(shap_values).mean(axis=0)
    df_importancia = pd.DataFrame({
        'Variavel': X_test.columns,
        'Importancia': importancia_media
    }).sort_values(by='Importancia', ascending=True).tail(15)

    ax.barh(df_importancia['Variavel'], df_importancia['Importancia'], color='steelblue')
    ax.set_title(nome)
    ax.set_xlabel('Média |SHAP value|')

plt.suptitle('Importância Global das Variáveis (SHAP) - Comparação entre Modelos sem variável Qtde de Parcelas', fontsize=14)
plt.tight_layout()
plt.show()

#%% SHAP - Beeswarm (dispersão) individual para cada modelo
for nome, shap_values in shap_values_dict.items():
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.title(f'Distribuição dos Valores SHAP - {nome} - sem variável Qtde de Parcelas')
    plt.tight_layout()
    plt.show()

#%% SHAP - Dependence Plot da variável mais importante (comparação entre modelos)
# Usa a variável mais importante segundo o primeiro modelo (Árvore) como referência
top_feature = pd.DataFrame({
    'Variavel': X_test.columns,
    'Importancia': np.abs(list(shap_values_dict.values())[0]).mean(axis=0)
}).sort_values(by='Importancia', ascending=False).iloc[0]['Variavel']

fig, axes = plt.subplots(1, 3, figsize=(20, 6))

for ax, (nome, shap_values) in zip(axes, shap_values_dict.items()):
    shap.dependence_plot(top_feature, shap_values, X_test, ax=ax, show=False)
    ax.set_title(nome)

plt.suptitle(f'SHAP Dependence Plot - {top_feature} - sem variável Qtde de Parcelas', fontsize=14)
plt.tight_layout()
plt.show()

#%% SHAP - Dependence Plot da variável mais importante (comparação entre modelos) - Variável de interação fixada manualmente
# Usa a variável mais importante segundo o primeiro modelo (Árvore) como referência
top_feature = pd.DataFrame({
    'Variavel': X_test.columns,
    'Importancia': np.abs(list(shap_values_dict.values())[0]).mean(axis=0)
}).sort_values(by='Importancia', ascending=False).iloc[0]['Variavel']

# Variável de interação fixada manualmente para permitir comparação justa entre os modelos
# (evita que o SHAP escolha automaticamente uma variável de interação diferente em cada modelo)
interacao_fixa = 'Divida_Ativa'

fig, axes = plt.subplots(1, 3, figsize=(20, 6))

for ax, (nome, shap_values) in zip(axes, shap_values_dict.items()):
    shap.dependence_plot(
        top_feature,
        shap_values,
        X_test,
        interaction_index=interacao_fixa,
        ax=ax,
        show=False
    )
    ax.set_title(nome)

plt.suptitle(f'SHAP Dependence Plot - {top_feature} (cor: {interacao_fixa}) - sem variável Qtde de Parcelas', fontsize=14)
plt.tight_layout()
plt.show()

#%% Comparação Visual Completa Árvore vs RF vs XGBoost

#Curva ROC Comparativa

# Probabilidades da árvore
y_proba_tree = best_tree.predict_proba(X_test)[:,1]

fpr_tree, tpr_tree, _ = roc_curve(y_test, y_proba_tree)
auc_tree = roc_auc_score(y_test, y_proba_tree)

# Probabilidades do XGBoost
y_proba_xgb = best_xgb.predict_proba(X_test)[:,1]

fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_proba_xgb)
auc_xgb = roc_auc_score(y_test, y_proba_xgb)

# Curva Precision-Recall Comparativa

precision_tree, recall_tree, _ = precision_recall_curve(y_test, y_proba_tree)
ap_tree = average_precision_score(y_test, y_proba_tree)

plt.figure(figsize=(7,7))
plt.plot(recall_tree, precision_tree, label=f'Árvore (AP = {ap_tree:.3f})')
plt.plot(recall_rf, precision_rf, label=f'Random Forest (AP = {ap_rf:.3f})')
plt.plot(recall_xgb, precision_xgb, label=f'XGBoost (AP = {ap_xgb:.3f})')

plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Comparação Curva Precision-Recall - sem variável Qtde de Parcelas')
plt.legend()
plt.show()

# Tabela Comparativa Final

comparison = pd.DataFrame({
    'Modelo': ['Árvore', 'Random Forest', 'XGBoost'],
    'Accuracy': [
        accuracy_score(y_test, tree_baseline.predict(X_test)),
        accuracy_score(y_test, y_pred_rf),
        accuracy_score(y_test, y_pred_xgb)
    ],
    
    'Recall_Cancelado': [
        recall_score(y_test, tree_baseline.predict(X_test), pos_label=1),
        recall_score(y_test, y_pred_rf, pos_label=1),
        recall_score(y_test, y_pred_xgb, pos_label=1)
    ],
    'Precision_Cancelado': [
        precision_score(y_test, tree_baseline.predict(X_test), pos_label=1),
        precision_score(y_test, y_pred_rf, pos_label=1),
        precision_score(y_test, y_pred_xgb, pos_label=1)
    ],
    'AUC': [auc_tree, auc_rf, auc_xgb]
})

comparison

#%% COMPARAÇÕES DOS MODELOS - mc em uma única imagem

def cm_padrao(y_true, y_pred):
    """
    Retorna matriz no padrão:
    linhas = Predito
    colunas = Real
    ordem = [1 (Cancelado), 0 (Quitado)]
    """
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[1, 0]
    )
    return cm.T

# Predicts
y_pred_tree = best_tree.predict(X_test)
y_pred_rf = best_rf.predict(X_test)
y_pred_xgb = best_xgb.predict(X_test)

# Gerando as matrizes novamente

cm_tree = cm_padrao(y_test, y_pred_tree)
cm_rf   = cm_padrao(y_test, y_pred_rf)
cm_xgb  = cm_padrao(y_test, y_pred_xgb)

fig, axs = plt.subplots(1, 3, figsize=(18, 5))

sns.heatmap(
    cm_tree,
    annot=True,
    fmt='d',
    cmap='Blues',
    ax=axs[0],
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']
)
axs[0].set_title('Árvore de Decisão sem variável Qtde de Parcelas')

sns.heatmap(
    cm_rf,
    annot=True,
    fmt='d',
    cmap='Greens',
    ax=axs[1],
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']
)
axs[1].set_title('Random Forest sem variável Qtde de Parcelas')

sns.heatmap(
    cm_xgb,
    annot=True,
    fmt='d',
    cmap='Oranges',
    ax=axs[2],
    xticklabels=['Sim (Cancelado)', 'Não (Quitado)'],
    yticklabels=['Sim (Cancelado)', 'Não (Quitado)']
)
axs[2].set_title('XGBoost sem variável Qtde de Parcelas')

for ax in axs:
    ax.set_xlabel('Observado (Real)')
    ax.set_ylabel('Predito (Modelo)')

plt.tight_layout()
plt.show()

#%% Curva ROC sobrepostas

plt.figure(figsize=(10, 7))

plt.plot(fpr_tree, tpr_tree, label=f'Árvore de Decisão (AUC={auc_tree:.3f})')
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC={auc_rf:.3f})')
plt.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC={auc_xgb:.3f})')

plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)

plt.xlabel('1 - Especificidade')
plt.ylabel('Sensibilidade')
plt.title('Curva ROC – Comparação de Modelos sem variável Qtde de Parcelas')
plt.legend()
plt.show()

#%% Barplot

def calcular_metricas(y_true, y_pred, y_prob):
    """
    Classe positiva = 1 (Cancelado)
    Classe negativa = 0 (Quitado)
    """

    # Matriz padrão: linhas = Real, colunas = Previsto
    cm = confusion_matrix(y_true, y_pred, labels=[1, 0])

    # Extração explícita
    TP = cm[0, 0]
    FN = cm[0, 1]
    FP = cm[1, 0]
    TN = cm[1, 1]

    sensibilidade = TP / (TP + FN)
    especificidade = TN / (TN + FP)

    precisao = precision_score(y_true, y_pred, pos_label=1)
    f1 = f1_score(y_true, y_pred, pos_label=1)
    auc = roc_auc_score(y_true, y_prob)

    return sensibilidade, especificidade, precisao, f1, auc

# Predicts

#Árvore de Decisão
tree_pred_test = best_tree.predict(X_test)
tree_prob_test = best_tree.predict_proba(X_test)[:, 1]

#Random Forest
rf_pred_test = best_rf.predict(X_test)
rf_prob_test = best_rf.predict_proba(X_test)[:, 1]

#XGBoost
xgb_pred_test = best_xgb.predict(X_test)
xgb_prob_test = best_xgb.predict_proba(X_test)[:, 1]

# Árvore de Decisão
rec_tree, spec_tree, prec_tree, f1_tree, auc_tree = calcular_metricas(
    y_test,
    tree_pred_test,
    tree_prob_test
)

# Random Forest
rec_rf, spec_rf, prec_rf, f1_rf, auc_rf = calcular_metricas(
    y_test,
    rf_pred_test,
    rf_prob_test
)

# XGBoost
rec_xgb, spec_xgb, prec_xgb, f1_xgb, auc_xgb = calcular_metricas(
    y_test,
    xgb_pred_test,
    xgb_prob_test
)

# Métricas

metrics = pd.DataFrame({
    'Árvore de Decisão': [rec_tree, spec_tree, prec_tree, f1_tree, auc_tree],
    'Random Forest': [rec_rf, spec_rf, prec_rf, f1_rf, auc_rf],
    'XGBoost': [rec_xgb, spec_xgb, prec_xgb, f1_xgb, auc_xgb]
}, index=[
    'Sensibilidade',
    'Especificidade',
    'Precisão',
    'F1',
    'AUC'
])

metrics.plot(kind='bar', figsize=(12,6))
plt.title('Comparação de Métricas – Modelos sem variável Qtde de Parcelas')
plt.xticks(rotation=0)
plt.ylabel('Valor da Métrica')
plt.ylim(0, 1)
plt.show()

#%%----FIM----###########################################################################################################################