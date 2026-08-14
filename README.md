# Predição da inadimplência de parcelamentos de dívidas tributárias — Material Suplementar

Material suplementar do Trabalho de Conclusão de Curso apresentado ao MBA em Data Science e Analytics da USP/Esalq (2026).

**Autor:** Humberto Pinheiro de Oliveira  

**Título do trabalho:** Predição da inadimplência de parcelamentos de dívidas tributárias  

**Instituição:** MBA USP/Esalq — Data Science e Analytics  

## Sobre o trabalho

O estudo desenvolve e avalia modelos preditivos de *machine learning* (Árvore de Decisão, Random Forest e XGBoost) para estimar a probabilidade de cancelamento de parcelamentos tributários de ICMS, a partir de dados históricos da Secretaria da Economia do Estado de Goiás. Os modelos foram organizados em dois grupos de análise — com e sem a variável Quantidade de Parcelas — e o melhor modelo (XGBoost, AUC = 0,869) foi aplicado à carteira ativa para subsidiar réguas de cobrança segmentadas por risco.

## Como citar

> Oliveira, H. P. de. 2026. Predição da inadimplência de parcelamentos de dívidas tributárias. Trabalho de Conclusão de Curso (MBA em Data Science e Analytics) — USP/Esalq, Piracicaba. Material suplementar disponível em: https://github.com/HumbertoDSA/tcc-parcelamentos-icms DOI: \\\[DOI Zenodo, quando gerado].

Um arquivo `CITATION.cff` acompanha o repositório; o GitHub exibe automaticamente o botão "Cite this repository".

## Estrutura do repositório

```
├── figuras/
│   ├── LEGENDAS.md              Legendas completas, fontes e correspondência com o artigo
│   ├── conceituais/             Figuras S1 e S2, citadas no texto do artigo
│   ├── exploratoria/            Análise exploratória (correlação, distribuições, boxplot)
│   ├── modelos_com_variavel/    Modelos com a variável Quantidade de Parcelas
│   ├── modelos_sem_variavel/    Modelos sem a variável Quantidade de Parcelas
│   └── shap/                    Análises de interpretabilidade SHAP (exclusivas do repositório)
├── tabelas/                     Tabelas suplementares (valores atípicos, métricas detalhadas)
├── codigo/                      Scripts de modelagem, avaliação e geração das figuras
├── requirements.txt             Dependências Python
└── CITATION.cff                 Metadados de citação
```

As figuras estão em PNG a 300 dpi. Figuras marcadas com ↔ em `figuras/LEGENDAS.md` correspondem a versões em alta resolução de figuras do artigo; as demais são exclusivas do repositório.

## Correspondência com o artigo

| Grupo no repositório | Remissão no artigo (versão revisada) |
|---|---|
| [`figuras/conceituais/`](figuras/conceituais/) (S1, S2) | Material e Métodos — estruturas conceituais do Random Forest e do Gradient Boosting |
| [`figuras/exploratoria/`](figuras/exploratoria/) | Resultados e Discussão — análise exploratória e descritiva do valor da dívida parcelada |
| [`figuras/modelos_com_variavel/`](figuras/modelos_com_variavel/) | Figuras 3–5 e Tabela 4 — modelos com a variável Quantidade de Parcelas |
| [`figuras/modelos_sem_variavel/`](figuras/modelos_sem_variavel/) | Figuras 6–8 e Tabela 7 — modelos sem a variável Quantidade de Parcelas |
| [`figuras/shap/`](figuras/shap/) | Material complementar de interpretabilidade (ver nota abaixo) |
| [`tabelas/`](tabelas/) | Análise exploratória — tratamento de valores atípicos |
| [`codigo/`](codigo/) | Material e Métodos — fluxo de preparação, otimização e avaliação |

**Nota sobre as análises SHAP:** constituem material complementar de interpretabilidade, não descrito no artigo, disponibilizado para aprofundamento do leitor sobre a contribuição das variáveis nas predições de cada modelo.

## Disponibilidade dos dados

Os dados utilizados no estudo são protegidos por sigilo fiscal (art. 198 do Código Tributário Nacional) e **não podem ser disponibilizados publicamente**. Este repositório não contém nenhum dado que permita a identificação de contribuintes: todas as figuras apresentam informações agregadas, as distribuições de valores utilizam eixos limitados ao percentil 99 e as tabelas de valores atípicos reportam faixas, e não montantes individuais exatos. O código-fonte é disponibilizado para fins de transparência metodológica; a estrutura esperada dos dados de entrada está documentada nos próprios scripts.

## Reprodutibilidade

Ambiente Python 3.10+. Instalação das dependências:

```bash
pip install -r requirements.txt
```

Os scripts em `codigo/` seguem a ordem do fluxo metodológico do artigo: preparação dos dados, otimização de hiperparâmetros via GridSearchCV (validação cruzada estratificada, k = 5, refit orientado ao recall da classe cancelado), avaliação comparativa, análises de interpretabilidade SHAP e aplicação à carteira ativa. Os scripts `fig_s1_random_forest.py` e `fig_s2_gradient_boosting.py` geram as figuras conceituais S1 e S2.

## Licença

O código-fonte é distribuído sob a licença MIT (ver `LICENSE`). As figuras e tabelas suplementares de autoria própria são distribuídas sob CC BY 4.0. A Figura S1 é elaboração própria adaptada de Khozeimeh et al. (2022), com atribuição indicada em `figuras/LEGENDAS.md`.

