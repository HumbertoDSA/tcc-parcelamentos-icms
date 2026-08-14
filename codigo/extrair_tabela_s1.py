# -*- coding: utf-8 -*-
"""Extração automática da Tabela S1 - Caracterização dos valores atípicos.

Lê o dataset original do estudo, identifica os valores atípicos do valor da
dívida parcelada (acima do percentil configurado), agrega os resultados em
faixas e gera a tabela suplementar em xlsx e em Markdown.

Regras de sigilo fiscal embutidas (art. 198 do CTN):
- Nenhum valor individual é reportado (sem mínimo, máximo ou casos únicos);
- Faixas com menos de N_MINIMO parcelamentos são agregadas à faixa vizinha;
- Medianas são arredondadas para 2 algarismos significativos.

Uso:
    python extrair_tabela_s1.py
"""
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

# ============================================================
# CONFIGURAÇÃO - ajustar conforme o dataset original
# ============================================================
CAMINHO_DATASET = "dados/nome_arquivo.csv"   # csv ou xlsx
COL_VALOR = "Valor_da_Divida_Parcelada"             # valor da dívida parcelada
COL_SITUACAO = "Cancelado"                          # situação do parcelamento
VALOR_CANCELADO = 1                                 # rótulo da classe cancelado
COL_DIVIDA_ATIVA = "Divida_Ativa"                   # indicador de dívida ativa
VALOR_DIVIDA_ATIVA_SIM = 1                          # rótulo/valor que indica inscrição
COL_QTDE_PARCELAS = "Qtde_De_Parcelas"              # quantidade de parcelas

PERCENTIL = 0.99          # limiar de valores atípicos
N_FAIXAS = 4              # nº de faixas na cauda (por quantis internos)
LIMITES_MANUAIS = None    # ex.: [5e6, 20e6, 50e6, 100e6] para faixas fixas;
                          # None usa quantis automáticos da cauda
N_MINIMO = 5              # supressão: faixa com n < N_MINIMO é agregada à vizinha

ARQ_XLSX = "tabela_S1_valores_atipicos.xlsx"
ARQ_MD = "tabela_S1_valores_atipicos.md"
# ============================================================

AZUL = "1F4E79"
CINZA = "F2F2F2"
_fina = Side(style="thin", color="999999")
BORDA = Border(left=_fina, right=_fina, top=_fina, bottom=_fina)
FONTE = "Times New Roman"


def arred_2sig(x):
    """Arredonda para 2 algarismos significativos (proteção de sigilo)."""
    if x == 0 or not np.isfinite(x):
        return 0.0
    from math import floor, log10
    return round(x, -int(floor(log10(abs(x)))) + 1)


def fmt_brl(x):
    """Formata número no padrão brasileiro (ponto de milhar, sem decimais)."""
    return f"{x:,.0f}".replace(",", ".")


def carregar(caminho):
    if caminho.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(caminho)
    else:
        df = pd.read_csv(caminho)
    obrigatorias = [COL_VALOR, COL_SITUACAO, COL_DIVIDA_ATIVA, COL_QTDE_PARCELAS]
    faltantes = [c for c in obrigatorias if c not in df.columns]
    if faltantes:
        raise KeyError(
            f"Colunas não encontradas no dataset: {faltantes}. "
            f"Ajuste a seção CONFIGURAÇÃO. Colunas disponíveis: {list(df.columns)}"
        )
    return df


def definir_faixas(cauda, limiar):
    """Define os limites das faixas da cauda (manuais ou por quantis)."""
    if LIMITES_MANUAIS:
        limites = sorted(set(LIMITES_MANUAIS))
    else:
        qs = np.linspace(0, 1, N_FAIXAS + 1)[1:-1]
        limites = sorted(set(arred_2sig(v) for v in cauda[COL_VALOR].quantile(qs)))
    bordas = [cauda[COL_VALOR].min() - 1] + limites + [cauda[COL_VALOR].max() + 1]
    ini_cauda = fmt_brl(arred_2sig(limiar))  # limiar aproximado do p99
    rotulos = []
    for i in range(len(bordas) - 1):
        primeiro = i == 0
        ultimo = i == len(bordas) - 2
        if primeiro and ultimo:
            rotulos.append(f"Acima de {ini_cauda}")
        elif primeiro:
            rotulos.append(f"{ini_cauda} a {fmt_brl(bordas[i + 1])}")
        elif ultimo:
            rotulos.append(f"Acima de {fmt_brl(bordas[i])}")
        else:
            rotulos.append(f"{fmt_brl(bordas[i])} a {fmt_brl(bordas[i + 1])}")
    return bordas, rotulos


def agregar_faixas(cauda, df, bordas, rotulos):
    """Agrega a cauda por faixa e aplica a regra de supressão (n >= N_MINIMO)."""
    cauda = cauda.copy()
    cauda["faixa"] = pd.cut(cauda[COL_VALOR], bins=bordas, labels=rotulos)
    valor_total_carteira = df[COL_VALOR].sum()
    n_carteira = len(df)

    linhas = []
    for rot in rotulos:
        g = cauda[cauda["faixa"] == rot]
        if len(g) == 0:
            continue
        linhas.append({
            "faixa": rot,
            "n": len(g),
            "pct_contratos": 100 * len(g) / n_carteira,
            "pct_valor": 100 * g[COL_VALOR].sum() / valor_total_carteira,
            "tx_cancel": 100 * (g[COL_SITUACAO] == VALOR_CANCELADO).mean(),
        })

    # supressão: agrega faixas pequenas à vizinha anterior (ou seguinte, se for a 1ª)
    i = 0
    while i < len(linhas):
        if linhas[i]["n"] < N_MINIMO and len(linhas) > 1:
            alvo = i - 1 if i > 0 else i + 1
            a, b = linhas[alvo], linhas[i]
            n_tot = a["n"] + b["n"]
            a["tx_cancel"] = (a["tx_cancel"] * a["n"] + b["tx_cancel"] * b["n"]) / n_tot
            a["n"] = n_tot
            a["pct_contratos"] += b["pct_contratos"]
            a["pct_valor"] += b["pct_valor"]
            ini = a["faixa"].split(" a ")[0].replace("Até ", "")
            a["faixa"] = f"{ini} ou mais" if "Acima" in b["faixa"] else f"{ini} a {b['faixa'].split(' a ')[-1]}"
            print(f"[sigilo] Faixa com n < {N_MINIMO} agregada à vizinha: {b['faixa']}")
            linhas.pop(i)
        else:
            i += 1
    return linhas


def comparar_grupos(df, limiar):
    """Monta a comparação atípicos vs demais vs carteira completa."""
    grupos = {
        f"Atípicos (> p{int(PERCENTIL * 100)})": df[df[COL_VALOR] > limiar],
        f"Demais (≤ p{int(PERCENTIL * 100)})": df[df[COL_VALOR] <= limiar],
        "Carteira completa": df,
    }
    valor_total = df[COL_VALOR].sum()
    ind = {}
    for nome, g in grupos.items():
        ind[nome] = {
            "Nº de parcelamentos": len(g),
            "% do valor total da carteira": round(100 * g[COL_VALOR].sum() / valor_total, 1),
            "Mediana do valor da dívida (R$, aprox.)": fmt_brl(arred_2sig(g[COL_VALOR].median())),
            "Taxa de cancelamento (%)": round(100 * (g[COL_SITUACAO] == VALOR_CANCELADO).mean(), 1),
            "% inscritos em dívida ativa": round(100 * (g[COL_DIVIDA_ATIVA] == VALOR_DIVIDA_ATIVA_SIM).mean(), 1),
            "Mediana da quantidade de parcelas": g[COL_QTDE_PARCELAS].median(),
        }
    return ind


def _cabecalho(ws, linha, textos):
    for j, c in enumerate(textos, start=1):
        cel = ws.cell(row=linha, column=j, value=c)
        cel.font = Font(name=FONTE, bold=True, color="FFFFFF", size=10)
        cel.fill = PatternFill("solid", fgColor=AZUL)
        cel.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
        cel.border = BORDA


def gravar_xlsx(linhas, comp, limiar):
    wb = Workbook()
    ws = wb.active
    ws.title = "Caracterizacao"
    ws["A1"] = "Tabela S1. Caracterização dos valores atípicos do valor da dívida parcelada"
    ws["A1"].font = Font(name=FONTE, bold=True, size=12)
    ws["A2"] = (f"Critério de identificação: valores acima do percentil {int(PERCENTIL * 100)} "
                f"da distribuição (R$ {fmt_brl(arred_2sig(limiar))}, aproximadamente)")
    ws["A2"].font = Font(name=FONTE, italic=True, size=10)

    _cabecalho(ws, 4, ["Faixa de valor da dívida parcelada (R$)", "Nº de parcelamentos",
                       "% da carteira (contratos)", "% do valor total da carteira",
                       "Taxa de cancelamento na faixa (%)"])
    r = 5
    for ln in linhas:
        vals = [ln["faixa"], ln["n"], round(ln["pct_contratos"], 2),
                round(ln["pct_valor"], 1), round(ln["tx_cancel"], 1)]
        for j, v in enumerate(vals, start=1):
            cel = ws.cell(row=r, column=j, value=v)
            cel.font = Font(name=FONTE, size=10)
            cel.border = BORDA
        r += 1
    ws.cell(row=r, column=1, value=f"Total (acima do p{int(PERCENTIL * 100)})")
    ws.cell(row=r, column=2, value=f"=SUM(B5:B{r - 1})")
    ws.cell(row=r, column=3, value=f"=SUM(C5:C{r - 1})")
    ws.cell(row=r, column=4, value=f"=SUM(D5:D{r - 1})")
    for j in range(1, 6):
        cel = ws.cell(row=r, column=j)
        cel.font = Font(name=FONTE, bold=True, size=10)
        cel.fill = PatternFill("solid", fgColor=CINZA)
        cel.border = BORDA
    ws.cell(row=r + 2, column=1, value="Fonte: resultados originais da pesquisa").font = \
        Font(name=FONTE, size=9)
    ws.column_dimensions["A"].width = 38
    for col in "BCDE":
        ws.column_dimensions[col].width = 18

    ws2 = wb.create_sheet("Comparacao")
    ws2["A1"] = "Tabela S1b. Comparação entre valores atípicos e demais parcelamentos"
    ws2["A1"].font = Font(name=FONTE, bold=True, size=12)
    nomes = list(comp.keys())
    _cabecalho(ws2, 3, ["Indicador"] + nomes)
    indicadores = list(next(iter(comp.values())).keys())
    for i, ind in enumerate(indicadores, start=4):
        ws2.cell(row=i, column=1, value=ind).font = Font(name=FONTE, size=10)
        ws2.cell(row=i, column=1).border = BORDA
        for j, nome in enumerate(nomes, start=2):
            cel = ws2.cell(row=i, column=j, value=comp[nome][ind])
            cel.font = Font(name=FONTE, size=10)
            cel.border = BORDA
    ws2.cell(row=len(indicadores) + 5, column=1,
             value="Fonte: resultados originais da pesquisa").font = Font(name=FONTE, size=9)
    ws2.column_dimensions["A"].width = 40
    for col in "BCD":
        ws2.column_dimensions[col].width = 20

    wb.save(ARQ_XLSX)


def gravar_md(linhas, comp, limiar):
    md = ["# Tabela S1. Caracterização dos valores atípicos do valor da dívida parcelada", ""]
    md.append(f"Critério: valores acima do percentil {int(PERCENTIL * 100)} "
              f"(R$ {fmt_brl(arred_2sig(limiar))}, aproximadamente).")
    md.append("")
    md.append("| Faixa de valor (R$) | Nº de parcelamentos | % da carteira (contratos) | "
              "% do valor total | Taxa de cancelamento (%) |")
    md.append("|---|---|---|---|---|")
    for ln in linhas:
        md.append(f"| {ln['faixa']} | {ln['n']} | {ln['pct_contratos']:.2f} | "
                  f"{ln['pct_valor']:.1f} | {ln['tx_cancel']:.1f} |")
    md += ["", "## Tabela S1b. Atípicos vs demais parcelamentos", ""]
    nomes = list(comp.keys())
    md.append("| Indicador | " + " | ".join(nomes) + " |")
    md.append("|---|" + "---|" * len(nomes))
    for ind in next(iter(comp.values())).keys():
        md.append(f"| {ind} | " + " | ".join(str(comp[n][ind]) for n in nomes) + " |")
    md += ["", "Fonte: resultados originais da pesquisa."]
    with open(ARQ_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md))


def main():
    df = carregar(CAMINHO_DATASET)
    df = df[df[COL_VALOR].notna() & (df[COL_VALOR] > 0)].copy()
    limiar = df[COL_VALOR].quantile(PERCENTIL)
    cauda = df[df[COL_VALOR] > limiar]
    print(f"Carteira: {len(df)} parcelamentos | "
          f"Atípicos (> p{int(PERCENTIL * 100)}): {len(cauda)}")

    bordas, rotulos = definir_faixas(cauda, limiar)
    linhas = agregar_faixas(cauda, df, bordas, rotulos)
    comp = comparar_grupos(df, limiar)

    gravar_xlsx(linhas, comp, limiar)
    gravar_md(linhas, comp, limiar)
    print(f"Gerados: {ARQ_XLSX} e {ARQ_MD}")


if __name__ == "__main__":
    main()
