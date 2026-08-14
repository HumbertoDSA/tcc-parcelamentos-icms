# -*- coding: utf-8 -*-
"""Figura S2 - Estrutura conceitual do algoritmo Gradient Boosting [XGBoost].

Elaboração própria. Diagrama conceitual: construção sequencial de árvores,
em que cada árvore aprende com os resíduos (erros) da etapa anterior, e a
predição final combina as contribuições ponderadas de todas as árvores.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

AZUL = "#1f4e79"
AZUL_CLARO = "#d6e4f0"
VERDE = "#2e7d32"
CINZA = "#555555"
LARANJA = "#e65100"
VERMELHO = "#b71c1c"

fig, ax = plt.subplots(figsize=(13, 6.8), dpi=200)
ax.set_xlim(0, 13)
ax.set_ylim(0, 6.8)
ax.axis("off")


def caixa(x, y, w, h, texto, fc, ec, fs=11, bold=True, tc="black"):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                       fc=fc, ec=ec, lw=1.6)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal", color=tc)


def seta(x1, y1, x2, y2, cor=CINZA, lw=1.8, estilo="-|>", curva=0.0):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=estilo,
                        mutation_scale=16, lw=lw, color=cor,
                        connectionstyle=f"arc3,rad={curva}")
    ax.add_patch(a)


def arvore(cx, cy, cor=VERDE, r=0.15, dx=0.40, dy=0.52):
    raiz = (cx, cy)
    n2 = [(cx - dx, cy - dy), (cx + dx, cy - dy)]
    n3 = [(cx - 1.5 * dx, cy - 2 * dy), (cx - 0.5 * dx, cy - 2 * dy),
          (cx + 0.5 * dx, cy - 2 * dy), (cx + 1.5 * dx, cy - 2 * dy)]
    for (px, py) in n2:
        ax.plot([raiz[0], px], [raiz[1], py], color=cor, lw=1.3, zorder=1)
    for i, (px, py) in enumerate(n3):
        pai = n2[0] if i < 2 else n2[1]
        ax.plot([pai[0], px], [pai[1], py], color=cor, lw=1.3, zorder=1)
    for (px, py) in [raiz] + n2 + n3:
        ax.add_patch(Circle((px, py), r, fc="white", ec=cor, lw=1.5, zorder=2))


# ---------------- base de dados ----------------
caixa(0.35, 4.6, 1.9, 0.8, "Base de dados\nde treinamento", AZUL_CLARO, AZUL, fs=10.5)

# ---------------- sequência de árvores ----------------
xs = [3.6, 6.5, 9.4]
titulos = ["Árvore 1", "Árvore 2", "Árvore m"]
for i, (x, t) in enumerate(zip(xs, titulos)):
    ax.text(x, 5.75, t, ha="center", fontsize=12, fontweight="bold", color=VERDE)
    arvore(x, 5.35)
    # resíduos para a próxima árvore
    if i < len(xs) - 1:
        seta(x + 0.75, 4.7, x + 2.1, 4.7, cor=VERMELHO, curva=0.0)
        ax.text(x + 1.42, 4.92, "resíduos\n(erros)", ha="center",
                fontsize=9, color=VERMELHO, style="italic")

ax.text(8.35, 5.3, "...", fontsize=22, color=CINZA, ha="center", va="center")
seta(2.3, 5.0, 2.75, 5.15)

# ---------------- contribuições ponderadas ----------------
for x in xs:
    seta(x, 4.15, x, 3.15, cor=CINZA)
ax.text(3.6, 2.85, "γ\u2081·h\u2081(x)", ha="center", fontsize=11, color=CINZA)
ax.text(6.5, 2.85, "γ\u2082·h\u2082(x)", ha="center", fontsize=11, color=CINZA)
ax.text(9.4, 2.85, "γ\u2098·h\u2098(x)", ha="center", fontsize=11, color=CINZA)
ax.text(5.05, 2.85, "+", ha="center", fontsize=15, color=CINZA)
ax.text(7.95, 2.85, "+  ...  +", ha="center", fontsize=13, color=CINZA)

# ---------------- soma e predição ----------------
caixa(4.6, 1.35, 3.8, 0.75, "Combinação aditiva\ndas contribuições", AZUL_CLARO, AZUL, fs=11)
for x in xs:
    seta(x, 2.65, 6.5, 2.15)
caixa(9.6, 1.35, 2.7, 0.75, "Predição final", "#fdeada", LARANJA, fs=12)
seta(8.45, 1.72, 9.55, 1.72, cor=LARANJA)

# ---------------- anotação do aprendizado sequencial ----------------
ax.text(6.5, 0.68,
        "Cada árvore é ajustada sequencialmente para corrigir os erros residuais das anteriores.",
        ha="center", fontsize=10, color=CINZA, style="italic")

ax.text(0.15, 6.5, "Figura S2. Estrutura conceitual do algoritmo Gradient Boosting [XGBoost]",
        fontsize=13, fontweight="bold", color="black")
ax.text(0.15, 0.12, "Fonte: elaboração própria (2026).",
        fontsize=9.5, color=CINZA)

plt.tight_layout()
plt.savefig("/dados/figura_S2_gradient_boosting.png",
            dpi=200, bbox_inches="tight", facecolor="white")
print("S2 ok")
