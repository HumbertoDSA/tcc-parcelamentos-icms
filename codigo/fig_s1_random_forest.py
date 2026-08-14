# -*- coding: utf-8 -*-
"""Figura S1 - Funcionamento geral do algoritmo Random Forest.

Elaboração própria. Diagrama conceitual: base de dados -> amostras
bootstrap -> árvores independentes -> votação majoritária -> classe final.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

AZUL = "#1f4e79"      # caixas principais
AZUL_CLARO = "#d6e4f0"
VERDE = "#2e7d32"     # árvores
VERDE_CLARO = "#e3f2e6"
CINZA = "#555555"
LARANJA = "#e65100"

fig, ax = plt.subplots(figsize=(13, 7.5), dpi=200)
ax.set_xlim(0, 13)
ax.set_ylim(0, 7.95)
ax.axis("off")


def caixa(x, y, w, h, texto, fc, ec, fs=12, bold=True, tc="black"):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                       fc=fc, ec=ec, lw=1.6)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal", color=tc)


def seta(x1, y1, x2, y2, cor=CINZA, lw=1.8):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                        mutation_scale=16, lw=lw, color=cor)
    ax.add_patch(a)


def arvore(cx, cy, cor=VERDE, r=0.16, dx=0.42, dy=0.55):
    """Desenha uma arvorezinha estilizada de 7 nós (3 níveis)."""
    raiz = (cx, cy)
    n2 = [(cx - dx, cy - dy), (cx + dx, cy - dy)]
    n3 = [(cx - 1.5 * dx, cy - 2 * dy), (cx - 0.5 * dx, cy - 2 * dy),
          (cx + 0.5 * dx, cy - 2 * dy), (cx + 1.5 * dx, cy - 2 * dy)]
    for (px, py) in n2:
        ax.plot([raiz[0], px], [raiz[1], py], color=cor, lw=1.4, zorder=1)
    for i, (px, py) in enumerate(n3):
        pai = n2[0] if i < 2 else n2[1]
        ax.plot([pai[0], px], [pai[1], py], color=cor, lw=1.4, zorder=1)
    for (px, py) in [raiz] + n2 + n3:
        ax.add_patch(Circle((px, py), r, fc="white", ec=cor, lw=1.6, zorder=2))


# ---------------- topo: base de dados ----------------
caixa(5.1, 6.55, 2.8, 0.75, "Base de dados\nde treinamento", AZUL_CLARO, AZUL, fs=12)

# ---------------- amostras bootstrap ----------------
xs = [1.3, 4.05, 6.8, 10.35]
rotulos = ["Amostra\nbootstrap 1", "Amostra\nbootstrap 2",
           "Amostra\nbootstrap 3", "Amostra\nbootstrap n"]
for x, rot in zip(xs, rotulos):
    caixa(x, 5.15, 1.9, 0.75, rot, "white", AZUL, fs=10.5, bold=False)
    seta(6.5, 6.5, x + 0.95, 5.98)

ax.text(9.6, 5.5, "...", fontsize=22, color=CINZA, ha="center", va="center")

# ---------------- árvores ----------------
for x in xs:
    arvore(x + 0.95, 4.35)
    seta(x + 0.95, 5.1, x + 0.95, 4.58)
    ax.text(x + 0.95, 2.85, "Árvore de decisão", ha="center",
            fontsize=10, color=VERDE, style="italic")
ax.text(9.6, 3.9, "...", fontsize=22, color=CINZA, ha="center", va="center")

# ---------------- predições individuais ----------------
preds = ["Classe A", "Classe B", "Classe A", "Classe A"]
for x, pr in zip(xs, preds):
    caixa(x + 0.25, 2.05, 1.4, 0.55, pr, VERDE_CLARO, VERDE, fs=10, bold=False)
    seta(x + 0.95, 2.72, x + 0.95, 2.68)
    seta(x + 0.95, 2.7, x + 0.95, 2.65)

# ---------------- votação ----------------
caixa(4.9, 0.95, 3.2, 0.7, "Votação majoritária", AZUL_CLARO, AZUL, fs=12)
for x in xs:
    seta(x + 0.95, 2.0, 6.5, 1.72)

# ---------------- resultado ----------------
caixa(9.0, 0.95, 2.6, 0.7, "Classificação final", "#fdeada", LARANJA, fs=12)
seta(8.15, 1.3, 8.95, 1.3, cor=LARANJA)

ax.text(0.15, 7.72, "Figura S1. Funcionamento geral do algoritmo Random Forest",
        fontsize=13, fontweight="bold", color="black")
ax.text(0.15, 0.2, "Fonte: elaboração própria (2026), adaptada de Khozeimeh et al. (2022).",
        fontsize=9.5, color=CINZA)

plt.tight_layout()
plt.savefig("/dados/figura_S1_random_forest.png",
            dpi=200, bbox_inches="tight", facecolor="white")
print("S1 ok")
