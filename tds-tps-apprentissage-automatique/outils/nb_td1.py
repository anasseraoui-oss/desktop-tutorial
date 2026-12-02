from nbhelpers import Carnet, entete

c = Carnet()
c.md(entete("TD 1 : Régression linéaire par la méthode des moindres carrés (MMC)",
            "Tâche de prédiction : trouver la dépendance y = a·x + b"), tag="shot-01_entete")

c.md(r"""
## 1. Rappel théorique

La régression linéaire par paires modélise la relation entre une variable explicative $x$ et une variable
dépendante $y$ :

$$y = a\,x + b + e$$

où $e$ est le résidu (écart aléatoire). La **méthode des moindres carrés** choisit $a$ et $b$ qui minimisent la
somme des carrés des résidus :

$$S(a,b) = \sum_{i=1}^{n} \left(y_i - a x_i - b\right)^2$$

En annulant les dérivées partielles $\partial S/\partial a = 0$ et $\partial S/\partial b = 0$, on obtient le
**système d'équations normales** :

$$\begin{cases} a\sum x_i^2 + b\sum x_i = \sum x_i y_i \\ a\sum x_i + b\,n = \sum y_i \end{cases}$$

Sa résolution (règle de Cramer) donne :

$$a = \frac{n\sum x_i y_i - \sum x_i \sum y_i}{n\sum x_i^2 - \left(\sum x_i\right)^2}, \qquad
b = \frac{\sum y_i - a\sum x_i}{n}$$

Pour juger la qualité de l'ajustement on calcule aussi le coefficient de détermination
$R^2 = 1 - \dfrac{\sum (y_i-\hat y_i)^2}{\sum (y_i-\bar y)^2}$.
""")

c.code(r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.precision", 4)
plt.rcParams["figure.dpi"] = 110
""")

c.md(r"""
## 2. Fonctions de calcul

Les trois exercices utilisent la même démarche ; on l'écrit donc une seule fois :

1. `tableau_parametres` construit le tableau $x_i,\ y_i,\ x_i^2,\ x_i y_i$ et la ligne des sommes ;
2. `moindres_carres` écrit puis résout le système d'équations normales ;
3. `tracer` affiche les points et la droite obtenue.
""")

c.code(r"""
def tableau_parametres(x, y):
    # Tableau des paramètres du calcul avec la ligne des sommes Σ
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    t = pd.DataFrame({"x_i": x, "y_i": y, "x_i²": x**2, "x_i·y_i": x * y},
                     index=pd.RangeIndex(1, len(x) + 1, name="i"))
    t.loc["Σ"] = t.sum()
    return t


def moindres_carres(x, y, afficher=True):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    Sx, Sy, Sxx, Sxy = x.sum(), y.sum(), (x**2).sum(), (x * y).sum()

    # Système :  a·Σx² + b·Σx = Σxy   et   a·Σx + b·n = Σy
    A = np.array([[Sxx, Sx], [Sx, n]])
    B = np.array([Sxy, Sy])
    a, b = np.linalg.solve(A, B)

    y_chap = a * x + b
    r2 = 1 - ((y - y_chap) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    if afficher:
        print(f"n = {n}")
        print(f"Σx = {Sx:.4f}   Σy = {Sy:.4f}   Σx² = {Sxx:.4f}   Σxy = {Sxy:.4f}")
        print("\nSystème d'équations normales :")
        print(f"  {Sxx:10.4f}·a + {Sx:8.4f}·b = {Sxy:10.4f}")
        print(f"  {Sx:10.4f}·a + {n:8d}·b = {Sy:10.4f}")
        det = Sxx * n - Sx**2
        print(f"\nDéterminant Δ = Σx²·n − (Σx)² = {det:.4f}")
        print(f"a = (n·Σxy − Σx·Σy) / Δ = {a:.4f}")
        print(f"b = (Σy − a·Σx) / n     = {b:.4f}")
        print(f"\n➜ Dépendance trouvée :  y = {a:.4f}·x {'+' if b >= 0 else '−'} {abs(b):.4f}")
        print(f"   R² = {r2:.4f}")
    return a, b, r2


def tracer(x, y, a, b, titre, xlabel="x", ylabel="y"):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xx = np.linspace(x.min() - 0.05 * np.ptp(x), x.max() + 0.05 * np.ptp(x), 100)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(x, y, s=45, color="#1f4e79", zorder=3, label="Données observées")
    ax.plot(xx, a * xx + b, color="#c0392b", lw=2,
            label=f"MMC : y = {a:.4f}x {'+' if b >= 0 else '−'} {abs(b):.4f}")
    for xi, yi in zip(x, y):                       # résidus
        ax.plot([xi, xi], [yi, a * xi + b], color="grey", lw=0.8, ls="--")
    ax.set_title(titre)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()
""")

# ---------------------------------------------------------------- Partie 1
c.md(r"""
## 3. Application principale (données du tableau)

| i | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| $x_i$ | −2 | −1 | 0 | 1 | 2 | 3 | 4 | 5 |
| $y_i$ | −11,47 | −7,59 | −4,32 | −0,41 | 3,01 | 6,91 | 10,12 | 14,08 |

### 3.1 Tableau des paramètres du calcul
""")
c.code(r"""
x0 = [-2, -1, 0, 1, 2, 3, 4, 5]
y0 = [-11.47, -7.59, -4.32, -0.41, 3.01, 6.91, 10.12, 14.08]
tableau_parametres(x0, y0)
""", tag="shot-02_tableau_principal")

c.md("### 3.2 Coefficients a et b (résolution du système)")
c.code(r"""
a0, b0, r2_0 = moindres_carres(x0, y0)
""", tag="shot-03_coefficients_principal")

c.md("### 3.3 Graphique de la dépendance")
c.code(r"""
tracer(x0, y0, a0, b0, "Application principale : droite des moindres carrés")
""", tag="shot-04_graphe_principal")

c.md(r"""
### 3.4 Exemple d'application du polynôme et vérification

On utilise le modèle pour prédire $y$ pour des valeurs de $x$ non mesurées, puis on compare nos coefficients avec
ceux de `numpy.polyfit`, qui applique aussi les moindres carrés.
""")
c.code(r"""
for xn in [6, 7, 2.5]:
    print(f"x = {xn:>4} → y prédit = {a0 * xn + b0:8.4f}")

a_np, b_np = np.polyfit(x0, y0, 1)
print(f"\nVérification numpy.polyfit : a = {a_np:.4f}, b = {b_np:.4f}")
""", tag="shot-05_application_principal")

c.md(r"""
**Interprétation.** La pente $a \approx 3{,}63$ indique que $y$ augmente d'environ 3,6 unités quand $x$ augmente
d'une unité. Avec $R^2 \approx 0{,}9997$, la droite explique presque toute la variance : la relation est
quasiment linéaire.
""")

# ---------------------------------------------------------------- Exercice 1
c.md(r"""
## 4. Exercice 1 : production moyenne par travailleur et chiffre d'affaires

$x$ : chiffre d'affaires (milliers de roubles) ; $y$ : production moyenne par travailleur (milliers de roubles).
L'énoncé parle de 20 magasins mais le tableau fourni n'en contient que **12** : on travaille avec ces 12 mesures.
""")
c.code(r"""
x1 = [10, 14, 21, 23, 27, 32, 39, 45, 55, 61, 62, 68]
y1 = [3.8, 4.8, 5.9, 6.1, 6.2, 6.3, 6.6, 7.4, 8.5, 9.7, 10.5, 12.4]
tableau_parametres(x1, y1)
""", tag="shot-06_tableau_ex1")
c.code(r"""
a1, b1, r2_1 = moindres_carres(x1, y1)
""", tag="shot-07_coefficients_ex1")
c.code(r"""
tracer(x1, y1, a1, b1, "Exercice 1 : production par travailleur en fonction du chiffre d'affaires",
       "Chiffre d'affaires x (milliers de roubles)", "Production par travailleur y (milliers de roubles)")
""", tag="shot-08_graphe_ex1")
c.code(r"""
for xn in [50, 75, 100]:
    print(f"Chiffre d'affaires = {xn:>3} → production prédite = {a1 * xn + b1:.3f} milliers de roubles")
""")
c.md(r"""
**Interprétation.** Chaque millier de roubles de chiffre d'affaires supplémentaire augmente la production par
travailleur d'environ 0,12 millier de roubles. L'ordonnée $b \approx 2{,}80$ est la production estimée pour un
chiffre d'affaires nul (valeur théorique, hors du domaine observé). $R^2 \approx 0{,}92$ : bon ajustement linéaire,
même si les derniers magasins montrent une légère accélération.
""")

# ---------------------------------------------------------------- Exercice 2
c.md(r"""
## 5. Exercice 2 : salaire mensuel et rotation du personnel

$X$ : niveau du salaire mensuel ; $Y$ : nombre de travailleurs ayant démissionné dans l'année (5 entreprises).
""")
c.code(r"""
x2 = [100, 150, 200, 250, 300]
y2 = [60, 35, 20, 20, 15]
tableau_parametres(x2, y2)
""", tag="shot-09_tableau_ex2")
c.code(r"""
a2, b2, r2_2 = moindres_carres(x2, y2)
""", tag="shot-10_coefficients_ex2")
c.code(r"""
tracer(x2, y2, a2, b2, "Exercice 2 : démissions en fonction du salaire mensuel",
       "Salaire mensuel X", "Nombre de démissions Y")
""", tag="shot-11_graphe_ex2")
c.code(r"""
for xn in [175, 225]:
    print(f"Salaire = {xn} → démissions prédites ≈ {a2 * xn + b2:.1f}")
print(f"Salaire annulant les démissions (extrapolation) : X = {-b2 / a2:.0f}")
""")
c.md(r"""
**Interprétation.** La pente est négative ($a = -0{,}21$, $b = 72$) : une hausse de 100 unités du salaire réduit les
démissions d'environ 21 personnes par an. $R^2 \approx 0{,}82$ : la tendance est nette, mais les points montrent une
courbure (forte baisse puis palier), donc un modèle non linéaire (hyperbolique ou exponentiel) serait plus adapté.
L'extrapolation à $X \approx 343$ (zéro démission) n'a pas de sens pratique.
""")

c.md(r"""
## 6. Synthèse
""")
c.code(r"""
synthese = pd.DataFrame({
    "Jeu de données": ["Application principale", "Exercice 1 (magasins)", "Exercice 2 (salaires)"],
    "n": [len(x0), len(x1), len(x2)],
    "a": [a0, a1, a2],
    "b": [b0, b1, b2],
    "R²": [r2_0, r2_1, r2_2],
}).set_index("Jeu de données")
synthese
""", tag="shot-12_synthese")
c.md(r"""
**Conclusion.** La méthode des moindres carrés ramène la recherche de la droite $y=ax+b$ à un système linéaire
$2\times2$ construit avec quatre sommes ($\sum x$, $\sum y$, $\sum x^2$, $\sum xy$). Les coefficients calculés à la
main sont identiques à ceux de `numpy.polyfit`. Le $R^2$ permet de juger si le modèle linéaire suffit : excellent
pour l'application principale, bon pour l'exercice 1, et seulement moyen pour l'exercice 2, où la relation est
plutôt non linéaire.
""")

c.ecrire("td1_regression_mmc/TD1_Regression_MMC.ipynb")
