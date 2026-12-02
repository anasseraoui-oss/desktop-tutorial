from nbhelpers import Carnet, entete

c = Carnet()
c.md(entete("TD 2 : Régression linéaire et coefficient de corrélation",
            "Tâche de prédiction : variance, covariance, corrélation et dépendance y = a·x + b"),
     tag="shot-01_entete")

c.md(r"""
## 1. Rappel théorique

On cherche toujours la dépendance $y = a x + b$, mais cette fois les coefficients s'expriment avec les
**moments statistiques** (moyennes, variance, covariance). Les barres désignent des moyennes arithmétiques
($\overline{XY} = \frac1n\sum x_i y_i$, $\overline{X^2} = \frac1n\sum x_i^2$, …).

| Grandeur | Formule |
|---|---|
| Variance de X | $V(X) = \overline{X^2} - \bar X^2$ |
| Variance de Y | $V(Y) = \overline{Y^2} - \bar Y^2$ |
| Covariance | $\mathrm{Cov}(X;Y) = \overline{XY} - \bar X\cdot\bar Y$ |
| Pente | $a = \dfrac{\mathrm{Cov}(X;Y)}{V(X)} = \dfrac{\overline{XY} - \bar X\,\bar Y}{\overline{X^2} - \bar X^2}$ |
| Ordonnée à l'origine | $b = \bar Y - a\,\bar X$ |
| Coefficient de corrélation | $r = \dfrac{\mathrm{Cov}(X;Y)}{\sigma(X)\,\sigma(Y)} = \dfrac{\overline{XY} - \bar X\,\bar Y}{\sqrt{(\overline{X^2}-\bar X^2)(\overline{Y^2}-\bar Y^2)}}$ |

Ces formules sont équivalentes au système d'équations normales du TD 1
($a\sum x_i^2 + b\sum x_i = \sum x_i y_i$ ; $a\sum x_i + bn = \sum y_i$) : il suffit de diviser chaque équation par $n$.

Le coefficient $r \in [-1, 1]$ mesure la **force** et le **sens** de la liaison linéaire :
$|r| \geq 0{,}9$ très forte, $0{,}7 \leq |r| < 0{,}9$ forte, $0{,}5 \leq |r| < 0{,}7$ moyenne, en dessous faible.
$r^2$ est le coefficient de détermination (part de la variance de $Y$ expliquée par $X$).
""")

c.code(r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.precision", 4)
plt.rcParams["figure.dpi"] = 110
""")

c.md("## 2. Fonctions de calcul")
c.code(r"""
def tableau_parametres(x, y):
    # Tableau x, y, x², y², xy, avec les lignes Σ (sommes) et moyenne (barre)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    t = pd.DataFrame({"x_i": x, "y_i": y, "x_i²": x**2, "y_i²": y**2, "x_i·y_i": x * y},
                     index=pd.RangeIndex(1, len(x) + 1, name="i"))
    somme = t.sum()
    t.loc["Σ"] = somme
    t.loc["Moyenne"] = somme / len(x)
    return t


def methode_correlation(x, y, afficher=True):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    mx, my = x.mean(), y.mean()
    mxy, mx2, my2 = (x * y).mean(), (x**2).mean(), (y**2).mean()

    vx = mx2 - mx**2                 # V(X)
    vy = my2 - my**2                 # V(Y)
    cov = mxy - mx * my              # Cov(X;Y)
    a = cov / vx
    b = my - a * mx
    r = cov / np.sqrt(vx * vy)

    if afficher:
        print(f"n = {n}")
        print(f"X̄ = {mx:.4f}    Ȳ = {my:.4f}")
        print(f"XY‾ = {mxy:.4f}    X²‾ = {mx2:.4f}    Y²‾ = {my2:.4f}")
        print(f"\nV(X) = X²‾ − X̄²       = {vx:.4f}     σ(X) = {np.sqrt(vx):.4f}")
        print(f"V(Y) = Y²‾ − Ȳ²       = {vy:.4f}     σ(Y) = {np.sqrt(vy):.4f}")
        print(f"Cov(X;Y) = XY‾ − X̄·Ȳ = {cov:.4f}")
        print(f"\na = Cov(X;Y) / V(X) = {a:.4f}")
        print(f"b = Ȳ − a·X̄          = {b:.4f}")
        print(f"r = Cov / (σX·σY)    = {r:.4f}      r² = {r**2:.4f}")
        print(f"\n➜ Dépendance :  y = {a:.4f}·x {'+' if b >= 0 else '−'} {abs(b):.4f}")
        print(f"➜ Liaison linéaire {force(r)} et {'positive' if r > 0 else 'négative'}")
    return dict(a=a, b=b, r=r, vx=vx, vy=vy, cov=cov, mx=mx, my=my)


def force(r):
    r = abs(r)
    if r >= 0.9:
        return "très forte"
    if r >= 0.7:
        return "forte"
    if r >= 0.5:
        return "moyenne"
    return "faible"


def verifier_systeme(x, y, res):
    # Vérifie que (a, b) satisfait le système d'équations normales du TD 1
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    a, b, n = res["a"], res["b"], len(x)
    g1, d1 = a * (x**2).sum() + b * x.sum(), (x * y).sum()
    g2, d2 = a * x.sum() + b * n, y.sum()
    print(f"Équation 1 : a·Σx² + b·Σx = {g1:.4f}   |   Σxy = {d1:.4f}")
    print(f"Équation 2 : a·Σx  + b·n  = {g2:.4f}   |   Σy  = {d2:.4f}")
    print(f"np.corrcoef → r = {np.corrcoef(x, y)[0, 1]:.4f}")


def tracer(x, y, res, titre, xlabel="x", ylabel="y"):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    a, b, r = res["a"], res["b"], res["r"]
    xx = np.linspace(x.min() - 0.05 * np.ptp(x), x.max() + 0.05 * np.ptp(x), 100)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(x, y, s=45, color="#1f4e79", zorder=3, label="Données observées")
    ax.plot(xx, a * xx + b, color="#c0392b", lw=2,
            label=f"y = {a:.4f}x {'+' if b >= 0 else '−'} {abs(b):.4f}   (r = {r:.3f})")
    ax.axvline(res["mx"], color="grey", ls=":", lw=1)
    ax.axhline(res["my"], color="grey", ls=":", lw=1)
    ax.scatter([res["mx"]], [res["my"]], marker="x", s=80, color="black", zorder=4,
               label="Point moyen (X̄, Ȳ)")
    ax.set_title(titre)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()
""")

c.md(r"""
La droite de régression passe toujours par le **point moyen** $(\bar X, \bar Y)$ puisque $b = \bar Y - a\bar X$ ;
on l'affiche sur chaque graphique.

## 3. Application principale
""")
c.code(r"""
x0 = [-2, -1, 0, 1, 2, 3, 4, 5]
y0 = [-11.47, -7.59, -4.32, -0.41, 3.01, 6.91, 10.12, 14.08]
tableau_parametres(x0, y0)
""", tag="shot-02_tableau_principal")
c.code(r"""
res0 = methode_correlation(x0, y0)
""", tag="shot-03_calculs_principal")
c.code(r"""
verifier_systeme(x0, y0, res0)
""", tag="shot-04_verification_principal")
c.code(r"""
tracer(x0, y0, res0, "Application principale : méthode de la corrélation")
""", tag="shot-05_graphe_principal")
c.md(r"""
**Interprétation.** $r \approx 0{,}9998$ : la liaison linéaire est très forte et positive. On retrouve exactement
les coefficients du TD 1 ($a \approx 3{,}63$, $b \approx -4{,}15$), ce qui confirme que les deux méthodes sont
équivalentes.

## 4. Exercice 1 : production par travailleur et chiffre d'affaires (12 magasins)
""")
c.code(r"""
x1 = [10, 14, 21, 23, 27, 32, 39, 45, 55, 61, 62, 68]
y1 = [3.8, 4.8, 5.9, 6.1, 6.2, 6.3, 6.6, 7.4, 8.5, 9.7, 10.5, 12.4]
tableau_parametres(x1, y1)
""", tag="shot-06_tableau_ex1")
c.code(r"""
res1 = methode_correlation(x1, y1)
verifier_systeme(x1, y1, res1)
""", tag="shot-07_calculs_ex1")
c.code(r"""
tracer(x1, y1, res1, "Exercice 1 : production par travailleur vs chiffre d'affaires",
       "Chiffre d'affaires x (milliers de roubles)", "Production par travailleur y (milliers de roubles)")
""", tag="shot-08_graphe_ex1")
c.md(r"""
**Interprétation.** $r \approx 0{,}96$ : liaison très forte et positive. Environ 92 % ($r^2$) de la variation de
la production par travailleur s'explique par le chiffre d'affaires du magasin.

## 5. Exercice 2 : salaire mensuel et démissions (5 entreprises)
""")
c.code(r"""
x2 = [100, 150, 200, 250, 300]
y2 = [60, 35, 20, 20, 15]
tableau_parametres(x2, y2)
""", tag="shot-09_tableau_ex2")
c.code(r"""
res2 = methode_correlation(x2, y2)
verifier_systeme(x2, y2, res2)
""", tag="shot-10_calculs_ex2")
c.code(r"""
tracer(x2, y2, res2, "Exercice 2 : démissions vs salaire mensuel", "Salaire mensuel X", "Nombre de démissions Y")
""", tag="shot-11_graphe_ex2")
c.md(r"""
**Interprétation.** $r \approx -0{,}90$ : liaison très forte et **négative** : plus le salaire est élevé, moins
il y a de démissions. Avec seulement 5 entreprises, ce résultat reste fragile ; le test de significativité
ci-dessous permet de le vérifier.

## 6. Significativité de r (test de Student)

Pour $n$ observations, la statistique $t = \dfrac{|r|\sqrt{n-2}}{\sqrt{1-r^2}}$ suit une loi de Student à $n-2$
degrés de liberté. On compare $t$ à la valeur critique au seuil de 5 %.
""")
c.code(r"""
from scipy import stats

lignes = []
for nom, x, res in [("Application principale", x0, res0), ("Exercice 1", x1, res1), ("Exercice 2", x2, res2)]:
    n, r = len(x), res["r"]
    t = abs(r) * np.sqrt(n - 2) / np.sqrt(1 - r**2)
    t_crit = stats.t.ppf(0.975, n - 2)
    lignes.append([nom, n, res["a"], res["b"], res["cov"], r, r**2, t, t_crit,
                   "significatif" if t > t_crit else "non significatif"])

synthese = pd.DataFrame(lignes, columns=["Jeu", "n", "a", "b", "Cov(X;Y)", "r", "r²",
                                         "t calculé", "t critique (5 %)", "Conclusion"]).set_index("Jeu")
synthese
""", tag="shot-12_synthese")
c.md(r"""
## 7. Conclusion

- La méthode de la corrélation donne les mêmes coefficients $a$ et $b$ que la méthode des moindres carrés :
  ce sont deux écritures de la même solution.
- En plus de la droite, elle fournit le coefficient de corrélation $r$, qui mesure la force et le sens de la
  liaison linéaire.
- Les trois liaisons sont significatives au seuil de 5 %. L'exercice 2 a une corrélation négative : une hausse
  du salaire va avec moins de démissions.
- Une forte corrélation ne prouve pas une causalité, et un $r$ élevé n'empêche pas une courbure, visible dans
  l'exercice 2.
""")

c.ecrire("td2_regression_correlation/TD2_Regression_Correlation.ipynb")
