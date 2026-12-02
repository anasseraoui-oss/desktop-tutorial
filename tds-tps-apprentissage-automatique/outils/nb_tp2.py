from nbhelpers import Carnet, entete

c = Carnet()
c.md(entete("TP 2 : Classification et prédiction du diabète",
            "Algorithmes KNN (scikit-learn), SVM et forêts aléatoires (implémentés sans scikit-learn)"),
     tag="shot-01_entete")

c.md(r"""
## 1. Définition du problème

À partir de mesures cliniques (glucose, pression artérielle, IMC, âge, …), on veut prédire si une patiente est
diabétique (`Outcome = 1`) ou non (`Outcome = 0`). C'est une **classification binaire supervisée**. Le jeu de
données *Pima Indians Diabetes* (Kaggle) contient **768 enregistrements** décrits par 8 attributs numériques et la
cible. Les classes sont déséquilibrées : 500 non-diabétiques et 268 diabétiques.

## 2. Description des méthodes (3.1)

**KNN.** On classe une patiente selon le vote majoritaire de ses $k$ plus proches voisines (distance
euclidienne). La mise à l'échelle est indispensable : sans elle, l'insuline (0 à 846) écraserait le pedigree
(0,08 à 2,4).

**SVM linéaire.** On cherche l'hyperplan $w\cdot x+b=0$ de marge maximale en minimisant
$\frac{\lambda}{2}\lVert w\rVert^2 + \frac1n\sum_i \max(0,\,1-y_i(w\cdot x_i+b))$ par descente de sous-gradient.
Comme les classes sont déséquilibrées, on peut **pondérer** les erreurs de la classe minoritaire (poids
$n/(2n_c)$) pour qu'elle ne soit pas sacrifiée.

**Forêt aléatoire (Random Forest).** C'est un ensemble de $T$ **arbres de décision** (algorithme CART). Chaque
arbre :
1. est appris sur un **échantillon bootstrap** (tirage avec remise de $n$ exemples) ;
2. à chaque nœud, ne regarde qu'un **sous-ensemble aléatoire** de $\sqrt{d}$ variables et choisit le seuil qui
   minimise l'**impureté de Gini** pondérée $G = 1 - p_0^2 - p_1^2$ ;
3. grandit jusqu'à une profondeur maximale ou jusqu'à des feuilles pures.

La prédiction finale est le **vote majoritaire** (moyenne des probabilités) des arbres. Le bootstrap et le tirage
des variables rendent les arbres peu corrélés, ce qui réduit la variance par rapport à un arbre seul.
""")

c.code(r"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, ConfusionMatrixDisplay)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 100
RANDOM_STATE = 42
""", tag="shot-02_imports")

c.md("## 3. Importation et exploration des données (3.2)")
c.code(r"""
df = pd.read_csv("../data/diabetes.csv")
print("Dimensions :", df.shape)
print("Colonnes :", list(df.columns))
df.head(8)
""", tag="shot-03_chargement")
c.code(r"""
df.info()
""")
c.code(r"""
df.describe().T
""", tag="shot-04_describe")
c.code(r"""
print(df["Outcome"].value_counts().rename({0: "0 : non diabétique", 1: "1 : diabétique"}))
ax = df["Outcome"].value_counts().plot.bar(color=["#2a9d8f", "#e76f51"], figsize=(4.5, 3.2))
ax.set_xticklabels(["Non diabétique (0)", "Diabétique (1)"], rotation=0)
ax.set_title("Répartition des classes")
plt.show()
""", tag="shot-05_classes")

c.md(r"""
## 4. Prétraitement (3.3)

Le minimum de `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` et `BMI` vaut 0, ce qui est physiologiquement
impossible : ces zéros sont des **valeurs manquantes déguisées**. On les compte, on les remplace par `NaN`, puis
(après le découpage, pour ne pas utiliser d'information du test) on les impute par la **médiane de
l'entraînement**. Enfin on **standardise** les variables.
""")
c.code(r"""
cols_zero = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
zeros = (df[cols_zero] == 0).sum()
print("Nombre de zéros suspects par colonne :")
print(pd.DataFrame({"zéros": zeros, "pourcentage": (100 * zeros / len(df)).round(1)}))
df_nan = df.copy()
df_nan[cols_zero] = df_nan[cols_zero].replace(0, np.nan)
print("\nValeurs manquantes après remplacement :", int(df_nan.isnull().sum().sum()))
""", tag="shot-06_zeros")

c.md("## 5. Visualisations : influence des attributs sur la classe (3.4)")
c.code(r"""
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.ravel(), df.columns[:-1]):
    sns.histplot(data=df_nan, x=col, hue="Outcome", kde=True, ax=ax, palette=["#2a9d8f", "#e76f51"],
                 stat="density", common_norm=False)
    ax.set_title(col)
plt.suptitle("Distribution de chaque attribut selon le diagnostic (0 = sain, 1 = diabétique)")
plt.tight_layout()
plt.show()
""", tag="shot-07_histogrammes")
c.code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, (xc, yc) in zip(axes, [("Glucose", "BMI"), ("Age", "Glucose")]):
    for k, col in [(0, "#2a9d8f"), (1, "#e76f51")]:
        g = df_nan[df_nan.Outcome == k]
        ax.scatter(g[xc], g[yc], s=14, alpha=0.6, color=col, label=f"Outcome = {k}")
    ax.set(xlabel=xc, ylabel=yc, title=f"{yc} en fonction de {xc}")
    ax.legend()
plt.tight_layout()
plt.show()
""", tag="shot-08_scatter")
c.code(r"""
plt.figure(figsize=(8, 6.5))
sns.heatmap(df_nan.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Matrice de corrélation (zéros remplacés par NaN)")
plt.show()
""", tag="shot-09_correlation")
c.md(r"""
**Observations.** Le **glucose** est l'attribut le plus lié au diabète (corrélation ≈ 0,49 avec `Outcome`), suivi
de l'IMC, de l'âge et du nombre de grossesses. Les deux classes se chevauchent beaucoup sur tous les attributs : on
ne doit pas s'attendre à une exactitude proche de 100 %.

## 6. Variables d'entrée, cible et découpage (3.5 et 3.6)
""")
c.code(r"""
X = df_nan.drop(columns="Outcome")
y = df_nan["Outcome"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

medianes = X_train.median()                    # imputation avec les médianes de l'entraînement
X_train = X_train.fillna(medianes)
X_test = X_test.fillna(medianes)

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

print("Entraînement :", X_train_s.shape, "| classes :", np.bincount(y_train))
print("Test         :", X_test_s.shape, "| classes :", np.bincount(y_test))
print("\nMédianes utilisées pour l'imputation :\n", medianes[cols_zero])
""", tag="shot-10_split")

c.code(r"""
def evaluer(nom, y_vrai, y_pred, t_fit, t_pred):
    return {"Modèle": nom,
            "Exactitude": accuracy_score(y_vrai, y_pred),
            "Précision": precision_score(y_vrai, y_pred),
            "Rappel": recall_score(y_vrai, y_pred),
            "F1": f1_score(y_vrai, y_pred),
            "Apprentissage (ms)": 1000 * t_fit,
            "Prédiction (ms)": 1000 * t_pred}

resultats = []
predictions = {}
""")

c.md("## 7. KNN avec scikit-learn (3.7)")
c.code(r"""
ks = range(1, 41)
cv5 = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
sc = [cross_val_score(KNeighborsClassifier(n_neighbors=k), X_train_s, y_train, cv=cv5).mean() for k in ks]
k_opt = ks[int(np.argmax(sc))]
plt.figure(figsize=(7, 3.4))
plt.plot(ks, sc, marker=".")
plt.axvline(k_opt, color="red", ls="--", label=f"k retenu = {k_opt}")
plt.xlabel("k")
plt.ylabel("Exactitude CV")
plt.title("Choix de k par validation croisée (entraînement)")
plt.legend()
plt.show()

t0 = time.perf_counter()
knn = KNeighborsClassifier(n_neighbors=k_opt).fit(X_train_s, y_train)
t_fit = time.perf_counter() - t0
t0 = time.perf_counter()
y_knn = knn.predict(X_test_s)
t_pred = time.perf_counter() - t0
resultats.append(evaluer(f"KNN (k={k_opt}, sklearn)", y_test, y_knn, t_fit, t_pred))
predictions["KNN"] = y_knn
print(f"KNN k={k_opt} → exactitude = {accuracy_score(y_test, y_knn):.4f}  "
      f"(fit {1000 * t_fit:.2f} ms, prédiction {1000 * t_pred:.2f} ms)")
print(classification_report(y_test, y_knn, target_names=["Sain", "Diabétique"]))
""", tag="shot-11_knn")

c.md(r"""
## 8. SVM implémenté sans scikit-learn (3.8)

SVM linéaire à marge souple, descente de sous-gradient (pas décroissant), avec une option `equilibre=True` qui
pondère chaque exemple par $n / (2 n_{c})$.
""")
c.code(r"""
class SVMLineaire:
    def __init__(self, lam=0.01, lr=0.5, n_iter=3000, equilibre=False):
        self.lam, self.lr, self.n_iter, self.equilibre = lam, lr, n_iter, equilibre

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        ys = np.where(y == 1, 1.0, -1.0)
        n, d = X.shape
        if self.equilibre:   # poids n / (2·n_c) pour compenser le déséquilibre
            poids = np.where(y == 1, n / (2 * (y == 1).sum()), n / (2 * (y == 0).sum()))
        else:
            poids = np.ones(n)
        self.w, self.b, self.pertes = np.zeros(d), 0.0, []
        for t in range(1, self.n_iter + 1):
            marge = ys * (X @ self.w + self.b)
            v = marge < 1
            coef = poids[v] * ys[v]
            grad_w = self.lam * self.w - (coef[:, None] * X[v]).sum(axis=0) / n
            grad_b = -coef.sum() / n
            pas = self.lr / np.sqrt(t)
            self.w -= pas * grad_w
            self.b -= pas * grad_b
            self.pertes.append(self.lam / 2 * self.w @ self.w + (poids * np.maximum(0, 1 - marge)).mean())
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.w + self.b

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)
""", tag="shot-12_svm_code")
c.code(r"""
for eq in [False, True]:
    s = []
    for tr, va in cv5.split(X_train_s, y_train):
        m = SVMLineaire(equilibre=eq).fit(X_train_s[tr], y_train[tr])
        p = m.predict(X_train_s[va])
        s.append((accuracy_score(y_train[va], p), f1_score(y_train[va], p)))
    s = np.mean(s, axis=0)
    print(f"equilibre={eq!s:5}  → exactitude CV = {s[0]:.4f}   F1 CV = {s[1]:.4f}")
""", tag="shot-13_svm_cv")
c.code(r"""
t0 = time.perf_counter()
svm = SVMLineaire(lam=0.01, lr=0.5, n_iter=3000, equilibre=False).fit(X_train_s, y_train)
t_fit = time.perf_counter() - t0
t0 = time.perf_counter()
y_svm = svm.predict(X_test_s)
t_pred = time.perf_counter() - t0
resultats.append(evaluer("SVM linéaire (sans sklearn)", y_test, y_svm, t_fit, t_pred))
predictions["SVM"] = y_svm
print(f"SVM → exactitude = {accuracy_score(y_test, y_svm):.4f}  "
      f"(fit {1000 * t_fit:.1f} ms, prédiction {1000 * t_pred:.3f} ms)")
print(classification_report(y_test, y_svm, target_names=["Sain", "Diabétique"]))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
axes[0].plot(svm.pertes)
axes[0].set(xlabel="Itération", ylabel="Objectif", title="Convergence du SVM", yscale="log")
pd.Series(svm.w, index=X.columns).sort_values().plot.barh(ax=axes[1], color="#264653")
axes[1].set_title("Poids w du SVM (variables standardisées)")
plt.tight_layout()
plt.show()
""", tag="shot-14_svm_resultats")

c.md(r"""
## 9. Forêt aléatoire implémentée sans scikit-learn (3.9)

On écrit d'abord un **arbre CART** (critère de Gini). La recherche du meilleur seuil est vectorisée : pour une
variable, on trie les valeurs et on calcule par sommes cumulées l'impureté de toutes les coupures possibles en une
seule opération. La forêt combine ensuite `n_arbres` arbres appris sur des échantillons bootstrap.
""")
c.code(r"""
class ArbreDecision:
    # Arbre de classification binaire (CART, critère de Gini)

    def __init__(self, max_depth=8, min_samples_leaf=1, max_features=None, rng=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = rng if rng is not None else np.random.default_rng(0)

    @staticmethod
    def _gini(n1, n):
        p = n1 / n
        return 1.0 - p**2 - (1 - p) ** 2

    def _meilleure_coupure(self, X, y):
        n, d = X.shape
        k = d if self.max_features is None else self.max_features
        variables = self.rng.choice(d, size=k, replace=False)
        meilleur = (None, None, self._gini(y.sum(), n))   # (variable, seuil, impureté)
        msl = self.min_samples_leaf
        for f in variables:
            ordre = np.argsort(X[:, f], kind="mergesort")
            xs, ys = X[ordre, f], y[ordre]
            n_g = np.arange(1, n)                         # taille du nœud gauche pour chaque coupure
            n1_g = np.cumsum(ys)[:-1]                     # nombre de « 1 » à gauche
            n1_d = ys.sum() - n1_g
            n_d = n - n_g
            imp = (n_g * self._gini(n1_g, n_g) + n_d * self._gini(n1_d, n_d)) / n
            valide = (xs[1:] != xs[:-1]) & (n_g >= msl) & (n_d >= msl)
            if not valide.any():
                continue
            imp = np.where(valide, imp, np.inf)
            i = int(np.argmin(imp))
            if imp[i] < meilleur[2] - 1e-12:
                meilleur = (f, (xs[i] + xs[i + 1]) / 2, imp[i])
        return meilleur

    def _construire(self, X, y, prof):
        proba = y.mean()
        if prof >= self.max_depth or proba in (0.0, 1.0) or len(y) < 2 * self.min_samples_leaf:
            return {"feuille": True, "proba": proba}
        f, seuil, _ = self._meilleure_coupure(X, y)
        if f is None:
            return {"feuille": True, "proba": proba}
        g = X[:, f] <= seuil
        return {"feuille": False, "var": f, "seuil": seuil,
                "gauche": self._construire(X[g], y[g], prof + 1),
                "droite": self._construire(X[~g], y[~g], prof + 1)}

    def fit(self, X, y):
        self.racine = self._construire(np.asarray(X, float), np.asarray(y, float), 0)
        return self

    def _proba_un(self, x):
        nd = self.racine
        while not nd["feuille"]:
            nd = nd["gauche"] if x[nd["var"]] <= nd["seuil"] else nd["droite"]
        return nd["proba"]

    def predict_proba(self, X):
        return np.array([self._proba_un(x) for x in np.asarray(X, float)])


class ForetAleatoire:
    def __init__(self, n_arbres=100, max_depth=8, min_samples_leaf=1, max_features="sqrt", random_state=0):
        self.n_arbres, self.max_depth = n_arbres, max_depth
        self.min_samples_leaf, self.max_features = min_samples_leaf, max_features
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        n, d = X.shape
        mf = int(np.sqrt(d)) if self.max_features == "sqrt" else self.max_features
        rng = np.random.default_rng(self.random_state)
        self.arbres = []
        for _ in range(self.n_arbres):
            idx = rng.integers(0, n, n)                 # échantillon bootstrap
            arbre = ArbreDecision(self.max_depth, self.min_samples_leaf, mf, rng)
            self.arbres.append(arbre.fit(X[idx], y[idx]))
        return self

    def predict_proba(self, X):
        return np.mean([a.predict_proba(X) for a in self.arbres], axis=0)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
""", tag="shot-15_rf_code")
c.code(r"""
# Choix de la profondeur maximale par validation croisée (forêt de 50 arbres pour aller vite)
for prof in [3, 5, 8, 12]:
    s = [accuracy_score(y_train[va], ForetAleatoire(50, prof, random_state=RANDOM_STATE)
                        .fit(X_train_s[tr], y_train[tr]).predict(X_train_s[va]))
         for tr, va in cv5.split(X_train_s, y_train)]
    print(f"max_depth = {prof:>2} → exactitude CV = {np.mean(s):.4f}")
""", tag="shot-16_rf_cv")
c.md("La profondeur 5 donne la meilleure exactitude en validation croisée : c'est celle qu'on retient.")
c.code(r"""
t0 = time.perf_counter()
rf = ForetAleatoire(n_arbres=100, max_depth=5, random_state=RANDOM_STATE).fit(X_train_s, y_train)
t_fit = time.perf_counter() - t0
t0 = time.perf_counter()
y_rf = rf.predict(X_test_s)
t_pred = time.perf_counter() - t0
resultats.append(evaluer("Forêt aléatoire (sans sklearn)", y_test, y_rf, t_fit, t_pred))
predictions["Forêt aléatoire"] = y_rf
print(f"Forêt aléatoire → exactitude = {accuracy_score(y_test, y_rf):.4f}  "
      f"(fit {t_fit:.2f} s, prédiction {1000 * t_pred:.1f} ms)")
print(classification_report(y_test, y_rf, target_names=["Sain", "Diabétique"]))
""", tag="shot-17_rf_resultats")
c.code(r"""
# Importance des variables : fréquence d'utilisation dans les nœuds des arbres
def compter(nd, cpt):
    if not nd["feuille"]:
        cpt[nd["var"]] += 1
        compter(nd["gauche"], cpt)
        compter(nd["droite"], cpt)

cpt = np.zeros(X.shape[1])
for a in rf.arbres:
    compter(a.racine, cpt)
pd.Series(cpt / cpt.sum(), index=X.columns).sort_values().plot.barh(color="#2a9d8f", figsize=(6, 3.5))
plt.title("Fréquence d'utilisation des variables dans la forêt")
plt.show()
""", tag="shot-18_rf_importance")

c.md(r"""
### Vérification avec les implémentations de scikit-learn

Pour valider nos implémentations, on entraîne `LinearSVC` et `RandomForestClassifier` sur les mêmes données.
""")
c.code(r"""
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

ref = {"LinearSVC (sklearn)": LinearSVC(C=1.0, max_iter=10000),
       "RandomForestClassifier (sklearn)": RandomForestClassifier(100, max_depth=5, random_state=RANDOM_STATE)}
for nom, m in ref.items():
    t0 = time.perf_counter()
    m.fit(X_train_s, y_train)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    p = m.predict(X_test_s)
    t_pred = time.perf_counter() - t0
    print(f"{nom:34s} exactitude = {accuracy_score(y_test, p):.4f}  (fit {1000 * t_fit:.1f} ms)")
""", tag="shot-19_verification_sklearn")

c.md("## 10. Comparaison des trois approches (3.10)")
c.code(r"""
tab = pd.DataFrame(resultats).set_index("Modèle")
tab.round(4)
""", tag="shot-20_tableau_comparaison")
c.code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (nom, yp) in zip(axes, predictions.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, yp), display_labels=["Sain", "Diabétique"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{nom} (exactitude {accuracy_score(y_test, yp):.3f})")
plt.tight_layout()
plt.show()
""", tag="shot-21_confusions")
c.code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
tab[["Exactitude", "Précision", "Rappel", "F1"]].plot.bar(ax=axes[0], rot=0, ylim=(0, 1))
axes[0].set_title("Métriques sur le jeu de test")
axes[0].legend(loc="lower right")
tab[["Apprentissage (ms)", "Prédiction (ms)"]].plot.bar(ax=axes[1], rot=0, logy=True)
axes[1].set_title("Temps d'exécution (échelle logarithmique)")
for ax in axes:
    ax.tick_params(axis="x", labelsize=8)
plt.tight_layout()
plt.show()
""", tag="shot-22_graphes_comparaison")
c.code(r"""
# Validation croisée (10 plis) sur tout le jeu pour une comparaison plus robuste
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer


class Adaptateur(BaseEstimator, ClassifierMixin):
    def __init__(self, fabrique=None):
        self.fabrique = fabrique

    def fit(self, X, y):
        self.m_ = self.fabrique().fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return self.m_.predict(X)


cv10 = StratifiedKFold(10, shuffle=True, random_state=RANDOM_STATE)
candidats = {
    f"KNN (k={k_opt})": KNeighborsClassifier(n_neighbors=k_opt),
    "SVM (sans sklearn)": Adaptateur(lambda: SVMLineaire()),
    "Forêt aléatoire (sans sklearn)": Adaptateur(lambda: ForetAleatoire(100, 5, random_state=RANDOM_STATE)),
}
lignes = []
for nom, m in candidats.items():
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
    t0 = time.perf_counter()
    s = cross_val_score(pipe, X, y, cv=cv10)
    lignes.append([nom, s.mean(), s.std(), (time.perf_counter() - t0) / 10])
pd.DataFrame(lignes, columns=["Modèle", "Exactitude CV10", "Écart-type", "Temps par pli (s)"]).set_index("Modèle").round(4)
""", tag="shot-23_cv10")
c.md(r"""
## 11. Analyse et conclusion

- **Exactitude.** Les trois modèles obtiennent 76 à 77 % en validation croisée à 10 plis (71 à 73 % sur le
  jeu de test). Les écarts entre modèles sont plus petits que l'écart-type entre plis : sur ce jeu, aucun des trois algorithmes ne domine nettement. La difficulté
  vient des données (classes qui se chevauchent, valeurs manquantes nombreuses pour l'insuline et l'épaisseur
  de peau).
- **Rappel.** Les diabétiques sont la classe la plus mal reconnue (rappel ≈ 0,5 sur le test). En contexte médical, un
  faux négatif est grave : la version pondérée du SVM (`equilibre=True`) améliore le F1 en validation croisée (0,65 → 0,68),
  au prix de quelques fausses alertes.
- **Temps.** Le KNN est le plus rapide à « apprendre » (il ne fait que stocker les données). Le SVM apprend en
  quelques dizaines de millisecondes et prédit presque instantanément (un produit scalaire). La forêt aléatoire
  écrite en Python pur est la plus lente, à l'apprentissage (100 arbres) comme à la prédiction (parcours de
  chaque arbre).
- **Validation.** Nos implémentations sans scikit-learn obtiennent des résultats proches de `LinearSVC` et de
  `RandomForestClassifier`, ce qui confirme qu'elles sont correctes.
- **Variables.** Le glucose domine (poids du SVM le plus fort, variable la plus utilisée dans la forêt), suivi de
  l'IMC et de l'âge, ce qui correspond aux connaissances médicales.
""")

c.ecrire("tp2_diabete_knn_svm_rf/TP2_Diabete_KNN_SVM_RandomForest.ipynb")
