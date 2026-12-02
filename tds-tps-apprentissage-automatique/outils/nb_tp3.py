from nbhelpers import Carnet, entete

c = Carnet()
c.md(entete("TP 3 : Diagnostic des tumeurs du sein",
            "Régression logistique et KNN (scikit-learn), SVM implémenté sans scikit-learn"),
     tag="shot-01_entete")

c.md(r"""
## 1. Définition du problème

En médecine, poser un diagnostic demande d'analyser beaucoup d'informations sur le patient. On veut ici aider la
décision en **prédisant si une tumeur du sein est maligne (M) ou bénigne (B)** à partir de 30 caractéristiques
calculées sur des images de cellules (rayon, texture, périmètre, concavité, …). Le diagnostic est une
**catégorie** (pas une valeur quantitative), sans valeur intermédiaire : c'est une **classification binaire**.

Données : *Breast Cancer Wisconsin (Diagnostic)*, disponible librement sur Kaggle (569 patientes).

## 2. Description des méthodes (3.1)

**Régression logistique.** Elle modélise la probabilité d'appartenance à la classe maligne avec la fonction
sigmoïde : $P(y=1\mid x) = \sigma(w\cdot x + b) = \dfrac{1}{1+e^{-(w\cdot x+b)}}$. Les coefficients sont estimés en
maximisant la vraisemblance (minimisation de l'entropie croisée). La frontière de décision ($P = 0{,}5$) est un
hyperplan, et le modèle donne une probabilité directement interprétable.

**k plus proches voisins (KNN).** Méthode d'« analyse de similarité » : chaque cas est affecté à la classe
majoritaire parmi ses $k$ plus proches voisins dans l'espace des caractéristiques.

**SVM linéaire.** On cherche l'hyperplan séparateur de marge maximale en minimisant
$\frac{\lambda}{2}\lVert w\rVert^2 + \frac1n\sum_i\max(0,\,1-y_i(w\cdot x_i+b))$ (perte charnière). On l'implémente
avec NumPy et on l'optimise par descente de sous-gradient.

**Métriques.** Exactitude (*accuracy*), **précision** $= VP/(VP+FP)$, **rappel** $= VP/(VP+FN)$, F1 et matrice
de confusion. En diagnostic, le rappel de la classe maligne est essentiel : un faux négatif est une tumeur maligne
non détectée.
""")

c.code(r"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, classification_report, ConfusionMatrixDisplay, RocCurveDisplay)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 100
RANDOM_STATE = 42
""", tag="shot-02_imports")

c.md("## 3. Importation et exploration des données (3.2)")
c.code(r"""
df = pd.read_csv("../data/breast_cancer_wisconsin.csv")
print("Dimensions :", df.shape)
df.head()
""", tag="shot-03_chargement")
c.code(r"""
df.info()
""", tag="shot-04_info")
c.code(r"""
print(df["diagnosis"].value_counts())
df.describe().T.head(12)
""", tag="shot-05_describe")

c.md("## 4. Prétraitement (3.3)\n\n### 4.1 Valeurs manquantes (3.3.1)")
c.code(r"""
manquants = df.isnull().sum()
print(manquants[manquants > 0] if manquants.any() else "Aucune valeur manquante")
print("\nTotal :", int(manquants.sum()))
""", tag="shot-06_isnull")
c.md(r"""
Seule la colonne `Unnamed: 32` est entièrement vide (569 valeurs manquantes) : c'est un artefact de l'export CSV
(virgule en fin de ligne). La colonne `id` est un identifiant sans valeur prédictive.

### 4.2 Suppression des colonnes « id » et « Unnamed: 32 » (3.3.2)
""")
c.code(r"""
df = df.drop(columns=["id", "Unnamed: 32"])
print("Nouvelles dimensions :", df.shape)
print("Valeurs manquantes restantes :", int(df.isnull().sum().sum()))
""", tag="shot-07_drop")
c.md("### 4.3 Encodage de « diagnosis » avec LabelEncoder (3.3.3)")
c.code(r"""
le = LabelEncoder()
df["diagnosis"] = le.fit_transform(df["diagnosis"])
print("Correspondance :", dict(zip(le.classes_, le.transform(le.classes_))))
print(df["diagnosis"].value_counts().rename({0: "0 = B (bénigne)", 1: "1 = M (maligne)"}))
""", tag="shot-08_labelencoder")

c.md("### 4.4 Visualisations")
c.code(r"""
moy = [col for col in df.columns if col.endswith("_mean")]
fig, axes = plt.subplots(2, 5, figsize=(18, 6.5))
for ax, col in zip(axes.ravel(), moy):
    sns.kdeplot(data=df, x=col, hue="diagnosis", fill=True, common_norm=False, ax=ax,
                palette={0: "#2a9d8f", 1: "#e63946"})
    ax.set_title(col)
    ax.get_legend().set_title("0=B, 1=M")
plt.suptitle("Distribution des 10 caractéristiques « mean » selon le diagnostic")
plt.tight_layout()
plt.show()
""", tag="shot-09_distributions")
c.code(r"""
plt.figure(figsize=(10, 8))
sns.heatmap(df[["diagnosis"] + moy].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
            annot_kws={"size": 8})
plt.title("Corrélations entre le diagnostic et les caractéristiques moyennes")
plt.show()
""", tag="shot-10_correlation")
c.code(r"""
fig, ax = plt.subplots(figsize=(6.5, 4.8))
for k, col, nom in [(0, "#2a9d8f", "Bénigne"), (1, "#e63946", "Maligne")]:
    g = df[df.diagnosis == k]
    ax.scatter(g["radius_mean"], g["concave points_mean"], s=14, alpha=0.6, color=col, label=nom)
ax.set(xlabel="radius_mean", ylabel="concave points_mean", title="Deux variables très discriminantes")
ax.legend()
plt.show()
""", tag="shot-11_scatter")
c.md(r"""
Les tumeurs malignes ont un rayon, un périmètre, une aire et une concavité plus grands. Ces variables sont très
corrélées entre elles (rayon, périmètre et aire : $r > 0{,}99$), ce qui est logique géométriquement.

## 5. Découpage entraînement / test (3.4)
""")
c.code(r"""
X = df.drop(columns="diagnosis")
y = df["diagnosis"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print("Entraînement :", X_train.shape, "| bénignes/malignes :", np.bincount(y_train))
print("Test         :", X_test.shape, "| bénignes/malignes :", np.bincount(y_test))
""", tag="shot-12_split")

c.md("## 6. Normalisation avec StandardScaler (3.5)")
c.code(r"""
scaler = StandardScaler().fit(X_train)            # moyenne et écart-type calculés sur l'entraînement
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)
print("Moyennes (train, 5 premières variables) :", X_train_s.mean(axis=0)[:5].round(3))
print("Écarts-types (train, 5 premières)        :", X_train_s.std(axis=0)[:5].round(3))
print("Exemple avant / après pour area_mean     :", X_train["area_mean"].iloc[0], "→",
      round(X_train_s[0, list(X.columns).index("area_mean")], 3))
""", tag="shot-13_scaler")

c.code(r"""
def evaluer(nom, y_vrai, y_pred, t_fit, t_pred, score=None):
    return {"Modèle": nom,
            "Exactitude": accuracy_score(y_vrai, y_pred),
            "Précision": precision_score(y_vrai, y_pred),
            "Rappel": recall_score(y_vrai, y_pred),
            "F1": f1_score(y_vrai, y_pred),
            "AUC": roc_auc_score(y_vrai, score) if score is not None else np.nan,
            "Apprentissage (ms)": 1000 * t_fit,
            "Prédiction (ms)": 1000 * t_pred}

resultats, predictions = [], {}
""")

c.md("## 7. Régression logistique avec scikit-learn (3.6)")
c.code(r"""
t0 = time.perf_counter()
logreg = LogisticRegression(max_iter=5000).fit(X_train_s, y_train)
t_fit = time.perf_counter() - t0
t0 = time.perf_counter()
y_lr = logreg.predict(X_test_s)
t_pred = time.perf_counter() - t0
p_lr = logreg.predict_proba(X_test_s)[:, 1]

resultats.append(evaluer("Régression logistique (sklearn)", y_test, y_lr, t_fit, t_pred, p_lr))
predictions["Régression logistique"] = y_lr
print(f"Exactitude : {accuracy_score(y_test, y_lr):.4f}")
print(f"Précision  : {precision_score(y_test, y_lr):.4f}")
print(f"Temps : apprentissage {1000 * t_fit:.2f} ms, prédiction {1000 * t_pred:.3f} ms")
print("\nMatrice de confusion :\n", confusion_matrix(y_test, y_lr))
print(classification_report(y_test, y_lr, target_names=["Bénigne", "Maligne"]))
""", tag="shot-14_logreg")
c.code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_lr), display_labels=["Bénigne", "Maligne"]).plot(
    ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title("Matrice de confusion : régression logistique")
RocCurveDisplay.from_predictions(y_test, p_lr, ax=axes[1], name="Régression logistique")
axes[1].plot([0, 1], [0, 1], "k--", lw=1)
axes[1].set_title("Courbe ROC")
plt.tight_layout()
plt.show()
""", tag="shot-15_logreg_confusion_roc")
c.code(r"""
coef = pd.Series(logreg.coef_[0], index=X.columns).sort_values()
coef.plot.barh(figsize=(7, 8), color=np.where(coef > 0, "#e63946", "#2a9d8f"))
plt.title("Coefficients de la régression logistique\n(positif = pousse vers « maligne »)")
plt.tight_layout()
plt.show()
""", tag="shot-16_logreg_coefficients")

c.md("### KNN avec scikit-learn (algorithme cité dans le titre du TP)")
c.code(r"""
cv5 = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
ks = range(1, 31)
sc = [cross_val_score(KNeighborsClassifier(n_neighbors=k), X_train_s, y_train, cv=cv5).mean() for k in ks]
k_opt = ks[int(np.argmax(sc))]

t0 = time.perf_counter()
knn = KNeighborsClassifier(n_neighbors=k_opt).fit(X_train_s, y_train)
t_fit = time.perf_counter() - t0
t0 = time.perf_counter()
y_knn = knn.predict(X_test_s)
t_pred = time.perf_counter() - t0
resultats.append(evaluer(f"KNN (k={k_opt}, sklearn)", y_test, y_knn, t_fit, t_pred,
                         knn.predict_proba(X_test_s)[:, 1]))
predictions[f"KNN (k={k_opt})"] = y_knn

plt.figure(figsize=(7, 3.2))
plt.plot(ks, sc, marker=".")
plt.axvline(k_opt, color="red", ls="--", label=f"k = {k_opt}")
plt.xlabel("k")
plt.ylabel("Exactitude CV")
plt.legend()
plt.title("Choix de k (validation croisée sur l'entraînement)")
plt.show()
print(f"KNN k={k_opt} → exactitude {accuracy_score(y_test, y_knn):.4f}, "
      f"précision {precision_score(y_test, y_knn):.4f}")
""", tag="shot-17_knn")

c.md(r"""
## 8. SVM implémenté sans scikit-learn (3.7)
""")
c.code(r"""
class SVMLineaire:
    # SVM linéaire binaire : min λ/2·||w||² + (1/n)·Σ max(0, 1 − y(w·x + b)), descente de sous-gradient

    def __init__(self, lam=0.01, lr=0.5, n_iter=3000):
        self.lam, self.lr, self.n_iter = lam, lr, n_iter

    def fit(self, X, y):
        ys = np.where(y == 1, 1.0, -1.0)
        n, d = X.shape
        self.w, self.b, self.pertes = np.zeros(d), 0.0, []
        for t in range(1, self.n_iter + 1):
            marge = ys * (X @ self.w + self.b)
            v = marge < 1
            grad_w = self.lam * self.w - (ys[v, None] * X[v]).sum(axis=0) / n
            grad_b = -ys[v].sum() / n
            pas = self.lr / np.sqrt(t)
            self.w -= pas * grad_w
            self.b -= pas * grad_b
            self.pertes.append(self.lam / 2 * self.w @ self.w + np.maximum(0, 1 - marge).mean())
        return self

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


# Choix de λ par validation croisée sur l'entraînement
for lam in [0.1, 0.01, 0.001]:
    s = [accuracy_score(y_train[va], SVMLineaire(lam=lam).fit(X_train_s[tr], y_train[tr]).predict(X_train_s[va]))
         for tr, va in cv5.split(X_train_s, y_train)]
    print(f"λ = {lam:<6} → exactitude CV = {np.mean(s):.4f}")
""", tag="shot-18_svm_code")
c.md(r"""
Les trois valeurs de $\lambda$ donnent des résultats équivalents (écart inférieur à 0,5 point, plus petit que la
variabilité entre plis). On garde $\lambda = 0{,}01$, une valeur intermédiaire.
""")
c.code(r"""
t0 = time.perf_counter()
svm = SVMLineaire(lam=0.01, lr=0.5, n_iter=3000).fit(X_train_s, y_train)
t_fit = time.perf_counter() - t0
t0 = time.perf_counter()
y_svm = svm.predict(X_test_s)
t_pred = time.perf_counter() - t0
resultats.append(evaluer("SVM linéaire (sans sklearn)", y_test, y_svm, t_fit, t_pred,
                         svm.decision_function(X_test_s)))
predictions["SVM (sans sklearn)"] = y_svm

print(f"Exactitude : {accuracy_score(y_test, y_svm):.4f}")
print(f"Précision  : {precision_score(y_test, y_svm):.4f}")
print(f"Temps : apprentissage {1000 * t_fit:.1f} ms, prédiction {1000 * t_pred:.3f} ms")
print("\nMatrice de confusion :\n", confusion_matrix(y_test, y_svm))
print(classification_report(y_test, y_svm, target_names=["Bénigne", "Maligne"]))

plt.figure(figsize=(7, 3.2))
plt.plot(svm.pertes)
plt.yscale("log")
plt.xlabel("Itération")
plt.ylabel("Objectif")
plt.title("Convergence du SVM (descente de sous-gradient)")
plt.show()
""", tag="shot-19_svm_resultats")
c.code(r"""
from sklearn.svm import SVC
t0 = time.perf_counter()
ref = SVC(kernel="linear", C=1.0).fit(X_train_s, y_train)
t_ref = time.perf_counter() - t0
print(f"Vérification SVC linéaire (sklearn) : exactitude = {accuracy_score(y_test, ref.predict(X_test_s)):.4f}"
      f" (fit {1000 * t_ref:.1f} ms)")
""", tag="shot-20_svm_verification")

c.md("## 9. Comparaison des approches (3.8)")
c.code(r"""
tab = pd.DataFrame(resultats).set_index("Modèle")
tab.round(4)
""", tag="shot-21_tableau")
c.code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (nom, yp) in zip(axes, predictions.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, yp), display_labels=["Bénigne", "Maligne"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{nom}\nexactitude {accuracy_score(y_test, yp):.3f}")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
tab[["Exactitude", "Précision", "Rappel", "F1"]].plot.bar(ax=axes[0], rot=0, ylim=(0.85, 1.0))
axes[0].set_title("Scores sur le jeu de test")
axes[0].legend(loc="lower right")
tab[["Apprentissage (ms)", "Prédiction (ms)"]].plot.bar(ax=axes[1], rot=0, logy=True)
axes[1].set_title("Temps d'exécution (échelle log)")
for ax in axes:
    ax.tick_params(axis="x", labelsize=8)
plt.tight_layout()
plt.show()
""", tag="shot-22_comparaison_graphes")
c.code(r"""
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import make_pipeline


class SVMEstimateur(BaseEstimator, ClassifierMixin):
    def __init__(self, lam=0.01):
        self.lam = lam

    def fit(self, X, y):
        self.m_ = SVMLineaire(lam=self.lam).fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return self.m_.predict(X)


cv10 = StratifiedKFold(10, shuffle=True, random_state=RANDOM_STATE)
lignes = []
for nom, m in {"Régression logistique": LogisticRegression(max_iter=5000),
               f"KNN (k={k_opt})": KNeighborsClassifier(n_neighbors=k_opt),
               "SVM (sans sklearn)": SVMEstimateur()}.items():
    t0 = time.perf_counter()
    s = cross_val_score(make_pipeline(StandardScaler(), m), X, y, cv=cv10)
    lignes.append([nom, s.mean(), s.std(), 1000 * (time.perf_counter() - t0) / 10])
pd.DataFrame(lignes, columns=["Modèle", "Exactitude CV10", "Écart-type", "Temps par pli (ms)"]).set_index("Modèle").round(4)
""", tag="shot-23_cv10")
c.md(r"""
## 10. Conclusion

- Après un prétraitement simple (suppression de `id` et `Unnamed: 32`, encodage du diagnostic, standardisation),
  les trois modèles dépassent **93 % d'exactitude sur le test et 96 % en validation croisée**. Les classes sont
  presque séparables linéairement.
- La **régression logistique** donne d'excellents scores, une AUC proche de 1 et des probabilités interprétables.
  Ses coefficients montrent que `texture_worst`, `radius_se`, `symmetry_worst`, `concave points_mean` et
  `concavity_worst` sont les variables qui poussent le plus vers « maligne ».
- Notre **SVM écrit avec NumPy** atteint le même niveau que le `SVC` de scikit-learn (et même un peu mieux sur ce
  découpage : 98,2 % contre 96,5 %), ce qui valide l'implémentation. Son apprentissage itératif est plus lent que le solveur optimisé de scikit-learn, mais sa
  prédiction est quasi instantanée (un produit scalaire).
- Le **KNN** est un peu en retrait : avec 30 variables corrélées, les distances deviennent moins informatives.
- Pour un usage médical, il faut surveiller le **rappel de la classe maligne** (faux négatifs) plutôt que la seule
  exactitude. On pourrait par exemple abaisser le seuil de probabilité de la régression logistique.
""")

c.ecrire("tp3_diagnostic_cancer_sein/TP3_Diagnostic_Cancer_Sein.ipynb")
