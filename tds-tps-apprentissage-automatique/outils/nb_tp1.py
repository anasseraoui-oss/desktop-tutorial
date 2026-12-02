from nbhelpers import Carnet, entete

c = Carnet()
c.md(entete("TP 1 : Classification des fleurs d'iris",
            "Algorithmes KNN (scikit-learn) et SVM (implémenté sans scikit-learn), comparaison et approches bonus"),
     tag="shot-01_entete")

c.md(r"""
## 1. Définition du problème

Un botaniste amateur a mesuré, en centimètres, la longueur et la largeur des **sépales** et des **pétales** de
fleurs d'iris dont l'espèce est connue (*setosa*, *versicolor*, *virginica*). On veut un modèle qui apprend à
partir de ces exemples étiquetés pour **prédire l'espèce d'une nouvelle fleur**. C'est un problème de
**classification supervisée multiclasse** (3 classes).

## 2. Description des méthodes utilisées (3.1)

**k plus proches voisins (KNN).** Pour classer un point, on cherche les $k$ exemples d'entraînement les plus proches
(distance euclidienne) et on vote à la majorité. Il n'y a pas de vraie phase d'apprentissage : le modèle mémorise
les données (*lazy learning*). Le choix de $k$ règle le compromis biais/variance, et la mise à l'échelle des
variables est importante car la méthode repose sur des distances.

**Machine à vecteurs de support (SVM) linéaire.** Pour deux classes $y \in \{-1, +1\}$, le SVM cherche
l'hyperplan $w\cdot x + b = 0$ qui sépare les classes avec la **marge maximale**. Version à marge souple :

$$\min_{w,b}\ \frac{\lambda}{2}\lVert w\rVert^2 + \frac1n\sum_{i=1}^n \max\bigl(0,\ 1 - y_i(w\cdot x_i + b)\bigr)$$

Le second terme est la **perte charnière** (*hinge loss*). On la minimise par **descente de sous-gradient** :
pour les points mal classés ou dans la marge ($y_i(w\cdot x_i+b) < 1$), le gradient vaut $\lambda w - y_i x_i$,
sinon $\lambda w$. Pour 3 classes, deux stratégies existent :
- **un-contre-tous** (*One-vs-Rest*) : un SVM par classe, on retient la classe de score $w_k\cdot x + b_k$ maximal ;
- **un-contre-un** (*One-vs-One*) : un SVM par paire de classes (3 paires ici), puis vote majoritaire. C'est la
  stratégie de `sklearn.svm.SVC`.

**Approches bonus.** Arbre de décision (découpages successifs qui minimisent l'impureté de Gini), forêt aléatoire
(vote de nombreux arbres construits sur des échantillons bootstrap), réseau de neurones MLP (couches de neurones
entraînées par rétropropagation) et Bayes naïf gaussien (règle de Bayes avec des variables supposées
indépendantes).
""")

c.code(r"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 100
RANDOM_STATE = 0
""", tag="shot-02_imports")

c.md("## 3. Importation et exploration des données (3.2)")
c.code(r"""
iris = load_iris()
print("Clés du Bunch :", list(iris.keys()))
print("Caractéristiques :", iris.feature_names)
print("Classes :", list(iris.target_names))
print("Forme de data :", iris.data.shape, "| forme de target :", iris.target.shape)
print("\n", iris.DESCR[:600], "...")
""", tag="shot-03_chargement")
c.code(r"""
df = pd.DataFrame(iris.data, columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])
df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
df.head()
""")
c.code(r"""
df.info()
print("\nRépartition des classes :")
print(df["species"].value_counts())
df.describe()
""", tag="shot-04_exploration")

c.md(r"""
## 4. Prétraitement (3.3)

On vérifie qu'il ne manque aucune valeur et qu'il n'y a pas de doublons gênants. Les quatre variables sont
mesurées en cm mais n'ont pas la même dispersion (la longueur des pétales varie de 1 à 6,9 cm, la largeur des
sépales de 2 à 4,4 cm). Pour uniformiser les données, on applique une **standardisation**
$z = (x - \mu)/\sigma$ avec `StandardScaler`. Pour éviter toute fuite d'information, elle est **ajustée sur
l'ensemble d'entraînement seulement**, après le découpage (section 6).
""")
c.code(r"""
print("Valeurs manquantes par colonne :\n", df.isnull().sum())
print("\nNombre de lignes dupliquées :", df.duplicated().sum())
""", tag="shot-05_pretraitement")

c.md("## 5. Visualisation de l'influence des attributs sur la classe (3.4)")
c.code(r"""
couleurs = {"setosa": "#1f77b4", "versicolor": "#ff7f0e", "virginica": "#2ca02c"}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for esp, g in df.groupby("species", observed=True):
    axes[0].scatter(g.sepal_length, g.sepal_width, label=esp, color=couleurs[esp], alpha=0.8)
    axes[1].scatter(g.petal_length, g.petal_width, label=esp, color=couleurs[esp], alpha=0.8)
axes[0].set(xlabel="Longueur sépale (cm)", ylabel="Largeur sépale (cm)", title="Sépales")
axes[1].set(xlabel="Longueur pétale (cm)", ylabel="Largeur pétale (cm)", title="Pétales")
for ax in axes:
    ax.legend()
plt.suptitle("Nuages de points (pyplot.scatter) colorés par espèce")
plt.tight_layout()
plt.show()
""", tag="shot-06_scatter")
c.code(r"""
pd.plotting.scatter_matrix(df.iloc[:, :4], c=iris.target, figsize=(10, 10), marker="o",
                           hist_kwds={"bins": 20}, s=40, alpha=0.8, cmap="viridis")
plt.suptitle("Matrice de dispersion des 4 caractéristiques")
plt.show()
""", tag="shot-07_scatter_matrix")
c.code(r"""
fig, axes = plt.subplots(1, 4, figsize=(15, 4))
for ax, col in zip(axes, df.columns[:4]):
    sns.boxplot(data=df, x="species", y=col, hue="species", ax=ax, palette=couleurs, legend=False)
    ax.set_title(col)
plt.suptitle("Distribution de chaque attribut selon l'espèce")
plt.tight_layout()
plt.show()
""", tag="shot-08_boxplots")
c.code(r"""
plt.figure(figsize=(5.5, 4.5))
sns.heatmap(df.iloc[:, :4].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Matrice de corrélation")
plt.show()
""")
c.md(r"""
**Observations.** Les variables des pétales séparent très bien les espèces : *setosa* est isolée (pétales
courts et étroits), *versicolor* et *virginica* se chevauchent un peu. La largeur des sépales est la variable la
moins discriminante. Longueur et largeur des pétales sont très corrélées ($r \approx 0{,}96$).

## 6. Variables d'entrée, variable cible et découpage (3.5 et 3.6)
""")
c.code(r"""
X = iris.data            # 4 variables explicatives
y = iris.target          # cible : 0 = setosa, 1 = versicolor, 2 = virginica

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)

scaler = StandardScaler().fit(X_train)       # ajusté sur l'entraînement uniquement
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

print("X_train :", X_train.shape, " X_test :", X_test.shape)
print("Classes dans le test :", np.bincount(y_test))
""", tag="shot-09_split")

c.md(r"""
## 7. Algorithme KNN avec scikit-learn (3.7)

On choisit $k$ par **validation croisée à 5 plis** sur l'ensemble d'entraînement (le test n'est pas utilisé pour
ce choix), puis on mesure l'exactitude et le temps d'exécution (apprentissage + prédiction).
""")
c.code(r"""
ks = range(1, 26)
scores_cv = [cross_val_score(KNeighborsClassifier(n_neighbors=k), X_train_s, y_train, cv=5).mean() for k in ks]
k_opt = ks[int(np.argmax(scores_cv))]

plt.figure(figsize=(7, 3.5))
plt.plot(ks, scores_cv, marker="o")
plt.axvline(k_opt, color="red", ls="--", label=f"k retenu = {k_opt}")
plt.xlabel("k (nombre de voisins)")
plt.ylabel("Exactitude moyenne (CV 5 plis)")
plt.title("Choix de k par validation croisée")
plt.legend()
plt.show()
print("k optimal :", k_opt, "| exactitude CV :", round(max(scores_cv), 4))
""", tag="shot-10_choix_k")
c.code(r"""
t0 = time.perf_counter()
knn = KNeighborsClassifier(n_neighbors=k_opt).fit(X_train_s, y_train)
t_fit_knn = time.perf_counter() - t0
t0 = time.perf_counter()
y_pred_knn = knn.predict(X_test_s)
t_pred_knn = time.perf_counter() - t0

acc_knn = accuracy_score(y_test, y_pred_knn)
print(f"KNN (k={k_opt}) — exactitude test : {acc_knn:.4f}")
print(f"Temps apprentissage : {t_fit_knn * 1000:.2f} ms | prédiction : {t_pred_knn * 1000:.2f} ms")
print(classification_report(y_test, y_pred_knn, target_names=iris.target_names))
""", tag="shot-11_knn_resultats")
c.code(r"""
nouvelle_fleur = np.array([[5.0, 2.9, 1.0, 0.2]])
pred = knn.predict(scaler.transform(nouvelle_fleur))
print("Nouvelle fleur", nouvelle_fleur[0], "→ espèce prédite :", iris.target_names[pred][0])
""", tag="shot-12_knn_nouvelle_fleur")

c.md(r"""
## 8. Algorithme SVM implémenté sans scikit-learn (3.8)

On écrit un SVM linéaire binaire entraîné par descente de sous-gradient sur la perte charnière, puis les deux
stratégies multiclasses (un-contre-tous et un-contre-un). Seul NumPy est utilisé.
""")
c.code(r"""
class SVMLineaireBinaire:
    # SVM linéaire à marge souple : min λ/2·||w||² + (1/n)·Σ max(0, 1 − y·(w·x + b))

    def __init__(self, lam=0.01, lr=0.1, n_iter=1000):
        self.lam, self.lr, self.n_iter = lam, lr, n_iter

    def fit(self, X, y):
        y = np.where(y > 0, 1.0, -1.0)            # étiquettes {−1, +1}
        n, d = X.shape
        self.w, self.b = np.zeros(d), 0.0
        self.pertes = []
        for t in range(1, self.n_iter + 1):
            marge = y * (X @ self.w + self.b)
            viol = marge < 1                        # points mal classés ou dans la marge
            grad_w = self.lam * self.w - (y[viol, None] * X[viol]).sum(axis=0) / n
            grad_b = -y[viol].sum() / n
            pas = self.lr / np.sqrt(t)              # pas décroissant
            self.w -= pas * grad_w
            self.b -= pas * grad_b
            self.pertes.append(self.lam / 2 * self.w @ self.w + np.maximum(0, 1 - marge).mean())
        return self

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


class SVMUnContreTous:
    # Classification multiclasse : un SVM binaire par classe, on retient le score le plus élevé

    def __init__(self, **params):
        self.params = params

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.modeles = [SVMLineaireBinaire(**self.params).fit(X, (y == c).astype(int)) for c in self.classes_]
        return self

    def predict(self, X):
        scores = np.column_stack([m.decision_function(X) for m in self.modeles])
        return self.classes_[np.argmax(scores, axis=1)]


class SVMUnContreUn:
    # Classification multiclasse : un SVM binaire par paire de classes, puis vote majoritaire

    def __init__(self, **params):
        self.params = params

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.paires, self.modeles = [], []
        for i in range(len(self.classes_)):
            for j in range(i + 1, len(self.classes_)):
                masque = (y == self.classes_[i]) | (y == self.classes_[j])
                m = SVMLineaireBinaire(**self.params).fit(X[masque], (y[masque] == self.classes_[i]).astype(int))
                self.paires.append((i, j))
                self.modeles.append(m)
        return self

    def predict(self, X):
        votes = np.zeros((len(X), len(self.classes_)))
        for (i, j), m in zip(self.paires, self.modeles):
            d = m.decision_function(X) >= 0
            votes[d, i] += 1
            votes[~d, j] += 1
        return self.classes_[np.argmax(votes, axis=1)]
""", tag="shot-13_svm_code")
c.md(r"""
**Choix de la stratégie multiclasse.** On compare d'abord les deux stratégies par validation croisée sur
l'ensemble d'entraînement.
""")
c.code(r"""
from sklearn.model_selection import StratifiedKFold

def cv_scratch(classe, X, y, n_splits=5, **params):
    scores = []
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE).split(X, y):
        m = classe(**params).fit(X[tr], y[tr])
        scores.append(accuracy_score(y[va], m.predict(X[va])))
    return np.mean(scores)

for nom, classe in [("Un-contre-tous", SVMUnContreTous), ("Un-contre-un", SVMUnContreUn)]:
    print(f"{nom:15s} → exactitude CV (train) = {cv_scratch(classe, X_train_s, y_train, lam=0.01, lr=1.0, n_iter=2000):.4f}")
""", tag="shot-14a_svm_strategies")
c.md(r"""
Le un-contre-tous est moins bon : la classe *versicolor* se trouve **entre** les deux autres, donc aucun hyperplan
ne peut la séparer de « *setosa* + *virginica* ». Le un-contre-un n'a que des problèmes à deux classes, presque
séparables linéairement. On retient donc le **un-contre-un**.
""")
c.code(r"""
t0 = time.perf_counter()
svm = SVMUnContreUn(lam=0.01, lr=1.0, n_iter=2000).fit(X_train_s, y_train)
t_fit_svm = time.perf_counter() - t0
t0 = time.perf_counter()
y_pred_svm = svm.predict(X_test_s)
t_pred_svm = time.perf_counter() - t0

acc_svm = accuracy_score(y_test, y_pred_svm)
print(f"SVM (sans sklearn) — exactitude test : {acc_svm:.4f}")
print(f"Temps apprentissage : {t_fit_svm * 1000:.2f} ms | prédiction : {t_pred_svm * 1000:.3f} ms")
print(classification_report(y_test, y_pred_svm, target_names=iris.target_names))
print("Prédiction pour [5, 2.9, 1, 0.2] :",
      iris.target_names[svm.predict(scaler.transform(nouvelle_fleur))][0])
""", tag="shot-14_svm_resultats")
c.code(r"""
plt.figure(figsize=(7, 3.5))
for (i, j), m in zip(svm.paires, svm.modeles):
    plt.plot(m.pertes, label=f"{iris.target_names[i]} contre {iris.target_names[j]}")
plt.yscale("log")
plt.xlabel("Itération")
plt.ylabel("Fonction objectif (hinge + régularisation)")
plt.title("Convergence de la descente de sous-gradient")
plt.legend()
plt.show()
""", tag="shot-15_svm_convergence")

c.md("### Matrices de confusion KNN et SVM")
c.code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (nom, yp) in zip(axes, [(f"KNN (k={k_opt})", y_pred_knn), ("SVM sans sklearn", y_pred_svm)]):
    ConfusionMatrixDisplay(confusion_matrix(y_test, yp), display_labels=iris.target_names).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(nom)
plt.tight_layout()
plt.show()
""", tag="shot-16_confusion")

c.md(r"""
## 9. Comparaison KNN / SVM (3.9)

Une seule séparation train/test sur 38 fleurs donne une mesure bruitée (une erreur = 2,6 points d'exactitude).
On complète donc par une **validation croisée répétée à 5 plis** sur tout le jeu (le scaler est réajusté dans
chaque pli grâce à un `Pipeline`). Pour que scikit-learn accepte notre SVM, on l'enveloppe dans une petite classe
compatible.
""")
c.code(r"""
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RepeatedStratifiedKFold


class SVMScratchEstimator(BaseEstimator, ClassifierMixin):
    # Adaptateur : notre SVM NumPy avec l'interface fit/predict de scikit-learn
    def __init__(self, lam=0.01, lr=1.0, n_iter=2000):
        self.lam, self.lr, self.n_iter = lam, lr, n_iter

    def fit(self, X, y):
        self.m_ = SVMUnContreUn(lam=self.lam, lr=self.lr, n_iter=self.n_iter).fit(X, y)
        self.classes_ = self.m_.classes_
        return self

    def predict(self, X):
        return self.m_.predict(X)


cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)
modeles_cv = {
    f"KNN (k={k_opt}, sklearn)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k_opt)),
    "SVM linéaire (sans sklearn)": make_pipeline(StandardScaler(), SVMScratchEstimator()),
}
cv_res = {}
for nom, m in modeles_cv.items():
    t0 = time.perf_counter()
    s = cross_val_score(m, X, y, cv=cv)
    cv_res[nom] = (s.mean(), s.std(), (time.perf_counter() - t0) / len(s))

comparaison = pd.DataFrame({
    "Exactitude test": [acc_knn, acc_svm],
    "Exactitude CV (moyenne)": [v[0] for v in cv_res.values()],
    "Écart-type CV": [v[1] for v in cv_res.values()],
    "Apprentissage (ms)": [t_fit_knn * 1000, t_fit_svm * 1000],
    "Prédiction (ms)": [t_pred_knn * 1000, t_pred_svm * 1000],
}, index=list(cv_res.keys()))
comparaison.round(4)
""", tag="shot-17_comparaison")
c.code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
comparaison["Exactitude CV (moyenne)"].plot.bar(ax=axes[0], color=["#1f77b4", "#d62728"],
                                                yerr=comparaison["Écart-type CV"], capsize=4)
axes[0].set_ylim(0.8, 1.0)
axes[0].set_title("Exactitude (validation croisée)")
(comparaison[["Apprentissage (ms)", "Prédiction (ms)"]]).plot.bar(ax=axes[1], logy=True)
axes[1].set_title("Temps d'exécution (échelle log)")
for ax in axes:
    ax.tick_params(axis="x", rotation=0)
plt.tight_layout()
plt.show()
""", tag="shot-18_comparaison_graphe")
c.md(r"""
**Analyse.**
- **Exactitude :** les deux modèles sont très proches (95 à 96 % en validation croisée, le SVM étant légèrement devant). *Setosa* est
  toujours bien reconnue ; les rares erreurs concernent *versicolor* et *virginica*, qui se chevauchent.
- **Temps :** le KNN n'apprend presque rien (il stocke les données) mais calcule des distances à chaque
  prédiction. Le SVM demande une phase d'apprentissage itérative (2 000 itérations × 3 paires), puis prédit
  avec un simple produit scalaire, ce qui est plus rapide qu'une recherche de voisins.
- Sur un petit jeu comme Iris, les deux temps restent de l'ordre de la milliseconde. Sur de gros volumes, le coût
  de prédiction du KNN (proportionnel à la taille du jeu d'entraînement) devient le point faible.

## 10. Question bonus (3.10) : autres approches

On ajoute un arbre de décision, une forêt aléatoire, un réseau de neurones MLP, un Bayes naïf gaussien et le `SVC`
de scikit-learn (pour valider notre SVM), avec le même protocole de validation croisée.
""")
c.code(r"""
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

bonus = {
    f"KNN (k={k_opt})": KNeighborsClassifier(n_neighbors=k_opt),
    "SVM sans sklearn": SVMScratchEstimator(),
    "SVC linéaire (sklearn)": SVC(kernel="linear"),
    "SVC RBF (sklearn)": SVC(kernel="rbf"),
    "Arbre de décision": DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
    "Forêt aléatoire": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "Réseau de neurones MLP": MLPClassifier(hidden_layer_sizes=(16,), max_iter=2000, random_state=RANDOM_STATE),
    "Régression logistique": LogisticRegression(max_iter=1000),
    "Bayes naïf gaussien": GaussianNB(),
}
lignes = []
for nom, m in bonus.items():
    pipe = make_pipeline(StandardScaler(), m)
    t0 = time.perf_counter()
    s = cross_val_score(pipe, X, y, cv=cv)
    t_cv = (time.perf_counter() - t0) / len(s)
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    acc_t = accuracy_score(y_test, pipe.predict(X_test))
    t_tt = time.perf_counter() - t0
    lignes.append([nom, s.mean(), s.std(), acc_t, t_cv * 1000, t_tt * 1000])

etude = pd.DataFrame(lignes, columns=["Modèle", "Exactitude CV", "Écart-type", "Exactitude test",
                                      "Temps / pli (ms)", "Fit + predict (ms)"]).set_index("Modèle")
etude.sort_values("Exactitude CV", ascending=False).round(4)
""", tag="shot-19_bonus_tableau")
c.code(r"""
plt.figure(figsize=(12, 5))
arbre = DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE).fit(X_train, y_train)
plot_tree(arbre, feature_names=df.columns[:4], class_names=iris.target_names, filled=True, rounded=True)
plt.title("Arbre de décision (profondeur 3) appris sur l'ensemble d'entraînement")
plt.show()
""", tag="shot-20_arbre")
c.md(r"""
## 11. Conclusion

- Le jeu Iris est facile : tous les modèles dépassent 93 % d'exactitude en validation croisée. *Setosa* est
  séparable linéairement ; la difficulté se limite à la frontière *versicolor* / *virginica*.
- Notre **SVM écrit avec NumPy** (perte charnière, descente de sous-gradient, un-contre-un) obtient des
  résultats du même niveau que le `SVC` linéaire de scikit-learn, ce qui valide l'implémentation.
- Le **KNN** est le plus simple à mettre en œuvre et donne une bonne exactitude, mais son coût se reporte sur la
  prédiction. Le **SVM** coûte plus à l'apprentissage et prédit très vite.
- L'arbre de décision a l'avantage d'être lisible : il montre que la largeur et la longueur des pétales
  suffisent presque à classer les fleurs.
- La nouvelle fleur $[5,\ 2{,}9,\ 1,\ 0{,}2]$ est classée **setosa** par les deux modèles.
""")

c.ecrire("tp1_classification_iris/TP1_Classification_Iris_KNN_SVM.ipynb")
