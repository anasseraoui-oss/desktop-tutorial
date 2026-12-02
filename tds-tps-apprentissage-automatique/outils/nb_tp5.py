from nbhelpers import Carnet, entete

c = Carnet()
c.md(entete("TP 5 : Réseau de neurones artificiel et apprentissage supervisé en médecine",
            "Prédiction du diabète avec un perceptron multicouche (MLP) entraîné par rétropropagation du gradient"),
     tag="shot-01_entete")

c.md(r"""
## 1. Définition du problème

On veut prédire la présence (1) ou l'absence (0) de diabète à partir de **8 caractéristiques médicales** du jeu
*Pima Indians Diabetes Database* : nombre de grossesses, glucose, pression artérielle, épaisseur du pli cutané,
insuline, IMC, facteur héréditaire (DPF) et âge. C'est une **classification binaire supervisée**. Le modèle est un
**perceptron multicouche (MLP)** qui renvoie une probabilité de maladie.

Architecture de la solution :
1. **Préparation et mise à l'échelle** des variables (MinMax, Standard, Robust) pour une échelle commune et une
   descente de gradient plus rapide ;
2. **Réduction de dimension par ACP** : les 8 paramètres sont réduits à 2 composantes principales ;
3. **Classification par MLP** : le réseau apprend à séparer les deux classes.

## 2. Description des méthodes (4.1)

**Neurone formel.** Un neurone calcule $a = f(w\cdot x + b)$ : une combinaison linéaire pondérée des entrées, plus
un biais, passée dans une fonction d'activation $f$.

**Perceptron multicouche.** Les neurones sont organisés en couches : une **couche d'entrée** (8 neurones, un par
variable), une ou deux **couches cachées** avec activation **ReLU** $f(z) = \max(0, z)$, et une **couche de sortie**
d'un neurone avec activation **sigmoïde** $\sigma(z) = 1/(1+e^{-z})$, qui donne $P(\text{diabète}\mid x)$.

**Propagation avant.** Pour chaque couche $l$ : $z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}$ et $a^{(l)} = f(z^{(l)})$.

**Fonction de perte.** On utilise l'entropie croisée binaire
$L = -\frac1n\sum_i \left[y_i\log\hat p_i + (1-y_i)\log(1-\hat p_i)\right]$, plus une pénalité L2
$\frac{\alpha}{2}\lVert W\rVert^2$.

**Rétropropagation du gradient.** La règle de dérivation en chaîne donne les gradients couche par couche, de la
sortie vers l'entrée. Pour la sortie sigmoïde avec entropie croisée : $\delta^{(L)} = \hat p - y$. Puis
$\delta^{(l)} = (W^{(l+1)})^\top \delta^{(l+1)} \odot f'(z^{(l)})$, $\ \partial L/\partial W^{(l)} = \delta^{(l)}(a^{(l-1)})^\top$.
Les poids sont mis à jour par descente de gradient ; l'optimiseur **Adam** adapte le pas pour chaque poids.

**ACP.** Projection sur les axes de variance maximale (vecteurs propres de la matrice de covariance), utilisée ici
pour réduire l'entrée du réseau de 8 à 2 dimensions.
""")

c.code(r"""
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, classification_report, ConfusionMatrixDisplay)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 100
RANDOM_STATE = 42
""", tag="shot-02_imports")

c.md("## 3. Importation et exploration des données (4.2)")
c.code(r"""
df = pd.read_csv("../data/diabetes.csv")
print("Dimensions :", df.shape)
print("Clés (colonnes) :", list(df.columns))
print("\nRépartition de la cible Outcome :\n", df["Outcome"].value_counts())
df.head()
""", tag="shot-03_chargement")
c.code(r"""
df.info()
df.describe().T
""", tag="shot-04_describe")
c.code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
df.groupby("Outcome").mean().T.plot.bar(ax=axes[0], logy=True, color=["#2a9d8f", "#e76f51"], rot=45)
axes[0].set_title("Moyenne de chaque variable selon Outcome (échelle log)")
sns.heatmap(df.corr()[["Outcome"]].drop("Outcome").sort_values("Outcome", ascending=False),
            annot=True, cmap="Reds", ax=axes[1])
axes[1].set_title("Corrélation de chaque variable avec Outcome")
plt.tight_layout()
plt.show()
""", tag="shot-05_visualisation")

c.md(r"""
## 4. Prétraitement (4.3)

Les zéros des colonnes `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` et `BMI` sont des valeurs
manquantes : on les remplace par `NaN`, puis par la médiane de l'entraînement. Ensuite on compare les trois
méthodes de mise à l'échelle.
""")
c.code(r"""
cols_zero = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print("Zéros remplacés par NaN :", int((df[cols_zero] == 0).sum().sum()))
df[cols_zero] = df[cols_zero].replace(0, np.nan)

X = df.drop(columns="Outcome")
y = df["Outcome"].values
""", tag="shot-06_zeros")

c.md("## 5. Découpage entraînement / test (4.4)")
c.code(r"""
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
medianes = X_train.median()
X_train, X_test = X_train.fillna(medianes), X_test.fillna(medianes)

scalers = {"MinMax": MinMaxScaler(), "Standard": StandardScaler(), "Robust": RobustScaler()}
donnees = {nom: (sc.fit(X_train).transform(X_train), sc.transform(X_test)) for nom, sc in scalers.items()}

print("Entraînement :", X_train.shape, np.bincount(y_train), "| Test :", X_test.shape, np.bincount(y_test))
fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
for ax, (nom, (tr, te)) in zip(axes, donnees.items()):
    sns.boxplot(data=pd.DataFrame(tr, columns=X.columns), ax=ax)
    ax.set_title(f"{nom}Scaler (entraînement)")
    ax.tick_params(axis="x", rotation=60, labelsize=8)
plt.tight_layout()
plt.show()
""", tag="shot-07_split_scalers")

c.md(r"""
## 6. MLPClassifier sur les 8 variables (4.5)

Architecture : 8 entrées → une ou deux couches cachées (ReLU) → 1 sortie sigmoïde (la sortie `logistic` que
`MLPClassifier` utilise automatiquement en classification binaire). Optimiseur Adam et régularisation L2 `alpha`
pour limiter le surapprentissage (avec 614 exemples, un arrêt précoce sur 10 % des données s'est révélé trop
instable).

On choisit l'architecture et `alpha` par validation croisée à 5 plis sur l'entraînement. Le tableau ci-dessous
montre la grille pour StandardScaler. Le meilleur `alpha` dépend de l'échelle des entrées (une pénalité L2 forte
empêche les poids de grandir assez quand les entrées sont petites, comme avec MinMax), donc la recherche est
**refaite pour chaque scaler** dans `entrainer_evaluer`.
""")
c.code(r"""
cv5 = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
grille = []
for archi in [(8,), (16, 8), (32, 16)]:
    for alpha in [1e-4, 1e-2, 1.0, 3.0]:
        m = MLPClassifier(hidden_layer_sizes=archi, activation="relu", solver="adam", alpha=alpha,
                          max_iter=1000, random_state=RANDOM_STATE)
        s = cross_val_score(m, donnees["Standard"][0], y_train, cv=cv5)
        grille.append([str(archi), alpha, s.mean(), s.std()])
grille = pd.DataFrame(grille, columns=["Architecture", "alpha", "Exactitude CV", "Écart-type"])
grille.pivot(index="Architecture", columns="alpha", values="Exactitude CV").round(4)
""", tag="shot-08_grille")
c.code(r"""
from sklearn.model_selection import GridSearchCV

GRILLE = {"hidden_layer_sizes": [(8,), (16, 8), (32, 16)], "alpha": [1e-4, 1e-2, 1.0, 3.0]}


def creer_mlp(archi=(16, 8), alpha=1.0):
    return MLPClassifier(hidden_layer_sizes=archi, activation="relu", solver="adam", alpha=alpha,
                         learning_rate_init=1e-3, max_iter=1000, random_state=RANDOM_STATE)


def entrainer_evaluer(nom, Xtr, Xte):
    # 1) choix des hyperparamètres par validation croisée sur l'entraînement
    gs = GridSearchCV(creer_mlp(), GRILLE, cv=cv5, n_jobs=-1).fit(Xtr, y_train)
    archi, alpha = gs.best_params_["hidden_layer_sizes"], gs.best_params_["alpha"]
    # 2) apprentissage chronométré du modèle retenu, puis évaluation sur le test
    t0 = time.perf_counter()
    m = creer_mlp(archi, alpha).fit(Xtr, y_train)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    yp = m.predict(Xte)
    t_pred = time.perf_counter() - t0
    proba = m.predict_proba(Xte)[:, 1]
    return m, yp, {"Approche": nom, "Couches cachées": str(archi), "alpha": alpha,
                   "Exactitude CV (train)": gs.best_score_, "Exactitude": accuracy_score(y_test, yp),
                   "Précision": precision_score(y_test, yp), "Rappel": recall_score(y_test, yp),
                   "F1": f1_score(y_test, yp), "AUC": roc_auc_score(y_test, proba),
                   "Itérations": m.n_iter_, "Apprentissage (ms)": 1000 * t_fit,
                   "Prédiction (ms)": 1000 * t_pred}


res_8d, preds_8d, mlps_8d = [], {}, {}
for nom, (tr, te) in donnees.items():
    m, yp, r = entrainer_evaluer(f"MLP 8D + {nom}", tr, te)
    res_8d.append(r)
    preds_8d[nom] = yp
    mlps_8d[nom] = m
pd.DataFrame(res_8d).set_index("Approche").round(4)
""", tag="shot-09_mlp_8d")
c.code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (nom, yp) in zip(axes, preds_8d.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, yp), display_labels=["Sain", "Diabétique"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"MLP 8D, {nom}\nexactitude {accuracy_score(y_test, yp):.3f}")
plt.tight_layout()
plt.show()
print(classification_report(y_test, preds_8d["Standard"], target_names=["Sain", "Diabétique"]))
""", tag="shot-10_mlp_8d_confusion")
c.code(r"""
plt.figure(figsize=(7.5, 4))
for nom, m in mlps_8d.items():
    plt.plot(m.loss_curve_, label=f"{nom} : {m.hidden_layer_sizes}, alpha={m.alpha} ({m.n_iter_} itérations)")
plt.title("Courbe d'apprentissage : perte d'entraînement (entropie croisée + L2)")
plt.xlabel("Époque")
plt.ylabel("Perte")
plt.legend()
plt.show()
""", tag="shot-11_courbes_apprentissage")

c.md(r"""
### Implémentation de la rétropropagation avec NumPy

Pour montrer ce que fait `MLPClassifier`, on écrit un réseau 8 → 16 → 8 → 1 (ReLU puis sigmoïde) avec propagation
avant, rétropropagation du gradient et descente de gradient par mini-lots.
""")
c.code(r"""
class MLPNumpy:
    def __init__(self, couches=(8, 16, 8, 1), lr=0.05, n_epochs=300, taille_lot=32, alpha=1e-3, graine=0):
        rng = np.random.default_rng(graine)
        # Initialisation de He, adaptée à ReLU
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(couches[:-1], couches[1:])]
        self.b = [np.zeros(b) for b in couches[1:]]
        self.lr, self.n_epochs, self.taille_lot, self.alpha, self.rng = lr, n_epochs, taille_lot, alpha, rng

    @staticmethod
    def _sigmoide(z):
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    def _avant(self, X):
        activations, zs = [X], []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = activations[-1] @ W + b
            zs.append(z)
            derniere = i == len(self.W) - 1
            activations.append(self._sigmoide(z) if derniere else np.maximum(0, z))
        return activations, zs

    def fit(self, X, y):
        y = y.reshape(-1, 1).astype(float)
        self.pertes = []
        for _ in range(self.n_epochs):
            idx = self.rng.permutation(len(X))
            for debut in range(0, len(X), self.taille_lot):
                lot = idx[debut:debut + self.taille_lot]
                acts, zs = self._avant(X[lot])
                delta = (acts[-1] - y[lot]) / len(lot)          # sortie sigmoïde + entropie croisée
                for l in range(len(self.W) - 1, -1, -1):        # rétropropagation, de la sortie vers l'entrée
                    grad_W = acts[l].T @ delta + self.alpha * self.W[l]
                    grad_b = delta.sum(axis=0)
                    if l > 0:
                        delta = (delta @ self.W[l].T) * (zs[l - 1] > 0)   # dérivée de ReLU
                    self.W[l] -= self.lr * grad_W
                    self.b[l] -= self.lr * grad_b
            p = np.clip(self.predict_proba(X), 1e-9, 1 - 1e-9)
            self.pertes.append(-np.mean(y[:, 0] * np.log(p) + (1 - y[:, 0]) * np.log(1 - p)))
        return self

    def predict_proba(self, X):
        return self._avant(X)[0][-1][:, 0]

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


Xs_tr, Xs_te = donnees["Standard"]
t0 = time.perf_counter()
mlp_np = MLPNumpy(n_epochs=200).fit(Xs_tr, y_train)
t_np = time.perf_counter() - t0
y_np = mlp_np.predict(Xs_te)
print(f"MLP NumPy (rétropropagation écrite à la main) : exactitude test = {accuracy_score(y_test, y_np):.4f}, "
      f"AUC = {roc_auc_score(y_test, mlp_np.predict_proba(Xs_te)):.4f}, apprentissage {t_np:.2f} s")
plt.figure(figsize=(7, 3.2))
plt.plot(mlp_np.pertes)
plt.xlabel("Époque")
plt.ylabel("Entropie croisée (train)")
plt.title("Convergence du MLP écrit avec NumPy")
plt.show()
""", tag="shot-12_mlp_numpy")
c.md(r"""
La perte d'entraînement diminue régulièrement : la rétropropagation fonctionne. Avec une régularisation faible
et beaucoup d'époques, ce réseau finirait par **surapprendre** (perte d'entraînement qui baisse sans gain sur le
test). C'est pourquoi on régularise `MLPClassifier` avec `alpha`.

## 7. Analyse en composantes principales (4.6)
""")
c.code(r"""
acp = PCA().fit(Xs_tr)
var = acp.explained_variance_ratio_
print(pd.DataFrame({"Variance (%)": 100 * var, "Cumul (%)": 100 * np.cumsum(var)},
                   index=[f"CP{i + 1}" for i in range(8)]).round(2).T)

fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
axes[0].bar(range(1, 9), 100 * var, color="#264653")
axes[0].plot(range(1, 9), 100 * np.cumsum(var), marker="o", color="#e76f51")
axes[0].set(xlabel="Composante", ylabel="%", title="Variance expliquée et cumulée")
sns.heatmap(pd.DataFrame(acp.components_[:2].T, index=X.columns, columns=["CP1", "CP2"]),
            annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1])
axes[1].set_title("Contributions des variables")
Z = acp.transform(Xs_tr)[:, :2]
for k, col, nom in [(0, "#2a9d8f", "Sain"), (1, "#e76f51", "Diabétique")]:
    axes[2].scatter(Z[y_train == k, 0], Z[y_train == k, 1], s=12, alpha=0.6, color=col, label=nom)
axes[2].set(xlabel="CP1", ylabel="CP2", title="Patientes dans le plan CP1–CP2")
axes[2].legend()
plt.tight_layout()
plt.show()
""", tag="shot-13_acp")
c.md(r"""
**Explication des résultats de l'ACP.** CP1 (≈ 29 % de la variance) a des contributions positives sur toutes les
variables, surtout le glucose, l'IMC, le pli cutané et l'âge : c'est un indice global de « profil à risque ». CP2
(≈ 19 %) oppose l'âge et les grossesses à la corpulence (IMC, pli cutané). Le plan CP1–CP2 ne garde qu'environ
**48 %** de l'information, et il faut 5 composantes pour dépasser 80 %. On s'attend donc à ce qu'un MLP sur 2
composantes perde un peu de performance, mais il devient beaucoup plus simple et se visualise.

## 8. MLPClassifier sur les données réduites par ACP (4.7)
""")
c.code(r"""
res_acp, preds_acp, modeles_acp = [], {}, {}
for nom, (tr, te) in donnees.items():
    t0 = time.perf_counter()
    acp2 = PCA(n_components=2).fit(tr)
    t_acp = time.perf_counter() - t0
    ztr, zte = acp2.transform(tr), acp2.transform(te)
    m, yp, r = entrainer_evaluer(f"ACP (2 CP) + MLP + {nom}", ztr, zte)
    r["Apprentissage (ms)"] += 1000 * t_acp
    r["Variance retenue (%)"] = 100 * acp2.explained_variance_ratio_.sum()
    res_acp.append(r)
    preds_acp[nom] = yp
    modeles_acp[nom] = (acp2, m, ztr)
pd.DataFrame(res_acp).set_index("Approche").round(4)
""", tag="shot-14_mlp_acp")
c.code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (nom, yp) in zip(axes, preds_acp.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, yp), display_labels=["Sain", "Diabétique"]).plot(
        ax=ax, cmap="Oranges", colorbar=False)
    ax.set_title(f"ACP + MLP, {nom}\nexactitude {accuracy_score(y_test, yp):.3f}")
plt.tight_layout()
plt.show()
""", tag="shot-15_mlp_acp_confusion")
c.code(r"""
acp2, m, ztr = modeles_acp["Standard"]
zte = acp2.transform(donnees["Standard"][1])
xx, yy = np.meshgrid(np.linspace(ztr[:, 0].min() - 1, ztr[:, 0].max() + 1, 300),
                     np.linspace(ztr[:, 1].min() - 1, ztr[:, 1].max() + 1, 300))
pp = m.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
plt.figure(figsize=(8, 6))
cs = plt.contourf(xx, yy, pp, levels=20, cmap="RdYlGn_r", alpha=0.6)
plt.colorbar(cs, label="P(diabète) prédite par le MLP")
plt.contour(xx, yy, pp, levels=[0.5], colors="black", linewidths=2)
for k, mk, nom in [(0, "o", "Sain (test)"), (1, "^", "Diabétique (test)")]:
    plt.scatter(zte[y_test == k, 0], zte[y_test == k, 1], marker=mk, s=30, edgecolor="k",
                c="white" if k == 0 else "#e63946", label=nom)
plt.xlabel("CP1")
plt.ylabel("CP2")
plt.title("Frontière de décision non linéaire du MLP dans le plan de l'ACP (StandardScaler)")
plt.legend()
plt.show()
""", tag="shot-16_frontiere")

c.md("## 9. Comparaison des deux approches (4.8)")
c.code(r"""
comp = pd.concat([pd.DataFrame(res_8d), pd.DataFrame(res_acp)]).set_index("Approche")
comp.round(4)
""", tag="shot-17_comparaison_tableau")
c.code(r"""
fig, axes = plt.subplots(1, 3, figsize=(17, 4))
noms = list(donnees)
x = np.arange(len(noms))
for ax, col in zip(axes, ["Exactitude", "AUC", "Apprentissage (ms)"]):
    ax.bar(x - 0.2, [r[col] for r in res_8d], 0.4, label="MLP sur 8 variables")
    ax.bar(x + 0.2, [r[col] for r in res_acp], 0.4, label="ACP (2 CP) + MLP")
    ax.set_xticks(x, noms)
    ax.set_title(col)
axes[0].set_ylim(0.5, 0.85)
axes[1].set_ylim(0.5, 0.9)
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
""", tag="shot-18_comparaison_graphes")
c.code(r"""
# Comparaison robuste : validation croisée à 10 plis sur tout le jeu (StandardScaler,
# hyperparamètres retenus pour StandardScaler en 8D)
p_std = res_8d[1]
creer = lambda: creer_mlp(eval(p_std["Couches cachées"]), p_std["alpha"])
cv10 = StratifiedKFold(10, shuffle=True, random_state=RANDOM_STATE)
pipes = {
    "MLP 8 variables": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), creer()),
    "ACP 2 CP + MLP": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA(2), creer()),
    "ACP 5 CP (>80 %) + MLP": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA(5), creer()),
}
lignes = []
for nom, p in pipes.items():
    t0 = time.perf_counter()
    s = cross_val_score(p, X, y, cv=cv10)
    lignes.append([nom, s.mean(), s.std(), 1000 * (time.perf_counter() - t0) / 10])
pd.DataFrame(lignes, columns=["Approche", "Exactitude CV10", "Écart-type", "Temps par pli (ms)"]).set_index("Approche").round(4)
""", tag="shot-19_cv10")
c.md(r"""
## 10. Conclusion

- Le **perceptron multicouche** (couches cachées ReLU, sortie sigmoïde, optimiseur Adam, régularisation L2) prédit
  le diabète avec **≈ 77 % d'exactitude en validation croisée à 10 plis** (71 à 74 % sur le jeu de test) et une
  **AUC ≈ 0,80**, au même niveau que KNN, SVM et forêt aléatoire (TP 2).
- La **régularisation L2** est le réglage le plus important : sur 614 exemples, les réseaux peu régularisés
  surapprennent ($\alpha = 10^{-4}$ : ≈ 74–76 % en CV, contre ≈ 79 % avec $\alpha = 3$). Le bon $\alpha$ dépend du
  scaler : avec MinMax (entrées dans [0, 1]), une pénalité trop forte empêche les poids de grandir assez, et le
  réseau prédit alors toujours « sain ». C'est pour cela que les hyperparamètres sont choisis séparément pour
  chaque scaler.
- Notre **implémentation NumPy de la rétropropagation** (≈ 73 % d'exactitude, AUC ≈ 0,79) obtient le même niveau
  que `MLPClassifier`. On voit bien que l'apprentissage repose sur la propagation avant, la rétropropagation du
  gradient et la descente de gradient.
- **ACP + MLP** :
  - avec 2 composantes (≈ 48 % de la variance pour StandardScaler), l'exactitude baisse (≈ 74 % en CV10 contre
    77 %), mais le modèle se visualise (frontière de décision non linéaire dans le plan CP1–CP2) et
    l'apprentissage est environ deux fois plus court ;
  - avec 5 composantes (> 80 % de la variance), on se rapproche du modèle complet (≈ 75 %) ;
  - avec **RobustScaler**, l'ACP garde 96 % de la variance sur 2 axes, mais ces axes décrivent surtout les
    **valeurs extrêmes d'insuline et de pli cutané**, peu liées au diagnostic. L'exactitude chute (≈ 64 %). Une
    forte variance expliquée ne veut pas dire une forte information utile pour la classe.
- Le **rappel des diabétiques** reste le point faible (≈ 0,50 à 0,57) : en pratique médicale, il faudrait abaisser
  le seuil de décision ou pondérer la classe minoritaire.
""")

c.ecrire("tp5_rna_mlp/TP5_RNA_MLP_Diabete.ipynb")
