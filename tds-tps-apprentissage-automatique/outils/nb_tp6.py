from nbhelpers import Carnet, entete

c = Carnet()
c.md(entete("TP 6 : Réseau de neurones et apprentissage non supervisé en médecine",
            "Prédiction du diabète par cartes auto-organisatrices de Kohonen (SOM) et ACP"),
     tag="shot-01_entete")

c.md(r"""
## 1. Définition du problème

On veut regrouper les patientes du jeu *Pima Indians Diabetes Database* (8 caractéristiques cliniques) à l'aide
d'une **carte auto-organisatrice de Kohonen** (*Self-Organizing Map*, SOM). C'est un réseau de neurones à **une
seule couche** de neurones disposés sur une grille 2D. Chaque neurone devient le « prototype » d'un ensemble de
patientes similaires (les patientes dont il est le **neurone vainqueur**). L'apprentissage est **non supervisé** :
l'étiquette `Outcome` (0 = sain, 1 = diabétique) n'est utilisée qu'**après** l'apprentissage, pour interpréter la
carte et mesurer la qualité des groupes (exactitude, matrice de confusion).

Architecture de la solution :
1. **Préparation et mise à l'échelle** : SOM utilise des distances euclidiennes, donc les variables doivent avoir
   la même échelle ;
2. **Réduction de dimension (ACP)** : les 8 paramètres sont réduits à 2 composantes principales ;
3. **Clustering avec SOM** : les patientes sont réparties en groupes, qu'on relie ensuite à la présence ou à
   l'absence de diabète.

## 2. Description des méthodes (4.1)

**Carte de Kohonen.** La carte est une grille de $L \times C$ neurones. Chaque neurone $j$ a une position fixe
$r_j$ sur la grille et un vecteur de poids $w_j \in \mathbb{R}^d$ (même dimension que les données). Pour chaque
exemple $x$ présenté au réseau :
1. **Compétition** : on cherche le neurone vainqueur (*Best Matching Unit*)
   $c = \arg\min_j \lVert x - w_j \rVert$ ;
2. **Coopération** : les voisins du vainqueur sur la grille sont aussi mis à jour, selon un voisinage gaussien
   $h_{cj}(t) = \exp\!\left(-\dfrac{\lVert r_c - r_j\rVert^2}{2\sigma(t)^2}\right)$ ;
3. **Adaptation** : $w_j \leftarrow w_j + \eta(t)\, h_{cj}(t)\,(x - w_j)$.

Le taux d'apprentissage $\eta(t)$ et le rayon $\sigma(t)$ diminuent au cours du temps : la carte s'organise
d'abord globalement, puis s'affine localement. Résultat : des patientes proches dans l'espace des 8 variables
ont des neurones vainqueurs proches sur la carte (**préservation de la topologie**).

**Qualité d'une carte.**
- *Erreur de quantification* : distance moyenne entre chaque exemple et le poids de son vainqueur ;
- *Erreur topographique* : proportion d'exemples dont le 1er et le 2e meilleur neurone ne sont pas voisins sur
  la grille ;
- *U-matrice* : distance moyenne entre chaque neurone et ses voisins. Les zones de forte distance séparent des
  groupes.

**De la carte aux classes.** Deux façons de répartir les patientes en deux groupes :
- **SOM à 2 neurones** (grille $1\times2$) : chaque neurone est un groupe, comme un k-means avec $k = 2$ ;
- **Grande carte étiquetée** : chaque neurone reçoit la classe majoritaire des patientes d'entraînement qu'il
  gagne ; une nouvelle patiente reçoit l'étiquette de son neurone vainqueur.

**ACP.** Projection des données standardisées sur les axes de variance maximale (vecteurs propres de la matrice
de covariance), ici pour passer de 8 à 2 dimensions.
""")

c.code(r"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, recall_score, precision_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, adjusted_rand_score)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 100
RANDOM_STATE = 42
""", tag="shot-02_imports")

c.md("## 3. Importation et exploration des données (4.2)")
c.code(r"""
df = pd.read_csv("../data/diabetes.csv")
print("Dimensions :", df.shape)
print("Clés (colonnes) :", list(df.columns))
print("\nRépartition de Outcome :\n", df["Outcome"].value_counts())
df.head()
""", tag="shot-03_chargement")
c.code(r"""
df.describe().T
""", tag="shot-04_describe")

c.md(r"""
## 4. Prétraitement (4.3)

Les zéros de `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` et `BMI` sont des valeurs manquantes : on les
remplace par la médiane de l'entraînement. L'énoncé demande **une** des trois méthodes de mise à l'échelle ; on
les compare rapidement, puis on retient la meilleure pour la suite.
""")
c.code(r"""
cols_zero = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print("Zéros remplacés :", (df[cols_zero] == 0).sum().to_dict())
df[cols_zero] = df[cols_zero].replace(0, np.nan)
X = df.drop(columns="Outcome")
y = df["Outcome"].values
""", tag="shot-05_zeros")

c.md("## 5. Découpage entraînement / test (4.4)")
c.code(r"""
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
medianes = X_train.median()
X_train, X_test = X_train.fillna(medianes), X_test.fillna(medianes)
print("Entraînement :", X_train.shape, np.bincount(y_train), "| Test :", X_test.shape, np.bincount(y_test))
""", tag="shot-06_split")

c.md(r"""
## 6. Implémentation de la carte de Kohonen (4.5)

La SOM est écrite avec NumPy (scikit-learn ne la propose pas). L'apprentissage est fait **par lots** : à chaque
époque, chaque neurone devient la moyenne des exemples pondérée par le voisinage $h_{cj}$. C'est la version
« batch » de la règle de Kohonen ; elle est déterministe et converge plus vite que la version en ligne.
""")
c.code(r"""
class SOM:
    # Carte auto-organisatrice de Kohonen (apprentissage par lots, voisinage gaussien)

    def __init__(self, lignes=10, colonnes=10, n_epochs=100, sigma0=None, sigma_fin=0.5, graine=0):
        self.L, self.C, self.n_epochs = lignes, colonnes, n_epochs
        self.sigma0 = sigma0 if sigma0 is not None else max(lignes, colonnes) / 2
        self.sigma_fin = sigma_fin
        self.rng = np.random.default_rng(graine)
        # positions (ligne, colonne) des neurones sur la grille
        self.pos = np.array([(i, j) for i in range(lignes) for j in range(colonnes)], dtype=float)
        self.d2_grille = ((self.pos[:, None, :] - self.pos[None, :, :]) ** 2).sum(-1)

    def _distances(self, X):
        # distances au carré entre chaque exemple et chaque neurone : (n, L*C)
        return (X**2).sum(1)[:, None] - 2 * X @ self.W.T + (self.W**2).sum(1)[None, :]

    def vainqueurs(self, X):
        return np.argmin(self._distances(np.asarray(X, float)), axis=1)

    def fit(self, X):
        X = np.asarray(X, float)
        # initialisation : neurones tirés parmi les exemples
        self.W = X[self.rng.choice(len(X), self.L * self.C, replace=len(X) < self.L * self.C)].copy()
        self.erreurs = []
        for t in range(self.n_epochs):
            # rayon de voisinage décroissant exponentiellement
            sigma = self.sigma0 * (self.sigma_fin / self.sigma0) ** (t / max(1, self.n_epochs - 1))
            bmu = self.vainqueurs(X)                                    # compétition
            h = np.exp(-self.d2_grille[bmu] / (2 * sigma**2))           # coopération : (n, L*C)
            self.W = (h.T @ X) / h.sum(0)[:, None]                      # adaptation (moyenne pondérée)
            self.erreurs.append(self.erreur_quantification(X))
        return self

    def erreur_quantification(self, X):
        return np.sqrt(np.maximum(self._distances(np.asarray(X, float)).min(1), 0)).mean()

    def erreur_topographique(self, X):
        d = self._distances(np.asarray(X, float))
        deux = np.argsort(d, axis=1)[:, :2]
        ecart = np.abs(self.pos[deux[:, 0]] - self.pos[deux[:, 1]]).max(1)
        return np.mean(ecart > 1)

    def u_matrice(self):
        U = np.zeros(self.L * self.C)
        for k in range(self.L * self.C):
            voisins = np.where(self.d2_grille[k] == 1)[0]
            U[k] = np.linalg.norm(self.W[voisins] - self.W[k], axis=1).mean()
        return U.reshape(self.L, self.C)

    def etiqueter(self, X, y):
        # chaque neurone reçoit la classe majoritaire des exemples qu'il gagne (sinon celle du neurone gagnant
        # le plus proche sur la grille)
        bmu = self.vainqueurs(X)
        self.comptes = np.zeros((self.L * self.C, 2))
        np.add.at(self.comptes, (bmu, y), 1)
        actifs = self.comptes.sum(1) > 0
        lab = np.full(self.L * self.C, -1)
        lab[actifs] = self.comptes[actifs].argmax(1)
        for k in np.where(~actifs)[0]:
            proche = np.where(actifs)[0][np.argmin(self.d2_grille[k, actifs])]
            lab[k] = lab[proche]
        self.etiquettes = lab
        return self

    def predict(self, X):
        return self.etiquettes[self.vainqueurs(X)]
""", tag="shot-07_som_code")

c.md(r"""
### 6.1 Choix de la mise à l'échelle et de la taille de la carte

On évalue chaque scaler et plusieurs tailles de carte par validation croisée **sur l'entraînement seulement**
(les neurones sont étiquetés avec les plis d'apprentissage, l'exactitude est mesurée sur le pli de validation).
""")
c.code(r"""
from sklearn.model_selection import StratifiedKFold

cv5 = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
scalers = {"MinMax": MinMaxScaler, "Standard": StandardScaler, "Robust": RobustScaler}
lignes = []
for nom, Sc in scalers.items():
    for taille in [2, 5, 8, 12]:
        s = []
        for tr, va in cv5.split(X_train, y_train):
            sc = Sc().fit(X_train.iloc[tr])
            A, B = sc.transform(X_train.iloc[tr]), sc.transform(X_train.iloc[va])
            forme = (1, 2) if taille == 2 else (taille, taille)
            som = SOM(*forme, n_epochs=60, graine=RANDOM_STATE).fit(A).etiqueter(A, y_train[tr])
            s.append(accuracy_score(y_train[va], som.predict(B)))
        lignes.append([nom, "1×2" if taille == 2 else f"{taille}×{taille}", np.mean(s)])
choix = pd.DataFrame(lignes, columns=["Scaler", "Carte", "Exactitude CV"])
choix.pivot(index="Carte", columns="Scaler", values="Exactitude CV").loc[["1×2", "5×5", "8×8", "12×12"]].round(4)
""", tag="shot-08_choix")
c.md(r"""
La carte **1×2** (deux neurones) correspond exactement à « répartir les patientes en deux groupes » ; les cartes
plus grandes forment plus de groupes, chacun étiqueté par la classe majoritaire. On retient le
**StandardScaler** (préconisé par l'énoncé et stable pour toutes les tailles) et deux configurations : la carte
**1×2** et une carte **8×8** pour la visualisation.
""")

c.code(r"""
scaler = StandardScaler().fit(X_train)
Xs_tr, Xs_te = scaler.transform(X_train), scaler.transform(X_test)


def evaluer_som(nom, A, B, forme, n_epochs=100):
    t0 = time.perf_counter()
    som = SOM(*forme, n_epochs=n_epochs, graine=RANDOM_STATE).fit(A).etiqueter(A, y_train)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    yp = som.predict(B)
    t_pred = time.perf_counter() - t0
    return som, yp, {"Approche": nom, "Carte": f"{forme[0]}×{forme[1]}",
                     "Exactitude": accuracy_score(y_test, yp), "Précision": precision_score(y_test, yp),
                     "Rappel": recall_score(y_test, yp), "F1": f1_score(y_test, yp),
                     "ARI": adjusted_rand_score(y_test, som.vainqueurs(B)) if forme == (1, 2) else np.nan,
                     "Err. quantification": som.erreur_quantification(B),
                     "Err. topographique": som.erreur_topographique(B) if forme != (1, 2) else np.nan,
                     "Apprentissage (ms)": 1000 * t_fit, "Prédiction (ms)": 1000 * t_pred}


resultats, preds, cartes = [], {}, {}
for forme in [(1, 2), (8, 8)]:
    som, yp, r = evaluer_som("SOM sur 8 variables", Xs_tr, Xs_te, forme)
    resultats.append(r)
    preds[f"SOM {forme[0]}×{forme[1]} (8D)"] = yp
    cartes[forme] = som
pd.DataFrame(resultats).set_index(["Approche", "Carte"]).round(4)
""", tag="shot-09_som_8d")
c.code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (nom, yp) in zip(axes, preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, yp), display_labels=["Sain", "Diabétique"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{nom}\nexactitude {accuracy_score(y_test, yp):.3f}")
plt.tight_layout()
plt.show()
""", tag="shot-10_som_8d_confusion")

c.md("### 6.2 Visualisation de la carte 8×8")
c.code(r"""
som = cartes[(8, 8)]
bmu_tr = som.vainqueurs(Xs_tr)
taux = np.full(64, np.nan)
np.divide(som.comptes[:, 1], som.comptes.sum(1), out=taux, where=som.comptes.sum(1) > 0)

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
plt.colorbar(axes[0].imshow(som.u_matrice(), cmap="bone_r"), ax=axes[0])
axes[0].set_title("U-matrice (foncé = grande distance entre voisins)")
plt.colorbar(axes[1].imshow(som.comptes.sum(1).reshape(8, 8), cmap="Blues"), ax=axes[1])
axes[1].set_title("Nombre de patientes par neurone (hits)")
im = axes[2].imshow(taux.reshape(8, 8), cmap="RdYlGn_r", vmin=0, vmax=1)
plt.colorbar(im, ax=axes[2], label="proportion de diabétiques")
for k in range(64):
    i, j = divmod(k, 8)
    axes[2].text(j, i, "D" if som.etiquettes[k] == 1 else "", ha="center", va="center", fontsize=9, weight="bold")
axes[2].set_title("Proportion de diabétiques par neurone\n(D = neurone étiqueté « diabétique »)")
for ax in axes:
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.grid(False)
plt.tight_layout()
plt.show()
""", tag="shot-11_cartes")
c.code(r"""
fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
for k, ax in enumerate(axes.ravel()):
    plan = scaler.inverse_transform(som.W)[:, k].reshape(8, 8)
    plt.colorbar(ax.imshow(plan, cmap="viridis"), ax=ax, fraction=0.046)
    ax.set_title(X.columns[k])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
plt.suptitle("Plans de composantes : valeur de chaque variable (unités d'origine) sur la carte 8×8")
plt.tight_layout()
plt.show()
""", tag="shot-12_plans_composantes")
c.code(r"""
plt.figure(figsize=(7, 3.4))
plt.plot(cartes[(8, 8)].erreurs, label="Carte 8×8")
plt.plot(cartes[(1, 2)].erreurs, label="Carte 1×2")
plt.xlabel("Époque")
plt.ylabel("Erreur de quantification (train)")
plt.title("Convergence de l'apprentissage de la SOM")
plt.legend()
plt.show()
""", tag="shot-13_convergence")
c.md(r"""
**Lecture des cartes.** Les plans de composantes montrent que la carte s'est organisée selon les variables
cliniques : le glucose élevé occupe la moitié gauche et le bas de la carte, l'âge et les grossesses le haut
gauche, l'IMC et le pli cutané le bas. Les neurones étiquetés « diabétique » (D) se trouvent justement dans la
zone gauche et basse, où le glucose dépasse environ 140 mg/dL. La partie droite de la carte (glucose bas, jeunes
patientes) ne contient presque pas de diabétiques. La U-matrice est la plus foncée en bas à gauche : ces neurones
représentent des patientes atypiques (insuline très élevée), éloignées du reste de la carte.

## 7. Analyse en composantes principales (4.6)
""")
c.code(r"""
acp = PCA().fit(Xs_tr)
var = acp.explained_variance_ratio_
print(pd.DataFrame({"Variance (%)": 100 * var, "Cumul (%)": 100 * np.cumsum(var)},
                   index=[f"CP{i + 1}" for i in range(8)]).round(2).T)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
sns.heatmap(pd.DataFrame(acp.components_[:2].T, index=X.columns, columns=["CP1", "CP2"]),
            annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0])
axes[0].set_title("Contributions des variables aux deux premiers axes")
Z = acp.transform(Xs_tr)[:, :2]
for k, col, nom in [(0, "#2a9d8f", "Sain"), (1, "#e76f51", "Diabétique")]:
    axes[1].scatter(Z[y_train == k, 0], Z[y_train == k, 1], s=12, alpha=0.6, color=col, label=nom)
axes[1].set(xlabel=f"CP1 ({100 * var[0]:.1f} %)", ylabel=f"CP2 ({100 * var[1]:.1f} %)",
            title="Patientes dans le premier plan factoriel")
axes[1].legend()
plt.tight_layout()
plt.show()
""", tag="shot-14_acp")
c.md(r"""
**Explication.** CP1 (≈ 29 %) a des contributions positives sur toutes les variables (glucose, IMC, pli cutané,
âge…) : c'est un axe de « risque clinique global ». CP2 (≈ 19 %) oppose l'âge et les grossesses à la corpulence
(IMC, pli cutané). Le plan ne garde qu'environ **48 %** de la variance : on gagne en simplicité et en lisibilité,
mais on perd de l'information.

## 8. SOM sur les données réduites par ACP (4.7)
""")
c.code(r"""
t0 = time.perf_counter()
acp2 = PCA(n_components=2).fit(Xs_tr)
Z_tr, Z_te = acp2.transform(Xs_tr), acp2.transform(Xs_te)
t_acp = time.perf_counter() - t0

preds_acp, cartes_acp = {}, {}
for forme in [(1, 2), (8, 8)]:
    som2, yp, r = evaluer_som("ACP (2 CP) + SOM", Z_tr, Z_te, forme)
    r["Apprentissage (ms)"] += 1000 * t_acp
    resultats.append(r)
    preds_acp[f"ACP + SOM {forme[0]}×{forme[1]}"] = yp
    cartes_acp[forme] = som2
pd.DataFrame(resultats[2:]).set_index(["Approche", "Carte"]).round(4)
""", tag="shot-15_som_acp")
c.code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (nom, yp) in zip(axes, preds_acp.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, yp), display_labels=["Sain", "Diabétique"]).plot(
        ax=ax, cmap="Oranges", colorbar=False)
    ax.set_title(f"{nom}\nexactitude {accuracy_score(y_test, yp):.3f}")
plt.tight_layout()
plt.show()
""", tag="shot-16_som_acp_confusion")
c.code(r"""
som2 = cartes_acp[(8, 8)]
xx, yy = np.meshgrid(np.linspace(Z_tr[:, 0].min() - 0.5, Z_tr[:, 0].max() + 0.5, 300),
                     np.linspace(Z_tr[:, 1].min() - 0.5, Z_tr[:, 1].max() + 0.5, 300))
zz = som2.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
plt.figure(figsize=(8.5, 6.5))
plt.contourf(xx, yy, zz, alpha=0.15, cmap="coolwarm")
for k, col, nom in [(0, "#2a9d8f", "Sain"), (1, "#e76f51", "Diabétique")]:
    plt.scatter(Z_tr[y_train == k, 0], Z_tr[y_train == k, 1], s=10, alpha=0.5, color=col, label=nom)
W = som2.W.reshape(8, 8, 2)
for i in range(8):                               # maillage de la carte dans le plan de l'ACP
    plt.plot(W[i, :, 0], W[i, :, 1], color="black", lw=0.8)
    plt.plot(W[:, i, 0], W[:, i, 1], color="black", lw=0.8)
plt.scatter(som2.W[:, 0], som2.W[:, 1], c=["#e63946" if e else "#1d3557" for e in som2.etiquettes],
            s=40, zorder=3, edgecolor="white")
plt.xlabel("CP1")
plt.ylabel("CP2")
plt.title("Carte 8×8 dépliée dans le plan de l'ACP (neurones rouges = « diabétique »)")
plt.legend()
plt.show()
""", tag="shot-17_maillage")
c.md(r"""
Dans le plan de l'ACP, on voit la carte « se déplier » pour couvrir le nuage de points tout en gardant sa
structure de grille : deux neurones voisins sur la grille restent proches dans l'espace des données. C'est la
propriété de **préservation de la topologie** des cartes de Kohonen.

## 9. Comparaison des deux approches (4.8)
""")
c.code(r"""
tab = pd.DataFrame(resultats).set_index(["Approche", "Carte"])
tab.round(4)
""", tag="shot-18_comparaison_tableau")
c.code(r"""
# Stabilité : moyenne sur 20 découpages aléatoires (StandardScaler, médianes du train)
scores = {k: [] for k in ["SOM 1×2 (8D)", "SOM 8×8 (8D)", "ACP + SOM 1×2", "ACP + SOM 8×8"]}
temps = {k: [] for k in scores}
for graine in range(20):
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, stratify=y, random_state=graine)
    m = Xa.median()
    sc = StandardScaler().fit(Xa.fillna(m))
    A, B = sc.transform(Xa.fillna(m)), sc.transform(Xb.fillna(m))
    p = PCA(2).fit(A)
    for nom, (tA, tB) in {"8D": (A, B), "ACP": (p.transform(A), p.transform(B))}.items():
        for forme in [(1, 2), (8, 8)]:
            cle = f"SOM {forme[0]}×{forme[1]} (8D)" if nom == "8D" else f"ACP + SOM {forme[0]}×{forme[1]}"
            t0 = time.perf_counter()
            s = SOM(*forme, n_epochs=100, graine=0).fit(tA).etiqueter(tA, ya)
            temps[cle].append(1000 * (time.perf_counter() - t0))
            scores[cle].append(accuracy_score(yb, s.predict(tB)))
stab = pd.DataFrame({k: [np.mean(v), np.std(v), np.mean(temps[k])] for k, v in scores.items()},
                    index=["Exactitude moyenne", "Écart-type", "Temps d'apprentissage (ms)"]).T
stab.round(4)
""", tag="shot-19_stabilite")
c.code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
stab["Exactitude moyenne"].plot.bar(ax=axes[0], yerr=stab["Écart-type"], capsize=4,
                                    color=["#1d3557", "#457b9d", "#e76f51", "#f4a261"], rot=0)
axes[0].axhline(np.mean(y == 0), color="grey", ls="--", lw=1, label="Classe majoritaire")
axes[0].set_ylim(0.5, 0.85)
axes[0].set_title("Exactitude moyenne (20 découpages)")
axes[0].legend()
stab["Temps d'apprentissage (ms)"].plot.bar(ax=axes[1], color="#2a9d8f", rot=0)
axes[1].set_title("Temps d'apprentissage moyen (ms)")
for ax in axes:
    ax.tick_params(axis="x", labelsize=8)
plt.tight_layout()
plt.show()
""", tag="shot-20_comparaison_graphes")
c.md(r"""
## 10. Conclusion

- La **carte de Kohonen** regroupe les patientes sans utiliser le diagnostic. Une fois ses neurones étiquetés, la
  carte **8×8** retrouve le diagnostic pour **72 %** des patientes du test (72 % en moyenne sur 20 découpages),
  au-dessus de la classe majoritaire (65 %) et au niveau du k-means du TP 4.
- La **carte 1×2** répond directement à l'énoncé (deux groupes) : elle se comporte comme un k-means à deux
  centres (≈ 66–69 % d'exactitude). Elle a le **meilleur rappel des diabétiques** (0,70), au prix de plus de
  fausses alertes. La carte 8×8 donne des groupes plus fins et des **visualisations** (U-matrice, plans de
  composantes, proportion de diabétiques par neurone) qui montrent quelles combinaisons de variables
  caractérisent les patientes à risque.
- **ACP + SOM** : en 2 dimensions, la carte se déplie dans le plan factoriel et se lit directement. Son erreur
  topographique est nulle et son erreur de quantification beaucoup plus faible (on ne mesure plus que 2
  coordonnées). Mais l'exactitude ne progresse pas : identique pour la carte 1×2, plus faible pour la carte 8×8
  (≈ 70 % en moyenne contre 72 %), car le premier plan ne garde que 48 % de la variance. Avec seulement 8
  variables, le temps d'apprentissage reste de quelques dizaines de millisecondes dans les deux cas : le gain de
  calcul de l'ACP est négligeable ici et deviendrait intéressant avec beaucoup plus de variables.
- **Limites** : comme pour tout clustering, les groupes suivent la structure des données et pas forcément le
  diagnostic. Les deux classes se chevauchent fortement, ce qui plafonne l'exactitude. La SOM est surtout un outil
  d'**exploration** et de **segmentation** ; pour prédire, un modèle supervisé (TP 2, TP 5 : ≈ 77 %) reste
  préférable.
""")

c.ecrire("tp6_som_kohonen/TP6_SOM_Kohonen_Diabete.ipynb")
