from nbhelpers import Carnet, entete

c = Carnet()
c.md(entete("TP 4 : Apprentissage non supervisé en médecine",
            "Prédiction du diabète avec les k-moyennes (k-means) et l'analyse en composantes principales (ACP)"),
     tag="shot-01_entete")

c.md(r"""
## 1. Définition du problème

On veut répartir des patientes en **groupes de risque** (« risque élevé » / « risque faible » de diabète) **sans
utiliser l'étiquette** pendant l'apprentissage : c'est de l'**apprentissage non supervisé**. L'étiquette
`Outcome` du jeu *Pima Indians Diabetes* sert seulement **après coup**, pour mesurer si les groupes trouvés
correspondent au diagnostic réel.

Architecture de la solution :
1. **Préparation et mise à l'échelle** : les indicateurs (glycémie, IMC, âge, …) n'ont pas les mêmes unités ; on
   les ramène à une échelle commune pour qu'aucun ne domine le calcul des distances.
2. **Réduction de dimension (ACP)** : les 8 paramètres cliniques sont réduits à 2 composantes principales, ce qui
   enlève une partie du bruit et permet de visualiser les patientes en 2D.
3. **Clustering (k-means)** : les patientes sont réparties en $k = 2$ groupes.

## 2. Description des méthodes (4.1)

**Mise à l'échelle.**
- `MinMaxScaler` : $x' = \dfrac{x - x_{min}}{x_{max} - x_{min}} \in [0, 1]$, sensible aux valeurs extrêmes ;
- `StandardScaler` : $x' = \dfrac{x - \mu}{\sigma}$ (moyenne 0, écart-type 1) ;
- `RobustScaler` : $x' = \dfrac{x - \text{médiane}}{Q_3 - Q_1}$, peu sensible aux valeurs aberrantes.

**k-means.** On cherche $k$ centres $\mu_1,\dots,\mu_k$ qui minimisent l'inertie intra-classe
$\sum_{i}\min_j \lVert x_i - \mu_j\rVert^2$. L'algorithme de Lloyd alterne deux étapes jusqu'à convergence :
(1) affecter chaque point au centre le plus proche ; (2) recalculer chaque centre comme la moyenne de ses points.
L'initialisation *k-means++* et plusieurs redémarrages (`n_init`) évitent les mauvais minima locaux.

Les numéros de clusters (0/1) sont arbitraires. Pour calculer une exactitude, on associe chaque cluster à la
classe **majoritaire de ses membres dans l'ensemble d'entraînement**, puis on applique cette correspondance au
test.

**ACP.** On diagonalise la matrice de covariance des données centrées : les vecteurs propres sont les **axes
principaux** (combinaisons linéaires des variables) et les valeurs propres donnent la **variance expliquée** par
chaque axe. On garde les premières composantes, qui concentrent le plus d'information.

**Évaluation.** Exactitude et matrice de confusion (après association cluster → classe), **indice de Rand
ajusté** (ARI : 0 = hasard, 1 = accord parfait) et **coefficient de silhouette** (qualité géométrique des
groupes, entre −1 et 1).
""")

c.code(r"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, confusion_matrix, ConfusionMatrixDisplay, adjusted_rand_score,
                             silhouette_score, recall_score)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 100
RANDOM_STATE = 42
""", tag="shot-02_imports")

c.md("## 3. Importation et exploration des données (4.2)")
c.code(r"""
df = pd.read_csv("../data/diabetes.csv")
print("Dimensions :", df.shape)
print("Colonnes   :", list(df.columns))
print("\nRépartition de Outcome :\n", df["Outcome"].value_counts())
df.head()
""", tag="shot-03_chargement")
c.code(r"""
df.describe().T
""", tag="shot-04_describe")

c.md(r"""
## 4. Prétraitement (4.3)

### 4.1 Valeurs impossibles

Des zéros dans `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` et `BMI` sont des valeurs manquantes. On les
remplace par `NaN` puis par la médiane (calculée sur l'entraînement, après le découpage).
""")
c.code(r"""
cols_zero = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print("Zéros par colonne :\n", (df[cols_zero] == 0).sum())
df[cols_zero] = df[cols_zero].replace(0, np.nan)
""", tag="shot-05_zeros")

c.md("### 4.2 Découpage entraînement / test (4.4)")
c.code(r"""
X = df.drop(columns="Outcome")
y = df["Outcome"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
medianes = X_train.median()
X_train, X_test = X_train.fillna(medianes), X_test.fillna(medianes)
print("Entraînement :", X_train.shape, "| Test :", X_test.shape)
""", tag="shot-06_split")

c.md("### 4.3 Mise à l'échelle : MinMaxScaler, StandardScaler et RobustScaler (4.3.1)")
c.code(r"""
scalers = {"MinMax": MinMaxScaler(), "Standard": StandardScaler(), "Robust": RobustScaler()}
donnees = {}
for nom, sc in scalers.items():
    sc.fit(X_train)                                  # ajusté sur l'entraînement uniquement
    donnees[nom] = (sc.transform(X_train), sc.transform(X_test))

resume = pd.DataFrame({nom: {"min": tr.min(), "max": tr.max(), "moyenne": tr.mean(), "écart-type": tr.std()}
                       for nom, (tr, te) in donnees.items()}).T
resume.round(3)
""", tag="shot-07_scalers")
c.code(r"""
fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
sns.boxplot(data=X_train, ax=axes[0])
axes[0].set_title("Données brutes")
for ax, (nom, (tr, te)) in zip(axes[1:], donnees.items()):
    sns.boxplot(data=pd.DataFrame(tr, columns=X.columns), ax=ax)
    ax.set_title(f"{nom}Scaler")
for ax in axes:
    ax.tick_params(axis="x", rotation=60, labelsize=8)
plt.tight_layout()
plt.show()
""", tag="shot-08_scalers_boxplot")
c.md(r"""
Sans mise à l'échelle, `Insulin` (jusqu'à 846) écrase toutes les autres variables. `MinMaxScaler` ramène tout dans
$[0,1]$ ; `StandardScaler` centre et réduit ; `RobustScaler` utilise la médiane et l'écart interquartile, donc les
valeurs extrêmes d'insuline restent visibles comme points aberrants sans écraser les autres valeurs.

## 5. k-means sur les 8 variables (4.5)
""")
c.code(r"""
def associer_clusters(clusters_train, y_train):
    # Associe chaque numéro de cluster à la classe majoritaire de ses membres (entraînement)
    return {c: np.bincount(y_train[clusters_train == c]).argmax() for c in np.unique(clusters_train)}


def kmeans_evaluer(nom, Xtr, Xte, k=2):
    t0 = time.perf_counter()
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xtr)
    t_fit = time.perf_counter() - t0
    corr = associer_clusters(km.labels_, y_train)
    t0 = time.perf_counter()
    c_te = km.predict(Xte)
    t_pred = time.perf_counter() - t0
    y_pred = np.array([corr[c] for c in c_te])
    return km, y_pred, {
        "Approche": nom,
        "Exactitude test": accuracy_score(y_test, y_pred),
        "Rappel diabétiques": recall_score(y_test, y_pred),
        "ARI test": adjusted_rand_score(y_test, c_te),
        "Silhouette (train)": silhouette_score(Xtr, km.labels_),
        "Temps fit (ms)": 1000 * t_fit,
        "Temps prédiction (ms)": 1000 * t_pred,
    }


res_brut, preds_brut = [], {}
for nom, (tr, te) in donnees.items():
    km, yp, r = kmeans_evaluer(f"k-means 8D + {nom}", tr, te)
    res_brut.append(r)
    preds_brut[nom] = yp
pd.DataFrame(res_brut).set_index("Approche").round(4)
""", tag="shot-09_kmeans_8d")
c.code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (nom, yp) in zip(axes, preds_brut.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, yp), display_labels=["Sain", "Diabétique"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"k-means 8D, {nom}\nexactitude {accuracy_score(y_test, yp):.3f}")
plt.tight_layout()
plt.show()
""", tag="shot-10_kmeans_8d_confusion")
c.code(r"""
# Méthode du coude et silhouette (StandardScaler) : k = 2 est-il naturel ?
Xs_tr = donnees["Standard"][0]
ks = range(2, 9)
inerties, sils = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs_tr)
    inerties.append(km.inertia_)
    sils.append(silhouette_score(Xs_tr, km.labels_))
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
axes[0].plot(ks, inerties, marker="o")
axes[0].set(xlabel="k", ylabel="Inertie intra-classe", title="Méthode du coude")
axes[1].plot(ks, sils, marker="o", color="#e76f51")
axes[1].set(xlabel="k", ylabel="Silhouette", title="Coefficient de silhouette")
plt.tight_layout()
plt.show()
""", tag="shot-11_coude")

c.md(r"""
## 6. Analyse en composantes principales (4.6)

L'ACP est appliquée aux données **standardisées** (sinon les variables à grande variance, comme l'insuline,
domineraient les axes).
""")
c.code(r"""
Xs_tr, Xs_te = donnees["Standard"]
acp_complete = PCA().fit(Xs_tr)
var = acp_complete.explained_variance_ratio_
tab_var = pd.DataFrame({"Valeur propre": acp_complete.explained_variance_,
                        "Variance expliquée (%)": 100 * var,
                        "Cumul (%)": 100 * np.cumsum(var)},
                       index=[f"CP{i + 1}" for i in range(len(var))])
tab_var.round(2)
""", tag="shot-12_acp_variance_tableau")
c.code(r"""
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(tab_var.index, tab_var["Variance expliquée (%)"], color="#264653", label="Variance de la composante")
ax.plot(tab_var.index, tab_var["Cumul (%)"], marker="o", color="#e76f51", label="Variance cumulée")
ax.axhline(80, color="grey", ls="--", lw=1)
ax.set_ylabel("%")
ax.set_title("Éboulis des valeurs propres (scree plot)")
ax.legend()
plt.show()
""", tag="shot-13_acp_eboulis")
c.code(r"""
charges = pd.DataFrame(acp_complete.components_[:2].T, index=X.columns, columns=["CP1", "CP2"])
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.heatmap(charges, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0])
axes[0].set_title("Contributions des variables (loadings) à CP1 et CP2")
cercle = plt.Circle((0, 0), 1, fill=False, color="grey")
axes[1].add_patch(cercle)
corr_var = charges * np.sqrt(acp_complete.explained_variance_[:2])
for v, (a, b) in corr_var.iterrows():
    axes[1].arrow(0, 0, a, b, head_width=0.03, color="#1d3557")
    axes[1].text(a * 1.1, b * 1.1, v, fontsize=9, ha="center")
axes[1].set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), xlabel=f"CP1 ({100 * var[0]:.1f} %)",
            ylabel=f"CP2 ({100 * var[1]:.1f} %)", title="Cercle des corrélations")
axes[1].set_aspect("equal")
plt.tight_layout()
plt.show()
""", tag="shot-14_acp_cercle")
c.code(r"""
acp2 = PCA(n_components=2).fit(Xs_tr)
Z_tr, Z_te = acp2.transform(Xs_tr), acp2.transform(Xs_te)
plt.figure(figsize=(7.5, 5.5))
for k, col, nom in [(0, "#2a9d8f", "Sain"), (1, "#e76f51", "Diabétique")]:
    plt.scatter(Z_tr[y_train == k, 0], Z_tr[y_train == k, 1], s=14, alpha=0.6, color=col, label=nom)
plt.xlabel(f"CP1 ({100 * var[0]:.1f} % de la variance)")
plt.ylabel(f"CP2 ({100 * var[1]:.1f} % de la variance)")
plt.title("Projection des patientes sur le premier plan factoriel (vraies étiquettes)")
plt.legend()
plt.show()
""", tag="shot-15_acp_projection")
c.md(r"""
**Interprétation de l'ACP.**
- Les deux premières composantes ne retiennent qu'environ **48 %** de la variance (il en faut 5 pour dépasser
  80 %) : les 8 variables cliniques sont assez peu redondantes.
- **CP1** a des contributions positives sur presque toutes les variables (glucose, IMC, pli cutané, insuline,
  âge, …) : c'est un axe de « **gravité clinique globale** ». Les diabétiques sont surtout à droite de cet axe.
- **CP2** oppose l'**âge et le nombre de grossesses** (contributions positives) à l'**IMC, au pedigree
  diabétique et à l'épaisseur du pli cutané** (contributions négatives) : c'est un axe « âge / corpulence ».
- Sur le plan CP1–CP2, les deux classes se chevauchent largement : aucun regroupement non supervisé ne pourra les
  séparer parfaitement.

## 7. k-means sur les données réduites par ACP (4.7)

Pour chaque scaler, on applique l'ACP à 2 composantes (ajustée sur l'entraînement) puis k-means avec $k=2$.
""")
c.code(r"""
res_acp, preds_acp, modeles_acp = [], {}, {}
for nom, (tr, te) in donnees.items():
    t0 = time.perf_counter()
    acp = PCA(n_components=2).fit(tr)
    t_acp = time.perf_counter() - t0
    ztr, zte = acp.transform(tr), acp.transform(te)
    km, yp, r = kmeans_evaluer(f"ACP (2 CP) + k-means + {nom}", ztr, zte)
    r["Temps fit (ms)"] += 1000 * t_acp            # on compte aussi le temps de l'ACP
    r["Variance retenue (%)"] = 100 * acp.explained_variance_ratio_.sum()
    res_acp.append(r)
    preds_acp[nom] = yp
    modeles_acp[nom] = (acp, km, ztr)
pd.DataFrame(res_acp).set_index("Approche").round(4)
""", tag="shot-16_kmeans_acp")
c.code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (nom, yp) in zip(axes, preds_acp.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, yp), display_labels=["Sain", "Diabétique"]).plot(
        ax=ax, cmap="Oranges", colorbar=False)
    ax.set_title(f"ACP + k-means, {nom}\nexactitude {accuracy_score(y_test, yp):.3f}")
plt.tight_layout()
plt.show()
""", tag="shot-17_kmeans_acp_confusion")
c.code(r"""
acp, km, ztr = modeles_acp["Standard"]
corr = associer_clusters(km.labels_, y_train)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
# Frontière de décision du k-means dans le plan factoriel
xx, yy = np.meshgrid(np.linspace(ztr[:, 0].min() - 1, ztr[:, 0].max() + 1, 300),
                     np.linspace(ztr[:, 1].min() - 1, ztr[:, 1].max() + 1, 300))
zz = np.vectorize(corr.get)(km.predict(np.c_[xx.ravel(), yy.ravel()])).reshape(xx.shape)
for ax, titre, couleurs in [(axes[0], "Clusters trouvés par k-means", None),
                            (axes[1], "Vraies étiquettes", y_train)]:
    ax.contourf(xx, yy, zz, alpha=0.15, cmap="coolwarm")
    if couleurs is None:
        lab = np.vectorize(corr.get)(km.labels_)
        ax.scatter(ztr[:, 0], ztr[:, 1], c=lab, cmap="coolwarm", s=12, alpha=0.7)
    else:
        ax.scatter(ztr[:, 0], ztr[:, 1], c=couleurs, cmap="coolwarm", s=12, alpha=0.7)
    ax.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1], marker="X", s=250, c="black",
               label="Centres")
    ax.set(xlabel="CP1", ylabel="CP2", title=titre)
    ax.legend()
plt.suptitle("ACP (StandardScaler) + k-means : bleu = « risque faible », rouge = « risque élevé »")
plt.tight_layout()
plt.show()
""", tag="shot-18_kmeans_acp_plan")

c.md("## 8. Comparaison des deux approches (4.8)")
c.code(r"""
comparaison = pd.concat([pd.DataFrame(res_brut), pd.DataFrame(res_acp)]).set_index("Approche")
comparaison.round(4)
""", tag="shot-19_comparaison_tableau")
c.code(r"""
fig, axes = plt.subplots(1, 3, figsize=(17, 4))
noms = list(donnees)
x = np.arange(len(noms))
for ax, col in zip(axes, ["Exactitude test", "Silhouette (train)", "Temps fit (ms)"]):
    ax.bar(x - 0.2, [r[col] for r in res_brut], 0.4, label="k-means sur 8 variables")
    ax.bar(x + 0.2, [r[col] for r in res_acp], 0.4, label="ACP (2 CP) + k-means")
    ax.set_xticks(x, noms)
    ax.set_title(col)
axes[0].axhline(np.mean(y_test == 0), color="grey", ls="--", lw=1, label="Classe majoritaire")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
""", tag="shot-20_comparaison_graphes")
c.code(r"""
# Stabilité : moyenne sur 20 découpages aléatoires (StandardScaler)
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

scores = {"k-means 8D": [], "ACP + k-means": []}
for graine in range(20):
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, stratify=y, random_state=graine)
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(Xa)
    A, B = prep.transform(Xa), prep.transform(Xb)
    for nom, (tA, tB) in {"k-means 8D": (A, B),
                          "ACP + k-means": tuple(PCA(2).fit(A).transform(M) for M in (A, B))}.items():
        km = KMeans(2, n_init=10, random_state=0).fit(tA)
        corr = {c: np.bincount(ya[km.labels_ == c]).argmax() for c in range(2)}
        scores[nom].append(accuracy_score(yb, [corr[c] for c in km.predict(tB)]))
pd.DataFrame({k: [np.mean(v), np.std(v)] for k, v in scores.items()}, index=["Exactitude moyenne", "Écart-type"]).round(4)
""", tag="shot-21_stabilite")
c.md(r"""
## 9. Conclusion

- **k-means trouve des groupes de risque qui ont un sens** : avec `MinMaxScaler`, environ **70 %** des patientes
  du test sont dans le groupe qui correspond à leur diagnostic, sans qu'aucune étiquette ait servi à
  l'apprentissage. Le cluster « risque élevé » regroupe les patientes plus âgées, avec une glycémie et un IMC plus
  élevés (centre ≈ 137 mg/dL de glucose et 41 ans, contre ≈ 108 mg/dL et 26 ans pour l'autre groupe).
- **Le choix du scaler est déterminant**, car k-means repose sur des distances euclidiennes :
  - `MinMaxScaler` donne la meilleure exactitude (≈ 0,70) et le meilleur ARI ;
  - `StandardScaler` donne une exactitude plus faible sur ce découpage (≈ 0,66), mais le meilleur **rappel des
    diabétiques** (≈ 0,67), et ≈ 0,70 en moyenne sur 20 découpages ;
  - `RobustScaler` donne une partition **inutile** : un petit cluster de ≈ 37 patientes à valeurs extrêmes
    (insuline, pli cutané) contre tout le reste. Sa silhouette est très élevée (≈ 0,76) mais son exactitude est
    au niveau de la classe majoritaire. Une **bonne silhouette ne garantit donc pas** des groupes utiles.
- **ACP + k-means** : réduire à 2 composantes donne une exactitude légèrement meilleure ou égale à celle de k-means
  sur 8 variables (0,708 contre 0,701 avec MinMax ; 0,701 contre 0,699 en moyenne sur 20 découpages), avec une
  **silhouette nettement meilleure** et une **visualisation directe**. Les temps restent de quelques dizaines de
  millisecondes : l'ACP ajoute un petit coût, mais chaque itération de k-means coûte moins cher en dimension 2.
  Les écarts de temps entre scalers sont surtout dus au bruit de mesure (démarrage des threads).
- **Limites** : les deux classes se chevauchent fortement (le premier plan ne garde que ≈ 48 % de la variance
  avec StandardScaler) et l'ARI reste faible (< 0,16). L'approche non supervisée sert à **segmenter** et à
  **explorer**, pas à remplacer un classifieur supervisé (TP 2 : environ 77 %).
""")

c.ecrire("tp4_kmeans_acp/TP4_KMeans_ACP_Diabete.ipynb")
