from nbhelpers import Carnet, entete

c = Carnet()
c.md(entete("TP 7 : Apprentissage profond, réseau de neurones convolutif (CNN)",
            "Détection du cancer du sein (carcinome canalaire invasif) sur des images histopathologiques"),
     tag="shot-01_entete")

c.md(r"""
## 1. Définition du problème

On veut concevoir, entraîner et évaluer un **réseau de neurones convolutif (CNN)** qui classe automatiquement des
images histopathologiques de tissu mammaire en deux classes :
- **0 : tissu sain** (IDC négatif) ;
- **1 : tissu cancéreux**, carcinome canalaire invasif (IDC positif).

Le jeu de données est *Breast Histopathology Images* (Kaggle, Paul Mooney) : des patchs de **50×50 pixels** extraits
de lames entières de 279 patientes (277 524 patchs au total, dont environ 28 % IDC positifs).

En milieu médical, la métrique critique est le **rappel** (sensibilité) de la classe cancéreuse : un faux négatif
est un cancer non détecté.

## 2. Description des méthodes (4.1)

**Convolution (Conv2D).** Un filtre de petite taille (ici 3×3) glisse sur l'image ; en chaque position, il calcule
une somme pondérée des pixels voisins, plus un biais. Chaque filtre apprend à détecter un motif local (bord,
texture, noyau cellulaire…). Les poids sont **partagés** sur toute l'image, donc le nombre de paramètres reste
faible et la détection est invariante par translation. Une couche produit autant de **cartes de
caractéristiques** que de filtres.

**ReLU.** $f(z) = \max(0, z)$ : une non-linéarité simple qui évite l'évanouissement du gradient.

**Sous-échantillonnage (MaxPooling2D).** On garde le maximum de chaque fenêtre 2×2 : la taille de la carte est
divisée par 2, ce qui réduit le calcul et rend le réseau plus robuste aux petits déplacements. Empiler
convolution et pooling permet de détecter des motifs de plus en plus grands et abstraits.

**Classifieur dense et Dropout.** Après les blocs convolutifs, les cartes sont aplaties (`Flatten`) puis passent
dans une couche entièrement connectée (`Dense`). Le **Dropout (50 %)** désactive au hasard la moitié des neurones
à chaque pas d'apprentissage, ce qui empêche le réseau de dépendre de quelques neurones et limite le
**surapprentissage**. La sortie est un neurone **sigmoïde**, qui donne $P(\text{IDC}\mid \text{image})$.

**Apprentissage.** Fonction de perte *binary cross-entropy*
$L = -\frac1n\sum_i\left[y_i\log\hat p_i + (1-y_i)\log(1-\hat p_i)\right]$, minimisée par l'optimiseur **Adam**
(descente de gradient à pas adaptatif). Les gradients sont calculés par rétropropagation à travers les couches
convolutives.

**Évaluation.** Matrice de confusion, rapport de classification (précision, rappel, F1), courbe ROC et AUC.
""")

c.code(r"""
import os, io, time, glob, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay, classification_report,
                             roc_auc_score, RocCurveDisplay, precision_recall_curve, accuracy_score,
                             recall_score, precision_score, f1_score)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 100
GRAINE = 42
random.seed(GRAINE)
np.random.seed(GRAINE)
tf.random.set_seed(GRAINE)
print("TensorFlow", tf.__version__, "| Keras", keras.__version__)
""", tag="shot-02_imports")

c.md(r"""
## 3. Importation des données depuis Kaggle (4.2)

Sur un poste avec un compte Kaggle, le jeu complet (≈ 3 Go) se télécharge avec `kagglehub` (ou
`kaggle datasets download -d paultimothymooney/breast-histopathology-images`). Il est organisé en dossiers
`<patiente>/<classe 0 ou 1>/*.png`.

Pour que le notebook s'exécute aussi sans identifiants Kaggle (et dans un temps raisonnable sur CPU), on utilise
sinon un **miroir public du même jeu** (licence CC0) publié sur Hugging Face, dont on prend un **échantillon de
27 700 patchs** (deux fichiers Parquet). La fonction ci-dessous choisit automatiquement la source disponible.
""")
c.code(r"""
DOSSIER = "../data/histopathologie"
MIROIR = "https://huggingface.co/datasets/dbzadnen/breast-histopathology-images/resolve/main/data/"
FICHIERS_MIROIR = ["validation-00000-of-00001.parquet", "test-00000-of-00001.parquet"]


def lister_kaggle(n_max=30000):
    # 1) dossier Kaggle déjà présent, ou 2) téléchargement avec kagglehub si un compte est configuré
    racines = glob.glob(os.path.join(DOSSIER, "**", "IDC_regular_ps50_idx5"), recursive=True)
    if not racines:
        try:
            import kagglehub
            racines = [kagglehub.dataset_download("paultimothymooney/breast-histopathology-images")]
        except Exception as e:
            print("Kaggle indisponible :", type(e).__name__)
            return None
    chemins = glob.glob(os.path.join(racines[0], "**", "*.png"), recursive=True)
    random.Random(GRAINE).shuffle(chemins)
    chemins = chemins[:n_max]
    etiquettes = [int(os.path.basename(os.path.dirname(p))) for p in chemins]
    return [open(p, "rb").read() for p in chemins], np.array(etiquettes)


def lister_miroir():
    import urllib.request
    os.makedirs(DOSSIER, exist_ok=True)
    tables = []
    for f in FICHIERS_MIROIR:
        chemin = os.path.join(DOSSIER, f.split("-")[0] + ".parquet")
        if not os.path.exists(chemin):
            print("Téléchargement de", f, "...")
            urllib.request.urlretrieve(MIROIR + f, chemin)
        tables.append(pd.read_parquet(chemin))
    d = pd.concat(tables, ignore_index=True)
    return [im["bytes"] for im in d["image"]], d["label"].to_numpy()


t0 = time.perf_counter()
source = lister_kaggle() if os.environ.get("KAGGLE_USERNAME") or glob.glob(os.path.join(DOSSIER, "**", "IDC_*"), recursive=True) else None
if source is None:
    source = lister_miroir()
    print("Source : miroir Hugging Face du jeu Kaggle")
else:
    print("Source : Kaggle")
octets, y = source
print(f"{len(octets)} images chargées en {time.perf_counter() - t0:.1f} s")
print("Répartition :", dict(zip(*np.unique(y, return_counts=True))), "(0 = sain, 1 = IDC)")
""", tag="shot-03_import")

c.md(r"""
## 4. Chargement et prétraitement des images (4.3)

### 4.1 Redimensionnement en 50×50 pixels et normalisation (4.3.1)

Les patchs situés au bord des lames font parfois moins de 50 pixels de côté : on les **redimensionne** tous en
50×50 (RVB), puis on **normalise** les pixels entre 0 et 1 (division par 255).
""")
c.code(r"""
tailles = pd.Series([Image.open(io.BytesIO(b)).size for b in octets[:5000]]).value_counts()
print("Tailles d'origine les plus fréquentes (5 000 premières images) :")
print(tailles.head(6).to_string())
print(f"→ {100 * (1 - tailles.get((50, 50), 0) / 5000):.1f} % des patchs ne font pas 50×50")


def charger(b, taille=50):
    im = Image.open(io.BytesIO(b)).convert("RGB")
    if im.size != (taille, taille):
        im = im.resize((taille, taille), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


t0 = time.perf_counter()
X = np.stack([charger(b) for b in octets])
print(f"\nTenseur d'images : {X.shape}, type {X.dtype}, chargé en {time.perf_counter() - t0:.1f} s")
X = X.astype("float32") / 255.0
print(f"Après normalisation : min = {X.min():.2f}, max = {X.max():.2f}, moyenne = {X.mean():.3f}")
""", tag="shot-04_pretraitement")

c.md("### 4.2 Séparation entraînement (80 %) / validation (20 %)")
c.code(r"""
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=GRAINE)
# 10 % de l'entraînement sont mis de côté pour l'arrêt précoce, afin que la validation reste indépendante
X_tr, X_es, y_tr, y_es = train_test_split(X_train, y_train, test_size=0.1, stratify=y_train, random_state=GRAINE)
del X
for nom, a, b in [("Entraînement (80 %)", X_train, y_train), ("  dont apprentissage", X_tr, y_tr),
                  ("  dont arrêt précoce", X_es, y_es), ("Validation (20 %)", X_val, y_val)]:
    print(f"{nom:22s}: {a.shape[0]:6d} images | IDC positifs : {b.mean():.1%}")
""", tag="shot-05_split")

c.md("## 5. Visualisation des données (4.4)")
c.code(r"""
fig, axes = plt.subplots(3, 8, figsize=(15, 6.2))
idx0 = np.where(y_train == 0)[0][:12]
idx1 = np.where(y_train == 1)[0][:12]
for ax, i in zip(axes.ravel(), np.concatenate([idx0, idx1])):
    ax.imshow(X_train[i])
    ax.set_title("Sain (0)" if y_train[i] == 0 else "IDC (1)", color="#2a9d8f" if y_train[i] == 0 else "#e63946",
                 fontsize=10)
    ax.axis("off")
plt.suptitle("Exemples de patchs 50×50 : tissu sain (haut) et carcinome canalaire invasif (bas)")
plt.tight_layout()
plt.show()
""", tag="shot-06_exemples")
c.code(r"""
fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
pd.Series(y).value_counts().sort_index().plot.bar(ax=axes[0], color=["#2a9d8f", "#e63946"], rot=0)
axes[0].set_xticklabels(["Sain (0)", "IDC (1)"])
axes[0].set_title("Répartition des classes")
for k, ax in zip([0, 1], axes[1:3]):
    ax.imshow(X_train[y_train == k].mean(0))
    ax.set_title(f"Image moyenne : {'sain' if k == 0 else 'IDC'}")
    ax.axis("off")
for k, col in [(0, "#2a9d8f"), (1, "#e63946")]:
    sous = X_train[y_train == k][:3000]
    axes[3].hist(sous.mean(axis=(1, 2, 3)), bins=40, alpha=0.6, color=col, density=True,
                 label="Sain" if k == 0 else "IDC")
axes[3].set_title("Luminosité moyenne des patchs")
axes[3].legend()
plt.tight_layout()
plt.show()
""", tag="shot-07_statistiques")
c.md(r"""
Les patchs IDC sont en moyenne plus **foncés et plus violets** : les tissus cancéreux contiennent davantage de
noyaux cellulaires, colorés par l'hématoxyline. Les classes sont déséquilibrées (≈ 28 % d'IDC) : un modèle qui
répondrait toujours « sain » aurait déjà ≈ 72 % d'exactitude. C'est pourquoi on regarde surtout le rappel, le F1 et
l'AUC.

## 6. Architecture du CNN et entraînement (4.5)

Trois blocs d'extraction de caractéristiques (Conv2D + normalisation par lots + ReLU + MaxPooling2D), puis un classifieur dense avec
Dropout 50 % et une sortie sigmoïde. Pour compenser le déséquilibre et favoriser le rappel, on pondère les
exemples IDC (`class_weight`). Une **augmentation de données** légère (retournements et rotations de 90°, qui ne
changent pas le diagnostic d'un patch de tissu) limite aussi le surapprentissage. La **normalisation par lots**
(*BatchNormalization*) stabilise l'apprentissage. L'arrêt précoce surveille l'**AUC** de validation interne,
indépendante du seuil, plutôt que la perte, que la pondération des classes rend plus bruitée.
""")
c.code(r"""
def construire_cnn():
    modele = keras.Sequential([
        keras.Input(shape=(50, 50, 3)),
        layers.RandomFlip("horizontal_and_vertical"),          # augmentation (active seulement à l'entraînement)
        layers.RandomRotation(0.25, fill_mode="reflect"),
        # Bloc 1
        layers.Conv2D(32, 3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(),
        # Bloc 2
        layers.Conv2D(64, 3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(),
        # Bloc 3
        layers.Conv2D(128, 3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(),
        # Classifieur entièrement connecté
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ], name="CNN_IDC")
    modele.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                   metrics=["accuracy", keras.metrics.Recall(name="rappel"),
                            keras.metrics.Precision(name="precision"), keras.metrics.AUC(name="auc")])
    return modele


cnn = construire_cnn()
cnn.summary()
""", tag="shot-08_architecture")
c.code(r"""
poids = {0: len(y_tr) / (2 * (y_tr == 0).sum()), 1: len(y_tr) / (2 * (y_tr == 1).sum())}
print("Poids des classes :", {k: round(v, 3) for k, v in poids.items()})

arret = keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=6, restore_best_weights=True)
reduire = keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=3, min_lr=1e-5)

t0 = time.perf_counter()
historique = cnn.fit(X_tr, y_tr, validation_data=(X_es, y_es), epochs=30, batch_size=128,
                     class_weight=poids, callbacks=[arret, reduire], verbose=2)
t_fit = time.perf_counter() - t0
print(f"\nApprentissage : {len(historique.history['loss'])} époques en {t_fit / 60:.1f} min "
      f"(meilleure époque : {int(np.argmax(historique.history['val_auc'])) + 1})")
""", tag="shot-09_entrainement")
c.code(r"""
h = pd.DataFrame(historique.history)
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, (m, titre) in zip(axes, [("loss", "Perte (binary cross-entropy)"), ("accuracy", "Exactitude"),
                                 ("rappel", "Rappel de la classe IDC")]):
    ax.plot(h.index + 1, h[m], marker="o", label="entraînement")
    ax.plot(h.index + 1, h["val_" + m], marker="o", label="arrêt précoce (validation interne)")
    ax.set(title=titre, xlabel="Époque")
    ax.legend()
plt.tight_layout()
plt.show()
""", tag="shot-10_courbes")

c.md("## 7. Évaluation du modèle sur la validation (4.6)")
c.code(r"""
t0 = time.perf_counter()
proba = cnn.predict(X_val, batch_size=512, verbose=0).ravel()
t_pred = time.perf_counter() - t0
y_pred = (proba >= 0.5).astype(int)

print(f"Prédiction de {len(X_val)} images en {t_pred:.2f} s ({1000 * t_pred / len(X_val):.3f} ms/image)\n")
print(f"Exactitude : {accuracy_score(y_val, y_pred):.4f}")
print(f"Précision  : {precision_score(y_val, y_pred):.4f}")
print(f"Rappel     : {recall_score(y_val, y_pred):.4f}")
print(f"F1         : {f1_score(y_val, y_pred):.4f}")
print(f"AUC        : {roc_auc_score(y_val, proba):.4f}\n")
print(classification_report(y_val, y_pred, target_names=["Sain (0)", "IDC (1)"], digits=4))
""", tag="shot-11_rapport")
c.code(r"""
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
ConfusionMatrixDisplay(confusion_matrix(y_val, y_pred), display_labels=["Sain", "IDC"]).plot(
    ax=axes[0], cmap="Blues", colorbar=False, values_format="d")
axes[0].set_title("Matrice de confusion (seuil 0,5)")
RocCurveDisplay.from_predictions(y_val, proba, ax=axes[1], name="CNN")
axes[1].plot([0, 1], [0, 1], "k--", lw=1)
axes[1].set_title("Courbe ROC")
prec, rap, seuils = precision_recall_curve(y_val, proba)
axes[2].plot(seuils, prec[:-1], label="Précision")
axes[2].plot(seuils, rap[:-1], label="Rappel")
axes[2].axvline(0.5, color="grey", ls="--", lw=1)
axes[2].set(xlabel="Seuil de décision", title="Précision et rappel selon le seuil")
axes[2].legend()
plt.tight_layout()
plt.show()
""", tag="shot-12_confusion_roc")
c.code(r"""
# Choix d'un seuil orienté « dépistage » : on veut au moins 95 % de rappel sur les IDC
lignes = []
for s in [0.5, 0.4, 0.3, 0.2]:
    p = (proba >= s).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, p).ravel()
    lignes.append([s, accuracy_score(y_val, p), precision_score(y_val, p), recall_score(y_val, p), fn, fp])
idx = np.where(rap[:-1] >= 0.95)[0]
s95 = seuils[idx[-1]] if len(idx) else 0.1
p = (proba >= s95).astype(int)
tn, fp, fn, tp = confusion_matrix(y_val, p).ravel()
lignes.append([round(float(s95), 3), accuracy_score(y_val, p), precision_score(y_val, p), recall_score(y_val, p), fn, fp])
pd.DataFrame(lignes, columns=["Seuil", "Exactitude", "Précision", "Rappel", "Faux négatifs", "Faux positifs"]).round(4)
""", tag="shot-13_seuils")
c.code(r"""
erreurs_fn = np.where((y_val == 1) & (y_pred == 0))[0][:8]
erreurs_fp = np.where((y_val == 0) & (y_pred == 1))[0][:8]
fig, axes = plt.subplots(2, 8, figsize=(15, 5.2))
for ligne, (idx, titre) in enumerate([(erreurs_fn, "Faux négatif"), (erreurs_fp, "Faux positif")]):
    for ax, i in zip(axes[ligne], idx):
        ax.imshow(X_val[i])
        ax.set_title(f"{titre}\np = {proba[i]:.2f}", fontsize=9)
        ax.axis("off")
plt.suptitle("Exemples d'erreurs du CNN (p = probabilité d'IDC prédite)")
plt.tight_layout()
plt.show()
""", tag="shot-14_erreurs")
c.code(r"""
# Ce que « voit » le premier bloc : cartes de caractéristiques de la première convolution
couche = [l for l in cnn.layers if isinstance(l, layers.Conv2D)][0]
extracteur = keras.Model(cnn.inputs[0], couche.output)
i = np.where(y_val == 1)[0][0]
cartes = extracteur(X_val[i:i + 1], training=False).numpy()[0]
fig, axes = plt.subplots(2, 9, figsize=(16, 4.6))
axes[0, 0].imshow(X_val[i])
axes[0, 0].set_title("Patch IDC")
axes[1, 0].axis("off")
cases = [ax for j, ax in enumerate(axes.ravel()) if j not in (0, 9)]   # 16 cases à droite du patch
for k, ax in enumerate(cases):
    ax.imshow(cartes[:, :, k], cmap="magma")
    ax.set_title(f"filtre {k}", fontsize=9)
for ax in axes.ravel():
    ax.axis("off")
plt.suptitle("Cartes de caractéristiques produites par 16 filtres de la première couche Conv2D")
plt.tight_layout()
plt.show()
""", tag="shot-15_cartes_caracteristiques")

c.md(r"""
### 7.1 Comparaison avec un modèle de référence non convolutif

Pour mesurer l'apport des convolutions, on entraîne une régression logistique sur les pixels aplatis
(7 500 valeurs par image), avec la même séparation.
""")
c.code(r"""
from sklearn.linear_model import LogisticRegression

n_ref = 8000
t0 = time.perf_counter()
ref = LogisticRegression(max_iter=300, class_weight="balanced", C=0.01)
ref.fit(X_train[:n_ref].reshape(n_ref, -1), y_train[:n_ref])
t_ref = time.perf_counter() - t0
p_ref = ref.predict_proba(X_val.reshape(len(X_val), -1))[:, 1]
y_ref = (p_ref >= 0.5).astype(int)

comparaison = pd.DataFrame([
    ["Régression logistique sur pixels", accuracy_score(y_val, y_ref), precision_score(y_val, y_ref),
     recall_score(y_val, y_ref), f1_score(y_val, y_ref), roc_auc_score(y_val, p_ref), t_ref],
    ["CNN (3 blocs Conv2D + Dropout)", accuracy_score(y_val, y_pred), precision_score(y_val, y_pred),
     recall_score(y_val, y_pred), f1_score(y_val, y_pred), roc_auc_score(y_val, proba), t_fit],
], columns=["Modèle", "Exactitude", "Précision", "Rappel", "F1", "AUC", "Apprentissage (s)"]).set_index("Modèle")
comparaison.round(4)
""", tag="shot-16_comparaison")

c.md(r"""
## 8. Conclusion

- Le **CNN** (trois blocs Conv2D/BatchNorm/ReLU/MaxPooling, classifieur dense avec Dropout 50 %, Adam et
  *binary cross-entropy*) apprend à reconnaître le carcinome canalaire invasif à partir de patchs de 50×50 pixels.
  Sur les 5 540 images de validation (20 %), il obtient une **AUC de 0,935**, une exactitude de **83,5 %** et un
  **rappel IDC de 90,9 %** (F1 = 0,757). La régression logistique sur les pixels bruts plafonne à une AUC de 0,859
  et un rappel de 73,7 % : les **filtres convolutifs** extraient des motifs de texture (densité et forme des
  noyaux) qu'un modèle linéaire ne peut pas capter.
- Grâce à la **pondération des classes**, le rappel est déjà élevé au seuil 0,5, au prix d'une précision modeste
  (0,65) : un tiers des alertes sont de faux positifs. En **abaissant le seuil à 0,32**, on atteint 95 % de rappel
  (78 cancers manqués sur 1 568) avec 1 210 fausses alertes, qu'un pathologiste vérifierait. C'est le compromis à
  privilégier pour une aide au dépistage.
- Le **Dropout**, l'**augmentation de données** et l'**arrêt précoce** limitent le surapprentissage : aucun écart
  durable n'apparaît entre entraînement et validation interne (AUC finale ≈ 0,93 contre 0,94). Les courbes de
  validation oscillent fortement pendant les 15 premières époques (normalisation par lots, pas d'apprentissage
  élevé, seuil 0,5 proche de la frontière), puis se stabilisent quand `ReduceLROnPlateau` réduit le pas. La
  meilleure époque étant la 29e sur 30, un entraînement plus long gagnerait encore un peu.
- **Limites et perspectives** :
  - on a utilisé un échantillon de 27 700 patchs (≈ 10 % du jeu) pour un entraînement raisonnable sur CPU (12 min) ;
    le jeu complet et un GPU amélioreraient encore les résultats ;
  - la séparation est faite au niveau des images, comme demandé. Pour une évaluation plus réaliste, il faudrait
    séparer **par patiente**, afin qu'aucun patch d'une même lame ne soit à la fois en entraînement et en test ;
  - pistes : architectures plus profondes ou pré-entraînées (*transfer learning* : ResNet, EfficientNet),
    normalisation de la coloration, cartes d'activation (Grad-CAM) pour expliquer les décisions au médecin.
""")

c.ecrire("tp7_cnn_histopathologie/TP7_CNN_Cancer_Sein_Histopathologie.ipynb")
