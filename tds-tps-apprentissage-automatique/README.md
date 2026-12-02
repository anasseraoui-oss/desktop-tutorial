# Apprentissage Automatique et Profond : TDs et TPs

**Réalisé par :** Anass ERAOUI · **Encadrant :** Pr. El Khatir HAIMOUDI
**Formation :** Master 2 DevOps et Cloud Computing · Module M/S9 · Année 2026–2027

Chaque travail est un notebook Jupyter exécuté et commenté (avec son export HTML et ses captures d'écran).
Le rapport final rassemble l'ensemble : [`rapport_final/Rapport_Final_TDs_TPs.pdf`](rapport_final/Rapport_Final_TDs_TPs.pdf)
(version Word : [`.docx`](rapport_final/Rapport_Final_TDs_TPs.docx), source LaTeX : [`.tex`](rapport_final/Rapport_Final_TDs_TPs.tex)).

| Travail | Notebook | Résultat principal |
|---|---|---|
| TD 1 : régression par moindres carrés | [`td1_regression_mmc`](td1_regression_mmc/TD1_Regression_MMC.ipynb) | y = 3,6251x − 4,1464 (R² = 0,9997) ; ex. 1 : y = 0,1196x + 2,7951 ; ex. 2 : y = −0,21x + 72 |
| TD 2 : régression et corrélation | [`td2_regression_correlation`](td2_regression_correlation/TD2_Regression_Correlation.ipynb) | Mêmes coefficients ; r = 0,9998 / 0,9591 / −0,9037, tous significatifs à 5 % |
| TP 1 : iris, KNN et SVM (sans sklearn) | [`tp1_classification_iris`](tp1_classification_iris/TP1_Classification_Iris_KNN_SVM.ipynb) | SVM NumPy un-contre-un : 96,3 % en CV ; KNN (k = 6) : 95,5 % ; bonus : 9 modèles |
| TP 2 : diabète, KNN, SVM et forêt aléatoire (sans sklearn) | [`tp2_diabete_knn_svm_rf`](tp2_diabete_knn_svm_rf/TP2_Diabete_KNN_SVM_RandomForest.ipynb) | 76–77 % en CV 10 plis pour les trois modèles |
| TP 3 : diagnostic du cancer du sein | [`tp3_diagnostic_cancer_sein`](tp3_diagnostic_cancer_sein/TP3_Diagnostic_Cancer_Sein.ipynb) | Régression logistique : 96,5 % (AUC 0,996) ; SVM NumPy : 98,2 % |
| TP 4 : k-means et ACP (non supervisé) | [`tp4_kmeans_acp`](tp4_kmeans_acp/TP4_KMeans_ACP_Diabete.ipynb) | ≈ 70 % d'accord avec le diagnostic sans étiquette (MinMax, ACP + k-means) |
| TP 5 : réseau de neurones MLP | [`tp5_rna_mlp`](tp5_rna_mlp/TP5_RNA_MLP_Diabete.ipynb) | MLP : 77,0 % en CV 10 plis, AUC ≈ 0,80 ; rétropropagation réécrite en NumPy |
| TP 6 : cartes de Kohonen (SOM) et ACP | [`tp6_som_kohonen`](tp6_som_kohonen/TP6_SOM_Kohonen_Diabete.ipynb) | SOM NumPy : carte 8×8 étiquetée 72 % ; carte 1×2 (deux groupes) : rappel des diabétiques 0,70 |
| TP 7 : CNN, images histopathologiques | [`tp7_cnn_histopathologie`](tp7_cnn_histopathologie/TP7_CNN_Cancer_Sein_Histopathologie.ipynb) | CNN Keras (3 blocs Conv2D, Dropout) : AUC 0,935, rappel IDC 0,91, exactitude 0,835 ; régression logistique sur pixels : AUC 0,859 |

## Reproduire

```bash
pip install -r requirements.txt
jupyter notebook        # puis ouvrir un notebook et « Run All »
# ou tout régénérer, exécuter et exporter :
outils/executer.sh
NODE_PATH=$(npm root -g) node outils/captures.js .   # captures (Playwright)
cd rapport_final && pdflatex Rapport_Final_TDs_TPs.tex && pdflatex Rapport_Final_TDs_TPs.tex
python3 outils/tex_vers_docx.py                      # version Word
```

Données : `data/diabetes.csv` (Pima Indians Diabetes, Kaggle) et `data/breast_cancer_wisconsin.csv`
(Breast Cancer Wisconsin Diagnostic, Kaggle). Iris est chargé avec `sklearn.datasets.load_iris`.
Les images du TP 7 (*Breast Histopathology Images*, Kaggle) sont téléchargées par le notebook : depuis Kaggle si
un compte est configuré (`kagglehub`), sinon depuis un miroir public CC0 du même jeu sur Hugging Face (échantillon
de 27 700 patchs, ≈ 170 Mo, dans `data/histopathologie/`, non versionné). Le TP 7 demande aussi
`tensorflow` et `pyarrow`.

## Remarques

- Le tableau de l'exercice 1 des TDs annonce 20 magasins mais n'en contient que 12 : les calculs portent sur ces 12.
- Les énoncés demandent le SVM (TP 1, 2, 3) et la forêt aléatoire (TP 2) « sans scikit-learn » : ils sont écrits
  en NumPy, puis comparés à `SVC`, `LinearSVC` et `RandomForestClassifier`.
- Les notebooks sont générés par les scripts `outils/nb_*.py` (source unique), puis exécutés.
