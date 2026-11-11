# TP5 : KNN et SVM, mise à l'échelle (MinMax / Standard / Robust) et ACP

Le TP a été exécuté **dans le cloud** (sans machine locale), dans **Anaconda + Jupyter Notebook** sous Docker (image `continuumio/anaconda3`, scikit-learn 1.5.1). Les cellules ont été lancées depuis l'interface Jupyter avec *Run ▸ Run All Cells* : les captures montrent cette exécution réelle.

## Travail demandé
- Créer des modèles de classification avec **KNN** et **SVM**.
- Mettre les données à l'échelle avec **MinMaxScaler**, **StandardScaler** et **RobustScaler**.
- Réduire la dimension avec l'**ACP**.
- **Comparer** les modèles et conclure, sur deux jeux de données : **diabète** et **cancer**.

## Données
| Fichier | Source | Taille | Cible |
|---|---|---|---|
| `notebooks/diabetes.csv` | Pima Indians Diabetes (Kaggle) | 768 × 9 | `Outcome` : 1 = diabétique (34,9 %) |
| `notebooks/cancer_data.csv` | Breast Cancer Wisconsin (Kaggle) | 569 × 33 | `diagnosis` : M = 1 (37,3 %) |

## Protocole
- Séparation stratifiée 80 / 20 (`random_state=42`). Toutes les étapes sont dans un `Pipeline` (imputation → scaler → ACP → modèle), donc **aucune fuite** d'information vers le test.
- **48 combinaisons** : 2 jeux de données × 2 modèles × 4 options de mise à l'échelle (aucune, MinMax, Standard, Robust) × 3 options d'ACP (sans, 95 % de variance, 2D). Chacune est évaluée en **validation croisée à 5 plis** et sur le jeu de test.
- **GridSearchCV** sur le scaler, l'ACP et les hyperparamètres (k et poids pour KNN ; noyau, C et γ pour SVM).

## Résultats

| Données | Modèle | Sans scaler (CV) | Meilleur par défaut (CV) | Optimisé (CV) | Optimisé (test) | Meilleure configuration |
|---|---|---|---|---|---|---|
| Cancer | **SVM** | 0.917 | 0.976 | **0.980** | **0.974** | MinMax, sans ACP, RBF C=10 |
| Cancer | KNN | 0.934 | 0.971 | 0.976 | 0.956 | MinMax, sans ACP, k=3 |
| Diabète | **SVM** | 0.767 | 0.780 | **0.788** | 0.708 | MinMax, sans ACP, RBF C=100 γ=0.1 |
| Diabète | KNN | 0.738 | 0.772 | 0.772 | 0.708 | MinMax + ACP 2D, k=5 |

## Conclusions
1. **La mise à l'échelle est indispensable** pour KNN et SVM : sur le cancer, le SVM passe de 0.917 à 0.976 (+6 points).
2. **MinMax ≈ Standard** : les écarts entre les deux sont plus petits que l'écart-type de la CV. **RobustScaler est le moins bon sur le diabète** (0.67 à 0.73), car 47 % des valeurs d'`Insulin` ont été remplacées par la médiane : l'IQR devient très petit et `Insulin` domine tout (écart-type 7,9 contre environ 0,7 pour les autres variables).
3. **ACP** : sur le cancer, on passe de **30 à 10 composantes sans perte**, et 2 composantes donnent encore environ 93 %. L'ACP doit être faite **après** la mise à l'échelle : sans scaler, elle ne garde qu'une seule composante, qui correspond à `area_*`.
4. **Le SVM est le meilleur et le plus stable** sur les deux jeux de données. KNN est proche quand les données sont bien mises à l'échelle.
5. **Cancer : problème facile** (environ 97 à 98 %). **Diabète : problème difficile** (environ 71 à 79 %), avec un rappel de la classe « diabétique » faible (0.48 à 0.54). Il faudrait utiliser `class_weight='balanced'` ou un autre seuil de décision.

Le détail est dans la dernière cellule du notebook.

## Lancer

```bash
cd tp5_knn_svm_scalers_acp
docker compose up --build
# ouvrir le lien http://127.0.0.1:8888/tree?token=... affiché, puis TP5_KNN_SVM_Scalers_ACP.ipynb ▸ Run All Cells
```

## Captures d'écran (Jupyter Notebook dans le conteneur Anaconda)

![01_jupyter_anaconda_docker_tree](screenshots/01_jupyter_anaconda_docker_tree.png)
![02_notebook_ouvert](screenshots/02_notebook_ouvert.png)
![03_imports](screenshots/03_imports.png)
![04_diabete_head](screenshots/04_diabete_head.png)
![05_diabete_describe](screenshots/05_diabete_describe.png)
![06_diabete_zeros](screenshots/06_diabete_zeros.png)
![07_cancer_head](screenshots/07_cancer_head.png)
![08_cancer_manquants](screenshots/08_cancer_manquants.png)
![09_preparation_split](screenshots/09_preparation_split.png)
![10_effet_scalers_boxplot](screenshots/10_effet_scalers_boxplot.png)
![11_acp_variance](screenshots/11_acp_variance.png)
![12_acp_projection_2d](screenshots/12_acp_projection_2d.png)
![13_evaluation_48_combinaisons](screenshots/13_evaluation_48_combinaisons.png)
![14_tableau_resultats](screenshots/14_tableau_resultats.png)
![15_effet_scaler](screenshots/15_effet_scaler.png)
![16_effet_acp](screenshots/16_effet_acp.png)
![17_heatmap](screenshots/17_heatmap.png)
![18_robust_insulin](screenshots/18_robust_insulin.png)
![19_gridsearch](screenshots/19_gridsearch.png)
![20_matrices_confusion](screenshots/20_matrices_confusion.png)
![21_rapports_classification](screenshots/21_rapports_classification.png)
![22_synthese](screenshots/22_synthese.png)
![23_conclusions](screenshots/23_conclusions.png)
![24_vue_jupyter_complete](screenshots/24_vue_jupyter_complete.png)
