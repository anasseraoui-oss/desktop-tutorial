# Atelier A — PySpark : de l'installation à l'exécution

Compte rendu de l'atelier PySpark (Master DevOps & Cloud Computing, module Architecture Big Data).

**Réalisé par :** Anass ERAOUI — **Encadré par :** Pr. Essaid EL HAJI — Année universitaire 2026-2027

## Contenu

| Fichier | Description |
|---|---|
| [`Compte-rendu_Atelier_A_PySpark.pdf`](Compte-rendu_Atelier_A_PySpark.pdf) | Rapport (PDF) : installation, Word Count, Spark UI |
| [`Compte-rendu_Atelier_A_PySpark.docx`](Compte-rendu_Atelier_A_PySpark.docx) | Même rapport au format Word |
| [`notebook/atelier_A_pyspark.ipynb`](notebook/atelier_A_pyspark.ipynb) | Notebook Python exécuté (vérifications, exemples 1 et 2, cache, DataFrame, jobs) |
| [`scripts/wordcount_liste.py`](scripts/wordcount_liste.py) | Exemple 1 : Word Count sur une liste |
| [`scripts/wordcount_fichier.py`](scripts/wordcount_fichier.py) | Exemple 2 : Word Count sur `donnees.txt` |
| [`scripts/spark_ui_demo.py`](scripts/spark_ui_demo.py) | Les deux exemples dans une session gardée ouverte pour explorer la Spark UI |
| [`scripts/donnees.txt`](scripts/donnees.txt) | Fichier source de l'exemple 2 |

## Environnement

Ubuntu 24.04, OpenJDK 17, Python 3.11 (venv `venv_spark`), PySpark 3.5.0, mode `local[*]`.

```bash
python3.11 -m venv venv_spark
source venv_spark/bin/activate
pip install pyspark==3.5.0
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
cd scripts
python wordcount_liste.py
python wordcount_fichier.py
```

Si Hadoop est configuré sur la machine (`HADOOP_CONF_DIR` défini), `textFile("donnees.txt")` lit sur HDFS :
faire `unset HADOOP_CONF_DIR` pour lire le fichier local (voir partie 4.2 du rapport).
