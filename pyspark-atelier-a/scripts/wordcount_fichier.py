from pyspark.sql import SparkSession

# --- Création de la session Spark ---
spark = SparkSession.builder \
    .appName("WordCountFichier") \
    .master("local[*]") \
    .getOrCreate()

sc = spark.sparkContext

# --- Construction du DAG, RDD par RDD ---
rdd_lignes = sc.textFile("donnees.txt")                            # RDD 1 : une ligne par élément
rdd_lignes_minuscules = rdd_lignes.map(lambda l: l.lower())        # RDD 2 : normalisation en minuscules
rdd_mots = rdd_lignes_minuscules.flatMap(lambda l: l.split(" "))   # RDD 3 : un mot par élément
rdd_mots_propres = rdd_mots.filter(lambda m: m != "")              # RDD 4 : on retire les chaînes vides
rdd_paires = rdd_mots_propres.map(lambda m: (m, 1))                # RDD 5 : (mot, 1)
rdd_comptage = rdd_paires.reduceByKey(lambda a, b: a + b)          # RDD 6 : (mot, total) — shuffle ici

# --- Action ---
resultat = rdd_comptage.collect()

# --- Affichage ---
for mot, total in sorted(resultat, key=lambda x: -x[1])[:10]:
    print(f"{mot:12s} -> {total}")

spark.stop()
