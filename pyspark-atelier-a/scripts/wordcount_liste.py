from pyspark.sql import SparkSession

# --- Création de la session Spark ---
spark = SparkSession.builder \
    .appName("WordCountListe") \
    .master("local[*]") \
    .getOrCreate()

sc = spark.sparkContext

# --- Données source : une liste de phrases ---
phrases = [
    "spark est rapide",
    "spark traite de grands volumes de donnees",
    "pyspark est l api python de spark"
]

# --- Construction du DAG, RDD par RDD ---
rdd_phrases = sc.parallelize(phrases)                              # RDD 1 : une ligne par phrase
rdd_mots = rdd_phrases.flatMap(lambda ligne: ligne.split(" "))     # RDD 2 : un mot par element
rdd_paires = rdd_mots.map(lambda mot: (mot, 1))                    # RDD 3 : (mot, 1)
rdd_comptage = rdd_paires.reduceByKey(lambda a, b: a + b)          # RDD 4 : (mot, total)

# --- Action : déclenche l'exécution et rapatrie le résultat ---
resultat = rdd_comptage.collect()

# --- Affichage ---
for mot, total in sorted(resultat, key=lambda x: -x[1]):
    print(f"{mot:12s} -> {total}")

spark.stop()
