"""Exécute les deux Word Count dans une même session puis garde la Spark UI ouverte
(http://localhost:4040) le temps de l'explorer. Fichier drapeau : /tmp/spark_ui_ouverte"""
import os, time
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("WordCount-SparkUI").master("local[*]").getOrCreate()
sc = spark.sparkContext

# Exemple 1 : liste
sc.setJobDescription("Exemple 1 : word count sur une liste (collect)")
phrases = ["spark est rapide", "spark traite de grands volumes de donnees", "pyspark est l api python de spark"]
r1 = sc.parallelize(phrases).flatMap(lambda l: l.split(" ")).map(lambda m: (m, 1)).reduceByKey(lambda a, b: a + b)
print(sorted(r1.collect(), key=lambda x: -x[1])[:3])

# Exemple 2 : fichier
sc.setJobDescription("Exemple 2 : word count sur donnees.txt (collect)")
r2 = (sc.textFile("donnees.txt").map(lambda l: l.lower()).flatMap(lambda l: l.split(" "))
        .filter(lambda m: m != "").map(lambda m: (m, 1)).reduceByKey(lambda a, b: a + b))
print(sorted(r2.collect(), key=lambda x: -x[1])[:3])

# Onglet Storage : mise en cache
r2.setName("rdd_comptage (cache)").cache()
sc.setJobDescription("cache() puis count() : remplit le cache")
print(r2.count())
sc.setJobDescription("count() relu depuis le cache")
print(r2.count())

# Onglet SQL / DataFrame
sc.setJobDescription("Word count en DataFrame (show)")
from pyspark.sql import functions as F
df = spark.read.text("donnees.txt")
(df.select(F.explode(F.split(F.lower("value"), " ")).alias("mot"))
   .filter("mot != ''").groupBy("mot").count().orderBy(F.desc("count")).show(5))

open("/tmp/spark_ui_ouverte", "w").close()
print("Spark UI : http://localhost:4040")
while os.path.exists("/tmp/spark_ui_ouverte"):
    time.sleep(1)
spark.stop()
