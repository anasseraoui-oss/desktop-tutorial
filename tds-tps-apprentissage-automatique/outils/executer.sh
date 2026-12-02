#!/usr/bin/env bash
# Génère, exécute et exporte en HTML les notebooks indiqués (par défaut : tous)
set -e
cd "$(dirname "$0")"
RACINE=..
for n in ${@:-td1 td2 tp1 tp2 tp3 tp4 tp5 tp6 tp7}; do
  python3 nb_$n.py
done
for nb in $(ls $RACINE/*/*.ipynb); do
  base=$(basename "$nb" .ipynb)
  case " ${@:-td1 td2 tp1 tp2 tp3 tp4 tp5 tp6 tp7} " in *" $(basename $(dirname $nb) | cut -d_ -f1) "*) ;; *) continue;; esac
  echo "== $nb"
  (cd "$(dirname "$nb")" && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 "$base.ipynb" && jupyter nbconvert --to html --template lab "$base.ipynb")
done
