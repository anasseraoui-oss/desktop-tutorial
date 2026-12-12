#!/usr/bin/env bash
# Crée les 5 produits du scénario de TEST (données fictives) via l'API REST de Dolibarr.
# Usage (dans Ubuntu/WSL) : bash ~/dolibarr/create-test-products.sh
# Relançable : un produit dont la référence existe déjà est ignoré.
set -euo pipefail

APP_DIR="${DOLIBARR_DIR:-$HOME/dolibarr}"
[ -f "$APP_DIR/.env" ] || { echo "ERREUR : $APP_DIR/.env introuvable" >&2; exit 1; }
set -a
# shellcheck disable=SC1091
. "$APP_DIR/.env"
set +a
API="http://127.0.0.1:${DOLIBARR_PORT:-8080}/api/index.php"

json() { python3 -c "import json,sys; d=json.load(sys.stdin); print($1)"; }

get_token() {
  local pass="$1"
  curl -s -G "$API/login" --data-urlencode "login=admin" --data-urlencode "password=$pass" \
    | json "d.get('success',{}).get('token','')" 2>/dev/null || true
}

curl -s -o /dev/null "$API/status" || { echo "ERREUR : Dolibarr ne répond pas sur $API" >&2; exit 1; }

TOKEN="$(get_token "${DOLI_ADMIN_PASSWORD:-}")"
if [ -z "$TOKEN" ]; then
  # Le mot de passe admin a été changé depuis l'installation : on le demande.
  read -r -s -p "Mot de passe admin de Dolibarr : " PASS
  echo
  TOKEN="$(get_token "$PASS")"
fi
[ -n "$TOKEN" ] || { echo "ERREUR : connexion admin refusée (mot de passe ?)" >&2; exit 1; }

# Entrepôt "Magasin"
WH_ID="$(curl -s -H "DOLAPIKEY: $TOKEN" "$API/warehouses?limit=100" \
  | json "next((w['id'] for w in d if str(w.get('label') or w.get('ref') or '').lower()=='magasin'), '')" 2>/dev/null || true)"
if [ -z "$WH_ID" ]; then
  echo "ATTENTION : entrepôt 'Magasin' introuvable, produits créés sans entrepôt par défaut."
fi

create() {
  local ref="$1" label="$2" price="$3"
  local code
  code="$(curl -s -o /dev/null -w '%{http_code}' -H "DOLAPIKEY: $TOKEN" "$API/products/ref/$ref")"
  if [ "$code" = "200" ]; then
    echo "= $ref existe déjà, ignoré"
    return
  fi
  local body
  body="$(REF="$ref" LABEL="$label" PRICE="$price" WH="$WH_ID" python3 -c '
import json, os
p = {"ref": os.environ["REF"], "label": os.environ["LABEL"], "type": 0,
     "status": 1, "status_buy": 1, "price": os.environ["PRICE"],
     "price_base_type": "TTC", "tva_tx": "20", "seuil_stock_alerte": 3, "desiredstock": 10}
if os.environ["WH"]:
    p["fk_default_warehouse"] = int(os.environ["WH"])
print(json.dumps(p))')"
  local out
  out="$(curl -s -w '\n%{http_code}' -X POST -H "DOLAPIKEY: $TOKEN" -H "Content-Type: application/json" \
    -d "$body" "$API/products")"
  code="$(printf '%s' "$out" | tail -n1)"
  if [ "$code" = "200" ]; then
    echo "+ $ref  $label  ($price DH TTC) créé"
  else
    echo "ERREUR $code sur $ref : $(printf '%s' "$out" | head -n -1 | head -c 300)" >&2
    exit 1
  fi
}

echo "Création des produits de test (données fictives)..."
create P001 "Peinture blanche 5L" 130
create P002 "Pinceau 50mm" 15
create P003 "Ciment 50kg" 75
create P004 "Vis 4x40 (boîte)" 20
create P005 "Câble électrique (mètre)" 7
echo "Terminé : ouvre Produits > Liste dans Dolibarr."
