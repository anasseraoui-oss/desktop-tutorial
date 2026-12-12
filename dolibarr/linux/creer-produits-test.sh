#!/usr/bin/env bash
# Crée les 5 produits de test dans Dolibarr via l'API REST (à lancer dans WSL Ubuntu).
set -euo pipefail
URL="${DOLIBARR_URL:-http://localhost:8080}"
API="$URL/api/index.php"

read -rp "Login Dolibarr [admin] : " LOGIN
LOGIN="${LOGIN:-admin}"
read -rsp "Mot de passe : " PASS
echo

# 1. Jeton API de l'utilisateur
TOKEN="$(curl -fsS -G "$API/login" --data-urlencode "login=$LOGIN" --data-urlencode "password=$PASS" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["success"]["token"])' 2>/dev/null)" \
  || { echo "ERREUR : login ou mot de passe incorrect (ou module API non activé)."; exit 1; }

api() { curl -sS -H "DOLAPIKEY: $TOKEN" -H "Content-Type: application/json" "$@"; }

# 2. Identifiant de l'entrepôt "Magasin"
WH="$(api "$API/warehouses?limit=100" | python3 -c '
import json,sys
d=json.load(sys.stdin)
ids=[w["id"] for w in (d if isinstance(d,list) else []) if w.get("ref","").lower()=="magasin" or w.get("label","").lower()=="magasin"]
print(ids[0] if ids else "")')"
[ -n "$WH" ] || { echo "ERREUR : entrepôt 'Magasin' introuvable. Crée-le d'abord."; exit 1; }
echo "Entrepôt Magasin : id $WH"

# 3. Produits : réf | libellé | prix de vente TTC
while IFS='|' read -r REF LABEL TTC; do
  if [ "$(api -o /dev/null -w '%{http_code}' "$API/products/ref/$REF")" = "200" ]; then
    echo "= $REF existe déjà, ignoré"
    continue
  fi
  BODY="$(python3 -c '
import json,sys
ref,label,ttc,wh=sys.argv[1:]
ttc=float(ttc)
print(json.dumps({"ref":ref,"label":label,"type":0,"status":1,"status_buy":1,
  "price_base_type":"TTC","price_ttc":ttc,"price":round(ttc/1.2,2),"tva_tx":20,
  "fk_default_warehouse":int(wh),"seuil_stock_alerte":3,"desiredstock":10}))' "$REF" "$LABEL" "$TTC" "$WH")"
  ID="$(api -X POST -d "$BODY" "$API/products")"
  if [[ "$ID" =~ ^[0-9]+$ ]]; then echo "+ $REF créé (id $ID)"; else echo "! $REF ERREUR : $ID"; fi
done <<'LIST'
P001|Peinture blanche 5L|130
P002|Pinceau 50mm|15
P003|Ciment 50kg|75
P004|Vis 4x40 (boîte)|20
P005|Câble électrique (mètre)|7
LIST

# 4. Vérification
echo
echo "Réf    | Libellé                   | HT      | TTC     | TVA | Stock"
api "$API/products?limit=100&sortfield=t.ref" | python3 -c '
import json,sys
for p in json.load(sys.stdin):
    if p["ref"].startswith("P00"):
        print("%-6s | %-25s | %7.2f | %7.2f | %s%% | %s" % (p["ref"], p["label"], float(p["price"]), float(p["price_ttc"]), float(p["tva_tx"]), p.get("stock_reel") or 0))'
