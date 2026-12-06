#!/usr/bin/env bash
# Gestion de Dolibarr dans WSL (appelé par setup-dolibarr.ps1 et les tâches planifiées).
#   bash dolibarr.sh install "<Nom société>"   # crée ~/dolibarr/.env (mots de passe aléatoires)
#   bash dolibarr.sh up                        # démarre et attend que Dolibarr réponde
#   bash dolibarr.sh status | logs | down
#   bash dolibarr.sh backup <dossier>          # sauvegarde base + documents (garde 30 jours)
#   bash dolibarr.sh restore <db.sql.gz> [docs.tar.gz]
#   bash dolibarr.sh ai-key                    # crée l'utilisateur assistant-ia (lecture seule) et affiche sa clé API
#   sudo bash dolibarr.sh keepalive            # démarrage auto (tâche Windows à l'ouverture de session)
set -euo pipefail

APP_DIR="${DOLIBARR_DIR:-$HOME/dolibarr}"
KEEP_DAYS="${KEEP_DAYS:-30}"

log() { printf '==> %s\n' "$*"; }
die() { printf 'ERREUR : %s\n' "$*" >&2; exit 1; }

compose() { docker compose --project-directory "$APP_DIR" -f "$APP_DIR/docker-compose.yml" "$@"; }

load_env() {
  [ -f "$APP_DIR/.env" ] || die "$APP_DIR/.env introuvable : lance d'abord 'install'"
  set -a
  # shellcheck disable=SC1091
  . "$APP_DIR/.env"
  set +a
}

rand() { tr -dc 'A-Za-z0-9' </dev/urandom | head -c "$1" || true; }

cmd_install() {
  local company="${1:-Ma Droguerie}"
  [ -f "$APP_DIR/docker-compose.yml" ] || die "$APP_DIR/docker-compose.yml manquant"
  if [ -f "$APP_DIR/.env" ]; then
    log "Configuration existante conservée ($APP_DIR/.env)"
  else
    umask 077
    company="${company//\"/}"
    cat >"$APP_DIR/.env" <<ENV
MYSQL_ROOT_PASSWORD=$(rand 32)
MYSQL_PASSWORD=$(rand 32)
DOLI_ADMIN_PASSWORD=$(rand 16)
DOLI_INSTANCE_UNIQUE_ID=$(rand 40)
DOLI_COMPANY_NAME="$company"
DOLIBARR_PORT=8080
ENV
    log "Mots de passe générés dans $APP_DIR/.env"
  fi
  load_env
  printf 'ADMIN_LOGIN=admin\nADMIN_PASSWORD=%s\nURL=http://localhost:%s\n' \
    "$DOLI_ADMIN_PASSWORD" "${DOLIBARR_PORT:-8080}"
}

wait_http() {
  local url="http://127.0.0.1:${DOLIBARR_PORT:-8080}/" code="" _
  for _ in $(seq 1 120); do
    code="$(curl -s -o /dev/null -w '%{http_code}' "$url" || true)"
    case "$code" in
      200 | 301 | 302) log "Dolibarr répond ($code) sur http://localhost:${DOLIBARR_PORT:-8080}"; return 0 ;;
    esac
    sleep 5
  done
  compose logs --tail 50 web || true
  die "Dolibarr ne répond pas après 10 minutes (dernier code : ${code:-aucun})"
}

cmd_up() {
  load_env
  log "Téléchargement des images (première fois : quelques minutes)"
  compose pull --quiet
  compose up -d
  wait_http
}

cmd_backup() {
  local dest="${1:-}" stamp
  [ -n "$dest" ] || die "dossier de sauvegarde manquant"
  load_env
  mkdir -p "$dest"
  stamp="$(date +%Y-%m-%d_%H%M)"
  log "Sauvegarde de la base"
  compose exec -T -e MYSQL_PWD="$MYSQL_ROOT_PASSWORD" mariadb \
    mariadb-dump -uroot --single-transaction --routines --triggers dolidb \
    | gzip >"$dest/dolibarr-db-$stamp.sql.gz.part"
  mv "$dest/dolibarr-db-$stamp.sql.gz.part" "$dest/dolibarr-db-$stamp.sql.gz"
  log "Sauvegarde des documents"
  compose exec -T web tar czf - -C /var/www documents >"$dest/dolibarr-docs-$stamp.tar.gz.part"
  mv "$dest/dolibarr-docs-$stamp.tar.gz.part" "$dest/dolibarr-docs-$stamp.tar.gz"
  gzip -t "$dest/dolibarr-db-$stamp.sql.gz" || die "archive de la base corrompue"
  find "$dest" -maxdepth 1 -name 'dolibarr-*' -mtime +"$KEEP_DAYS" -delete
  log "Sauvegarde OK : $dest (dolibarr-*-$stamp)"
}

cmd_restore() {
  local db="${1:-}" docs="${2:-}" answer
  [ -f "$db" ] || die "fichier de base introuvable : $db"
  load_env
  printf 'ATTENTION : la base actuelle sera REMPLACÉE par %s.\nTape OUI pour continuer : ' "$db"
  read -r answer
  [ "$answer" = "OUI" ] || die "restauration annulée"
  gunzip -c "$db" | compose exec -T -e MYSQL_PWD="$MYSQL_ROOT_PASSWORD" mariadb mariadb -uroot dolidb
  if [ -n "$docs" ]; then
    [ -f "$docs" ] || die "archive documents introuvable : $docs"
    compose exec -T web tar xzf - -C /var/www <"$docs"
  fi
  log "Restauration terminée"
}

cmd_ai_key() {
  load_env
  [ -f "$APP_DIR/create-ai-user.php" ] || die "$APP_DIR/create-ai-user.php manquant"
  compose exec -T web php <"$APP_DIR/create-ai-user.php"
}

cmd_keepalive() {
  # Lancé par la tâche Windows à l'ouverture de session : démarre Docker et
  # garde WSL allumé pour que Dolibarr reste disponible.
  if [ -d /run/systemd/system ]; then systemctl start docker; else service docker start || true; fi
  local user_home
  user_home="$(getent passwd "${DOLIBARR_USER:-1000}" | cut -d: -f6)"
  DOLIBARR_DIR="${DOLIBARR_DIR:-$user_home/dolibarr}"
  APP_DIR="$DOLIBARR_DIR"
  load_env
  compose up -d || true
  exec sleep infinity
}

main() {
  local cmd="${1:-}"
  shift || true
  case "$cmd" in
    install) cmd_install "$@" ;;
    up) cmd_up ;;
    down) load_env; compose down ;;
    status) load_env; compose ps ;;
    logs) load_env; compose logs --tail 100 "$@" ;;
    backup) cmd_backup "$@" ;;
    restore) cmd_restore "$@" ;;
    ai-key) cmd_ai_key ;;
    keepalive) cmd_keepalive ;;
    *) die "commande inconnue : '$cmd' (install, up, down, status, logs, backup, restore, ai-key, keepalive)" ;;
  esac
}

main "$@"
