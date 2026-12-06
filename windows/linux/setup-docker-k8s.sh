#!/usr/bin/env bash
# Installe Docker Engine (sans Docker Desktop) et un Kubernetes léger dans WSL Ubuntu.
# Appelé par setup-devops.ps1. Utilisation :
#   sudo bash setup-docker-k8s.sh base <utilisateur>     # systemd + Docker + groupe docker
#   sudo bash setup-docker-k8s.sh start-docker            # démarre Docker et attend qu'il réponde
#   sudo bash setup-docker-k8s.sh install-k8s <k3d|minikube>
#   bash setup-docker-k8s.sh cluster <k3d|minikube>       # en tant qu'utilisateur normal
set -euo pipefail

K3D_TAG="v5.7.4"
CLUSTER_NAME="dev"

log() { printf '\n==> %s\n' "$*"; }
die() { printf 'ERREUR : %s\n' "$*" >&2; exit 1; }

need_root() { [ "$(id -u)" -eq 0 ] || die "cette étape doit être lancée en root"; }

arch() {
  case "$(uname -m)" in
    x86_64) echo amd64 ;;
    aarch64 | arm64) echo arm64 ;;
    *) die "architecture non supportée : $(uname -m)" ;;
  esac
}

enable_systemd() {
  local conf=/etc/wsl.conf
  touch "$conf"
  if grep -Eq '^[[:space:]]*systemd[[:space:]]*=[[:space:]]*true' "$conf"; then
    log "systemd est déjà activé dans $conf"
    return
  fi
  if grep -q '^\[boot\]' "$conf"; then
    sed -i '/^\[boot\]/a systemd=true' "$conf"
  else
    printf '\n[boot]\nsystemd=true\n' >>"$conf"
  fi
  log "systemd activé dans $conf (actif après redémarrage de WSL)"
}

phase_base() {
  need_root
  local user="${1:-}"
  [ -n "$user" ] || die "nom d'utilisateur manquant"
  enable_systemd
  log "Mise à jour des paquets"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q
  apt-get install -y -q ca-certificates curl
  if command -v docker >/dev/null 2>&1; then
    log "Docker est déjà installé : $(docker --version)"
  else
    log "Installation de Docker Engine (script officiel get.docker.com)"
    curl -fsSL https://get.docker.com -o /tmp/get-docker.sh
    sh /tmp/get-docker.sh
    rm -f /tmp/get-docker.sh
  fi
  getent group docker >/dev/null || groupadd docker
  if [ "$user" != "root" ]; then
    usermod -aG docker "$user"
    log "Utilisateur $user ajouté au groupe docker"
  fi
}

phase_start_docker() {
  need_root
  if [ -d /run/systemd/system ]; then
    systemctl enable --now docker >/dev/null 2>&1 || systemctl start docker
  else
    service docker start || true
  fi
  local _
  for _ in $(seq 1 30); do
    if docker info >/dev/null 2>&1; then
      log "Docker répond : $(docker --version)"
      return
    fi
    sleep 1
  done
  die "Docker ne répond pas après 30 secondes"
}

install_kubectl() {
  if command -v kubectl >/dev/null 2>&1; then
    log "kubectl est déjà installé"
    return
  fi
  local version
  version="$(curl -fsSL https://dl.k8s.io/release/stable.txt)"
  log "Installation de kubectl $version"
  curl -fsSLo /usr/local/bin/kubectl "https://dl.k8s.io/release/${version}/bin/linux/$(arch)/kubectl"
  chmod +x /usr/local/bin/kubectl
}

phase_install_k8s() {
  need_root
  local kind="${1:-k3d}"
  install_kubectl
  case "$kind" in
    k3d)
      if command -v k3d >/dev/null 2>&1; then
        log "k3d est déjà installé"
      else
        log "Installation de k3d $K3D_TAG (k3s dans Docker, très léger)"
        curl -fsSL https://raw.githubusercontent.com/k3d-io/k3d/main/install.sh | TAG="$K3D_TAG" bash
      fi
      ;;
    minikube)
      if command -v minikube >/dev/null 2>&1; then
        log "minikube est déjà installé"
      else
        log "Installation de minikube"
        curl -fsSLo /usr/local/bin/minikube "https://storage.googleapis.com/minikube/releases/latest/minikube-linux-$(arch)"
        chmod +x /usr/local/bin/minikube
      fi
      ;;
    *) die "Kubernetes inconnu : $kind (k3d ou minikube)" ;;
  esac
}

phase_cluster() {
  local kind="${1:-k3d}"
  [ "$(id -u)" -ne 0 ] || die "lance cette étape avec ton utilisateur normal, pas root"
  docker info >/dev/null 2>&1 || die "Docker n'est pas accessible pour $(whoami)"
  case "$kind" in
    k3d)
      if k3d cluster list "$CLUSTER_NAME" >/dev/null 2>&1; then
        log "Le cluster k3d '$CLUSTER_NAME' existe déjà, démarrage"
        k3d cluster start "$CLUSTER_NAME"
      else
        log "Création du cluster k3d '$CLUSTER_NAME' (1 serveur, 0 agent)"
        k3d cluster create "$CLUSTER_NAME" --servers 1 --agents 0 --wait
      fi
      ;;
    minikube)
      log "Démarrage de minikube (driver docker, 2 CPU, 2 Go)"
      minikube start --driver=docker --cpus=2 --memory=2048
      ;;
    *) die "Kubernetes inconnu : $kind" ;;
  esac
  kubectl wait --for=condition=Ready node --all --timeout=180s
  kubectl get nodes -o wide
  # Juste après la création du cluster, le compte de service "default" peut
  # ne pas encore exister : on l'attend avant de créer le pod de test.
  log "Attente du compte de service 'default'"
  local ready=0 _
  for _ in $(seq 1 60); do
    if kubectl get serviceaccount default -n default >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 2
  done
  [ "$ready" -eq 1 ] || die "le compte de service 'default' n'existe toujours pas après 2 minutes"
  log "Test : déploiement d'un pod nginx"
  kubectl delete pod hello-k8s --ignore-not-found --wait=true >/dev/null
  kubectl run hello-k8s --image=nginx:alpine --restart=Never
  kubectl wait --for=condition=Ready pod/hello-k8s --timeout=180s
  kubectl get pod hello-k8s
  kubectl delete pod hello-k8s --wait=false >/dev/null
  log "Kubernetes fonctionne"
}

main() {
  local phase="${1:-}"
  shift || true
  case "$phase" in
    base) phase_base "$@" ;;
    start-docker) phase_start_docker ;;
    install-k8s) phase_install_k8s "$@" ;;
    cluster) phase_cluster "$@" ;;
    *) die "étape inconnue : '$phase' (base, start-docker, install-k8s, cluster)" ;;
  esac
}

main "$@"
