# Poste DevOps léger sous Windows

> Dolibarr (ERP pour une boutique) + Claude via MCP : voir [`dolibarr/README.md`](dolibarr/README.md).

Un seul script PowerShell installe et **teste** :

| Outil | Choix léger |
|---|---|
| WSL 2 + **Ubuntu 24.04** | Linux dans Windows |
| **Windows Terminal** | terminal pour Ubuntu et PowerShell |
| **Docker Engine** | installé dans Ubuntu, *sans* Docker Desktop (beaucoup moins lourd) |
| **Kubernetes** | **k3d** (k3s dans Docker, ~1 conteneur) par défaut, ou **minikube** |
| **kubectl** | client Kubernetes |
| **Claude Desktop** | via `winget` (`Anthropic.Claude`) |

## Lancer

1. Télécharge le dépôt : bouton **Code → Download ZIP** sur la branche
   `claude/serene-mayer-8wc4gg`, puis dézippe.
2. Ouvre le dossier `windows` et **double-clique sur `INSTALLER.cmd`**
   (accepte la fenêtre administrateur).

Ou dans PowerShell :

```powershell
cd chemin\vers\desktop-tutorial\windows
Set-ExecutionPolicy -Scope Process Bypass -Force
.\setup-devops.ps1                      # k3d (défaut)
.\setup-devops.ps1 -Kubernetes minikube # minikube à la place
.\setup-devops.ps1 -Kubernetes none     # sans Kubernetes
.\setup-devops.ps1 -SkipClaude          # sans Claude Desktop
.\setup-devops.ps1 -TestOnly            # seulement retester Docker + Kubernetes
```

## Ce qui se passe

1. **WSL 2** : activé si absent. Windows redémarre une fois, puis le script
   **reprend tout seul** après la reconnexion.
2. **Ubuntu** : Ubuntu demande **un nom d'utilisateur et un mot de passe Linux**
   (choisis-les), puis tape `exit` pour que le script continue.
3. **Docker** : installé dans Ubuntu (script officiel `get.docker.com`),
   systemd activé, ton utilisateur ajouté au groupe `docker`.
4. **Test Docker** : `docker run --rm hello-world`.
5. **Kubernetes** : cluster `dev` créé, nœud `Ready`, un pod `nginx` démarré
   puis supprimé pour prouver que tout marche.
6. **Windows Terminal** et **Claude Desktop** via `winget`
   (sinon ouverture de `claude.ai/download`).

Le script est **idempotent** : relance-le autant de fois que nécessaire.
Il crée aussi `%USERPROFILE%\.wslconfig` (si absent) pour limiter WSL à 4 Go de
RAM et compacter son disque virtuel.

## Après

```bash
wsl -d Ubuntu-24.04
docker ps
kubectl get nodes
k3d cluster stop dev     # libère la RAM quand tu ne l'utilises pas
k3d cluster start dev
```

## Prérequis

- Windows 10 22H2 ou Windows 11, virtualisation activée dans le BIOS.
- ~6 Go d'espace disque libre, 8 Go de RAM conseillés.
