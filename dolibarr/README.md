# Dolibarr en local (droguerie, boutique) + Claude via MCP

Installe **Dolibarr 22** (ERP/CRM gratuit) sur ton PC Windows, avec :

- produits et stock, clients et fournisseurs, commandes, factures, caisse **TakePOS** ;
- pays **Maroc** configuré, nom de la boutique au choix ;
- accès **uniquement depuis ce PC** (`http://localhost:8080`, rien d'ouvert sur le réseau) ;
- **mots de passe aléatoires** générés à l'installation ;
- **sauvegarde automatique chaque jour** (base + documents, 30 jours gardés) dans
  `Documents\Dolibarr\Sauvegardes` ;
- **démarrage automatique** à l'ouverture de session ;
- **Claude Desktop connecté** via le serveur MCP `mcp-dolibarr`, avec un
  utilisateur Dolibarr dédié **en lecture seule**.

## Installation

1. Si ce n'est pas déjà fait : `..\windows\INSTALLER.cmd` (WSL + Ubuntu + Docker).
   Tu peux mettre `-Kubernetes none` si tu ne veux pas Kubernetes.
2. Double-clique sur **`INSTALLER-DOLIBARR.cmd`**, ou dans PowerShell :

```powershell
Set-ExecutionPolicy -Scope Process Bypass -Force
.\setup-dolibarr.ps1 -CompanyName "Droguerie Al Amal"
.\setup-dolibarr.ps1 -SkipMcp          # sans Claude
.\setup-dolibarr.ps1 -BackupTime 21:30 # autre heure de sauvegarde
```

3. Le navigateur s'ouvre sur Dolibarr. Identifiants : `Documents\Dolibarr\IDENTIFIANTS.txt`.
   **Change le mot de passe admin** après la première connexion.

## Durée

| Étape | Temps |
|---|---|
| WSL + Ubuntu + Docker (si absent) | 20 à 40 min (dont un redémarrage) |
| Dolibarr (téléchargement des images) | 5 à 15 min |
| Claude + MCP | 5 min |
| Prise en main (produits, clients, une vente test) | 1 à 2 jours |
| Boutique réellement configurée (catalogue, stock initial) | environ 1 semaine |

## Utilisation de Claude

Dans Claude Desktop, demande par exemple :

- « Liste les produits dont le stock est inférieur à 5 »
- « Quelles sont les factures impayées ? »
- « Quel est le chiffre d'affaires de ce mois ? »

L'utilisateur `assistant-ia` ne peut **que lire**. Pour autoriser l'écriture plus
tard : Dolibarr → Utilisateurs → `assistant-ia` → Permissions, puis mettre
`MCP_READ_ONLY` à `0` dans `%APPDATA%\Claude\claude_desktop_config.json`.
Relancer `configure-mcp.ps1` régénère la clé API.

## Commandes utiles (dans Ubuntu : `wsl -d Ubuntu-24.04`)

```bash
bash ~/dolibarr/dolibarr.sh status          # état des conteneurs
bash ~/dolibarr/dolibarr.sh logs web        # journaux
bash ~/dolibarr/dolibarr.sh backup /mnt/c/Users/<toi>/Documents/Dolibarr/Sauvegardes
bash ~/dolibarr/dolibarr.sh restore <dolibarr-db-....sql.gz> [dolibarr-docs-....tar.gz]
bash ~/dolibarr/dolibarr.sh down            # arrêter
bash ~/dolibarr/dolibarr.sh up              # démarrer
```

## Sécurité et données

- Copie aussi le dossier `Sauvegardes` sur une **clé USB ou un cloud** chaque
  semaine : une sauvegarde sur le même disque ne protège pas d'une panne du PC.
- Ne publie pas le port 8080 sur Internet.
- Un onduleur évite les coupures brutales pendant l'écriture en base.
- Les données lues par Claude sont envoyées à Anthropic pour être traitées.
- `mcp-dolibarr` est un projet communautaire (MIT, Digital Factory Sénégal),
  pas un produit officiel Dolibarr. La version est figée (`6.0.0`).
