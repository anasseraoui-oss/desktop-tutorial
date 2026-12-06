#Requires -Version 5.1
<#
.SYNOPSIS
    Connecte Claude Desktop à Dolibarr via le serveur MCP "mcp-dolibarr",
    avec un utilisateur Dolibarr dédié en LECTURE SEULE.

.DESCRIPTION
    - installe Node.js LTS et Claude Desktop si besoin (winget) ;
    - crée/actualise l'utilisateur Dolibarr "assistant-ia" (lecture seule)
      et lui génère une nouvelle clé API ;
    - ajoute le serveur "dolibarr" dans claude_desktop_config.json
      (une copie .bak de l'ancien fichier est gardée).
    Relance-le quand tu veux pour régénérer la clé.
#>
[CmdletBinding()]
param(
    [string]$Distro = 'Ubuntu-24.04',
    [string]$AppDir = '',
    [string]$McpPackage = 'mcp-dolibarr@6.0.0',
    [switch]$NoPause
)

$ErrorActionPreference = 'Continue'
$env:WSL_UTF8 = '1'

trap {
    Write-Host "ERREUR : $_" -ForegroundColor Red
    if (-not $NoPause) { Read-Host 'Appuie sur Entrée pour fermer' }
    exit 1
}

function Write-Ok([string]$Message) { Write-Host "[OK] $Message" -ForegroundColor Green }
function Write-Warn([string]$Message) { Write-Host "[!]  $Message" -ForegroundColor Yellow }

function Update-SessionPath {
    $machine = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    $env:Path = "$machine;$userPath"
}

function Get-NodeMajor {
    $node = Get-Command node.exe -ErrorAction SilentlyContinue
    if (-not $node) { return 0 }
    $v = (& node.exe -v) -replace '^v', ''
    return [int]($v.Split('.')[0])
}

function Install-Winget([string]$Id, [string]$Name) {
    if (-not (Get-Command winget.exe -ErrorAction SilentlyContinue)) {
        throw "winget introuvable : installe '$Name' à la main puis relance."
    }
    Write-Host "Installation de $Name..."
    & winget.exe install --id $Id --exact --silent --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -ne 0) { throw "Installation de $Name échouée (code $LASTEXITCODE)." }
    Update-SessionPath
}

# 1. Node.js >= 22 (exigé par mcp-dolibarr)
if ((Get-NodeMajor) -lt 22) { Install-Winget 'OpenJS.NodeJS.LTS' 'Node.js LTS' }
if ((Get-NodeMajor) -lt 22) { throw 'Node.js 22 ou plus est requis. Ferme cette fenêtre et relance le script.' }
Write-Ok "Node.js $(& node.exe -v)"

# 2. Claude Desktop
$claudeDir = Join-Path $env:APPDATA 'Claude'
& winget.exe list --id Anthropic.Claude --exact --accept-source-agreements *> $null
if ($LASTEXITCODE -ne 0 -and -not (Test-Path $claudeDir)) {
    Install-Winget 'Anthropic.Claude' 'Claude Desktop'
}
Write-Ok 'Claude Desktop présent'

# 3. Utilisateur Dolibarr "assistant-ia" en lecture seule + clé API
if (-not $AppDir) {
    $linuxHome = ((& wsl.exe -d $Distro --exec sh -c 'printf %s "$HOME"') | Out-String).Trim()
    $AppDir = "$linuxHome/dolibarr"
}
$key = ((& wsl.exe -d $Distro --exec bash "$AppDir/dolibarr.sh" ai-key) | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or $key -notmatch '^[0-9a-f]{40}$') {
    throw "Impossible de créer la clé API (Dolibarr est-il démarré ? essaie $AppDir/dolibarr.sh status)."
}
Write-Ok "Utilisateur 'assistant-ia' prêt (lecture seule), nouvelle clé API générée"

# 4. claude_desktop_config.json
New-Item -ItemType Directory -Force -Path $claudeDir -ErrorAction Stop | Out-Null
$configPath = Join-Path $claudeDir 'claude_desktop_config.json'
$config = New-Object PSObject
if (Test-Path $configPath) {
    Copy-Item $configPath "$configPath.bak" -Force
    $raw = Get-Content -Path $configPath -Raw
    if ($raw -and $raw.Trim()) {
        try { $config = $raw | ConvertFrom-Json -ErrorAction Stop }
        catch { throw "Le fichier $configPath n'est pas un JSON valide. Corrige-le ou supprime-le, puis relance." }
    }
}
if (-not ($config.PSObject.Properties.Name -contains 'mcpServers')) {
    $config | Add-Member -NotePropertyName 'mcpServers' -NotePropertyValue (New-Object PSObject)
}
$server = [pscustomobject]@{
    command = 'npx'
    args    = @('-y', $McpPackage)
    env     = [pscustomobject]@{
        DOLIBARR_URL     = 'http://localhost:8080'
        DOLIBARR_API_KEY = $key
        MCP_READ_ONLY    = '1'
    }
}
$config.mcpServers | Add-Member -NotePropertyName 'dolibarr' -NotePropertyValue $server -Force
$json = $config | ConvertTo-Json -Depth 20
[IO.File]::WriteAllText($configPath, $json, (New-Object System.Text.UTF8Encoding $false))
Write-Ok "Serveur MCP 'dolibarr' ajouté dans $configPath"

# 5. Redémarrer Claude Desktop pour charger la configuration
Get-Process -Name 'claude' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Write-Host ''
Write-Host 'Ouvre Claude Desktop : dans une conversation, demande par exemple' -ForegroundColor Green
Write-Host '  "Liste les 10 produits de Dolibarr avec leur stock"' -ForegroundColor Green
Write-Warn "L'assistant peut seulement LIRE. Pour lui permettre d'écrire plus tard : Dolibarr >"
Write-Warn "Utilisateurs > assistant-ia > Permissions, puis MCP_READ_ONLY à 0 dans $configPath."
if (-not $NoPause) { Read-Host 'Appuie sur Entrée pour fermer' }
