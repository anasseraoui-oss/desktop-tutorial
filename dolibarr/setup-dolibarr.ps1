#Requires -Version 5.1
<#
.SYNOPSIS
    Installe Dolibarr (ERP/CRM + caisse TakePOS) en local sous Windows, dans
    Docker sur WSL Ubuntu, avec sauvegarde quotidienne, démarrage automatique
    et (option) connexion à Claude Desktop via MCP en lecture seule.

.DESCRIPTION
    Prérequis : WSL + Ubuntu + Docker, installés par ..\windows\INSTALLER.cmd.
    Le script est idempotent : relance-le sans risque, les données sont gardées.

.EXAMPLE
    .\setup-dolibarr.ps1 -CompanyName "Droguerie Al Amal"
    .\setup-dolibarr.ps1 -SkipMcp
    .\setup-dolibarr.ps1 -BackupTime 21:30
#>
[CmdletBinding()]
param(
    [string]$Distro = 'Ubuntu-24.04',
    [string]$CompanyName = 'Ma Droguerie',
    [string]$BackupTime = '20:00',
    [switch]$SkipMcp
)

# 'Continue' : sous Windows PowerShell 5.1, 'Stop' transforme la sortie d'erreur
# normale de wsl/docker en exception. Les codes de sortie sont vérifiés.
$ErrorActionPreference = 'Continue'
$env:WSL_UTF8 = '1'

$RawBase = 'https://raw.githubusercontent.com/anasseraoui-oss/desktop-tutorial/claude/serene-mayer-8wc4gg/dolibarr'
$DataDir = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'Dolibarr'
$BackupDir = Join-Path $DataDir 'Sauvegardes'
$CredFile = Join-Path $DataDir 'IDENTIFIANTS.txt'
$Url = 'http://localhost:8080'

trap {
    Write-Host ''
    Write-Host "ERREUR : $_" -ForegroundColor Red
    Write-Host 'Corrige le problème puis relance le script (tes données sont conservées).'
    Read-Host 'Appuie sur Entrée pour fermer'
    exit 1
}

function Write-Step([string]$Message) { Write-Host ''; Write-Host "=== $Message ===" -ForegroundColor Cyan }
function Write-Ok([string]$Message) { Write-Host "[OK] $Message" -ForegroundColor Green }
function Write-Warn([string]$Message) { Write-Host "[!]  $Message" -ForegroundColor Yellow }

function Test-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    return ([Security.Principal.WindowsPrincipal]$id).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function ConvertTo-ArgumentList([hashtable]$Bound) {
    $list = @()
    foreach ($entry in $Bound.GetEnumerator()) {
        if ($entry.Value -is [System.Management.Automation.SwitchParameter]) {
            if ($entry.Value.IsPresent) { $list += "-$($entry.Key)" }
        } else {
            $list += "-$($entry.Key)"
            $list += "`"$($entry.Value)`""
        }
    }
    return $list
}

# Exécute une commande dans Ubuntu sans passer par un shell (les espaces restent sûrs).
function Invoke-Wsl {
    param([string[]]$Arguments, [switch]$Root, [string]$What = 'Commande WSL', [switch]$Capture)
    $prefix = @('-d', $Distro)
    if ($Root) { $prefix += @('-u', 'root') }
    $all = $prefix + @('--exec') + $Arguments
    if ($Capture) {
        $out = & wsl.exe @all
        if ($LASTEXITCODE -ne 0) { throw "$What a échoué (code $LASTEXITCODE)." }
        return (($out | Out-String).Trim())
    }
    & wsl.exe @all
    if ($LASTEXITCODE -ne 0) { throw "$What a échoué (code $LASTEXITCODE)." }
}

function ConvertTo-WslPath([string]$WindowsPath) {
    return Invoke-Wsl -Capture -Arguments @('wslpath', '-a', ($WindowsPath -replace '\\', '/')) -What 'wslpath'
}

# Copie un fichier du dépôt (local, sinon GitHub) dans ~/dolibarr, en fins de ligne LF.
function Copy-ToWsl([string]$RelativePath, [string]$TargetDir) {
    $local = Join-Path $PSScriptRoot ($RelativePath -replace '/', '\')
    if ($PSScriptRoot -and (Test-Path $local)) {
        $content = Get-Content -Path $local -Raw -ErrorAction Stop
    } else {
        $content = (Invoke-WebRequest -Uri "$RawBase/$RelativePath" -UseBasicParsing -ErrorAction Stop).Content
    }
    $content = $content -replace "`r`n", "`n"
    $tmp = Join-Path $env:TEMP ([IO.Path]::GetFileName($RelativePath))
    [IO.File]::WriteAllText($tmp, $content, (New-Object System.Text.UTF8Encoding $false))
    $src = ConvertTo-WslPath $tmp
    Invoke-Wsl -Arguments @('cp', $src, "$TargetDir/$([IO.Path]::GetFileName($RelativePath))") -What "Copie de $RelativePath"
    Remove-Item $tmp -ErrorAction SilentlyContinue
}

# ---------------------------------------------------------------------------
# 0. Administrateur (nécessaire pour les tâches planifiées)
# ---------------------------------------------------------------------------
if (-not (Test-Admin)) {
    if (-not $PSCommandPath) { throw 'Enregistre ce script dans un fichier .ps1 puis lance-le.' }
    Write-Host 'Relance en administrateur (accepte la fenêtre UAC)...'
    $argList = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"") + (ConvertTo-ArgumentList (@{} + $PSBoundParameters))
    Start-Process -FilePath 'powershell.exe' -Verb RunAs -ArgumentList $argList
    exit 0
}

Write-Host "Installation de Dolibarr pour : $CompanyName" -ForegroundColor Magenta

# ---------------------------------------------------------------------------
# 1. Prérequis : Ubuntu + Docker
# ---------------------------------------------------------------------------
Write-Step '1/6 Vérification de WSL, Ubuntu et Docker'
$distros = @(& wsl.exe --list --quiet 2>$null | ForEach-Object { ($_ -replace "`0", '').Trim() } | Where-Object { $_ })
if (-not ($distros -contains $Distro)) {
    throw "$Distro n'est pas installée. Lance d'abord ..\windows\INSTALLER.cmd puis relance ce script."
}
& wsl.exe -d $Distro -u root --exec sh -c 'systemctl start docker 2>/dev/null || service docker start >/dev/null 2>&1; true'
& wsl.exe -d $Distro --exec docker info *> $null
if ($LASTEXITCODE -ne 0) {
    throw "Docker ne fonctionne pas dans $Distro. Lance ..\windows\INSTALLER.cmd (ou setup-devops.ps1 -TestOnly) puis relance."
}
$LinuxHome = Invoke-Wsl -Capture -Arguments @('sh', '-c', 'printf %s "$HOME"') -What 'Lecture du dossier personnel'
$AppDir = "$LinuxHome/dolibarr"
Write-Ok "Docker fonctionne. Dossier Dolibarr : $AppDir"

# ---------------------------------------------------------------------------
# 2. Fichiers et mots de passe
# ---------------------------------------------------------------------------
Write-Step '2/6 Fichiers de configuration'
Invoke-Wsl -Arguments @('mkdir', '-p', $AppDir) -What 'Création du dossier'
Copy-ToWsl 'docker-compose.yml' $AppDir
Copy-ToWsl 'linux/dolibarr.sh' $AppDir
Copy-ToWsl 'linux/create-ai-user.php' $AppDir
$installOut = Invoke-Wsl -Capture -Arguments @('bash', "$AppDir/dolibarr.sh", 'install', $CompanyName) -What 'Configuration'
$AdminPassword = ([regex]::Match($installOut, 'ADMIN_PASSWORD=(\S+)')).Groups[1].Value
if (-not $AdminPassword) { throw "Impossible de lire le mot de passe administrateur." }

New-Item -ItemType Directory -Force -Path $BackupDir -ErrorAction Stop | Out-Null
if (-not (Test-Path $CredFile)) {
    @(
        'Dolibarr - identifiants (garde ce fichier en lieu sûr)'
        ''
        "Adresse        : $Url"
        'Utilisateur    : admin'
        "Mot de passe   : $AdminPassword"
        ''
        'Change ce mot de passe après la première connexion :'
        'menu en haut à droite > ta fiche > Modifier le mot de passe.'
        ''
        "Sauvegardes    : $BackupDir (tous les jours à $BackupTime, 30 jours gardés)"
    ) | Set-Content -Path $CredFile -Encoding UTF8 -ErrorAction Stop
    # Fichier lisible uniquement par toi.
    & icacls.exe $CredFile /inheritance:r /grant:r "$($env:USERNAME):F" *> $null
}
Write-Ok "Identifiants enregistrés dans $CredFile"

# ---------------------------------------------------------------------------
# 3. Démarrage de Dolibarr
# ---------------------------------------------------------------------------
Write-Step '3/6 Démarrage de Dolibarr (première fois : 5 à 15 minutes)'
Invoke-Wsl -Arguments @('bash', "$AppDir/dolibarr.sh", 'up') -What 'Démarrage de Dolibarr'
Write-Ok "Dolibarr fonctionne sur $Url"

# ---------------------------------------------------------------------------
# 4. Tâches planifiées : démarrage automatique + sauvegarde quotidienne
# ---------------------------------------------------------------------------
Write-Step '4/6 Démarrage automatique et sauvegarde quotidienne'
$user = "$env:USERDOMAIN\$env:USERNAME"
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::Zero)

$keepCmd = "wsl.exe -d $Distro -u root --exec env DOLIBARR_DIR='$AppDir' bash '$AppDir/dolibarr.sh' keepalive"
$startAction = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -WindowStyle Hidden -Command `"$keepCmd`""
Register-ScheduledTask -TaskName 'Dolibarr - Demarrage' -Action $startAction -Trigger (New-ScheduledTaskTrigger -AtLogOn -User $user) `
    -Principal $principal -Settings $settings -Description 'Démarre Docker et Dolibarr dans WSL et les garde actifs.' -Force -ErrorAction Stop | Out-Null

$wslBackupDir = ConvertTo-WslPath $BackupDir
$backupCmd = "wsl.exe -d $Distro --exec bash '$AppDir/dolibarr.sh' backup '$wslBackupDir'"
$backupAction = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -WindowStyle Hidden -Command `"$backupCmd`""
$backupSettings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName 'Dolibarr - Sauvegarde' -Action $backupAction -Trigger (New-ScheduledTaskTrigger -Daily -At $BackupTime) `
    -Principal $principal -Settings $backupSettings -Description "Sauvegarde Dolibarr dans $BackupDir." -Force -ErrorAction Stop | Out-Null

Start-ScheduledTask -TaskName 'Dolibarr - Demarrage'
Write-Ok "Démarrage automatique à l'ouverture de session"
Write-Host 'Première sauvegarde de test...'
Invoke-Wsl -Arguments @('bash', "$AppDir/dolibarr.sh", 'backup', $wslBackupDir) -What 'Sauvegarde de test'
Write-Ok "Sauvegarde quotidienne à $BackupTime dans $BackupDir"

# ---------------------------------------------------------------------------
# 5. Raccourci sur le Bureau
# ---------------------------------------------------------------------------
Write-Step '5/6 Raccourci Bureau'
$shortcut = Join-Path ([Environment]::GetFolderPath('Desktop')) 'Dolibarr.url'
"[InternetShortcut]`r`nURL=$Url`r`n" | Set-Content -Path $shortcut -Encoding ASCII
Write-Ok "Raccourci créé : $shortcut"

# ---------------------------------------------------------------------------
# 6. Claude Desktop + MCP (lecture seule)
# ---------------------------------------------------------------------------
if ($SkipMcp) {
    Write-Step '6/6 Connexion à Claude : ignorée (-SkipMcp)'
} else {
    Write-Step '6/6 Connexion à Claude Desktop (MCP, lecture seule)'
    $mcpScript = Join-Path $PSScriptRoot 'configure-mcp.ps1'
    if (Test-Path $mcpScript) {
        & $mcpScript -Distro $Distro -AppDir $AppDir -NoPause
        if ($LASTEXITCODE -ne 0) {
            Write-Warn 'La connexion à Claude a échoué. Dolibarr marche quand même : relance configure-mcp.ps1 plus tard.'
        }
    } else {
        Write-Warn 'configure-mcp.ps1 introuvable à côté de ce script : étape ignorée.'
    }
}

Write-Step 'Terminé'
Write-Host "Ouvre Dolibarr : $Url  (raccourci 'Dolibarr' sur le Bureau)" -ForegroundColor Green
Write-Host "Utilisateur : admin   Mot de passe : voir $CredFile" -ForegroundColor Green
Start-Process $Url
Read-Host 'Appuie sur Entrée pour fermer'
