#Requires -Version 5.1
<#
.SYNOPSIS
    Installe et teste un poste DevOps léger sous Windows :
    WSL 2 + Ubuntu, Windows Terminal, Docker Engine (dans WSL, sans Docker Desktop),
    Kubernetes léger (k3d par défaut, ou minikube) et Claude Desktop.

.DESCRIPTION
    Le script est idempotent : tu peux le relancer autant de fois que tu veux,
    il saute ce qui est déjà installé. Si Windows doit redémarrer (première
    activation de WSL), le script se relance tout seul après la reconnexion.

.EXAMPLE
    # PowerShell, dans le dossier du script :
    Set-ExecutionPolicy -Scope Process Bypass -Force
    .\setup-devops.ps1

.EXAMPLE
    .\setup-devops.ps1 -Kubernetes minikube
    .\setup-devops.ps1 -Kubernetes none -SkipClaude
    .\setup-devops.ps1 -TestOnly
#>
[CmdletBinding()]
param(
    [string]$Distro = 'Ubuntu-24.04',
    [ValidateSet('k3d', 'minikube', 'none')]
    [string]$Kubernetes = 'k3d',
    [switch]$SkipClaude,
    [switch]$SkipTerminal,
    [switch]$TestOnly
)

# 'Continue' : sous Windows PowerShell 5.1, 'Stop' transforme la sortie d'erreur
# normale des programmes (docker, wsl) en exception. Les codes de sortie sont
# vérifiés explicitement, et les cmdlets importantes utilisent -ErrorAction Stop.
$ErrorActionPreference = 'Continue'

# Garde la fenêtre ouverte en cas d'erreur pour pouvoir lire le message.
trap {
    Write-Host ''
    Write-Host "ERREUR : $_" -ForegroundColor Red
    Write-Host 'Corrige le problème puis relance le script (il reprend où il s''est arrêté).'
    Read-Host 'Appuie sur Entrée pour fermer'
    exit 1
}
$env:WSL_UTF8 = '1'   # sortie de wsl.exe en UTF-8 (sinon UTF-16 illisible)

$RawBase = 'https://raw.githubusercontent.com/anasseraoui-oss/desktop-tutorial/claude/serene-mayer-8wc4gg/windows'
$RunOnceName = 'SetupDevOpsResume'
$Results = [ordered]@{}

function Write-Step([string]$Message) {
    Write-Host ''
    Write-Host "=== $Message ===" -ForegroundColor Cyan
}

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

function Invoke-Native {
    # Lance un exécutable et lève une erreur si le code de sortie n'est pas 0.
    param([string]$File, [string[]]$Arguments, [string]$What)
    & $File @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$What a échoué (code $LASTEXITCODE)."
    }
}

function Invoke-Wsl {
    param([string[]]$Arguments, [switch]$Root, [string]$What = 'Commande WSL')
    $prefix = @('-d', $Distro)
    if ($Root) { $prefix += @('-u', 'root') }
    # --exec : pas de shell intermédiaire, les chemins avec espaces restent intacts.
    Invoke-Native -File 'wsl.exe' -Arguments ($prefix + @('--exec') + $Arguments) -What $What
}

function Test-WslInstalled {
    if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) { return $false }
    & wsl.exe --status *> $null
    return ($LASTEXITCODE -eq 0)
}

function Get-WslDistros {
    $out = & wsl.exe --list --quiet 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $out) { return @() }
    return @($out | ForEach-Object { ($_ -replace "`0", '').Trim() } | Where-Object { $_ })
}

function Register-Resume {
    $script = $PSCommandPath
    $argList = (ConvertTo-ArgumentList $PSBoundParametersCopy) -join ' '
    $cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$script`" $argList"
    New-Item -Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\RunOnce' -Force -ErrorAction Stop | Out-Null
    Set-ItemProperty -Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\RunOnce' -Name $RunOnceName -Value $cmd -ErrorAction Stop
}

function Test-Winget { return [bool](Get-Command winget.exe -ErrorAction SilentlyContinue) }

function Test-WingetPackage([string]$Id) {
    & winget.exe list --id $Id --exact --accept-source-agreements *> $null
    return ($LASTEXITCODE -eq 0)
}

function Install-WingetPackage([string]$Id, [string]$Name) {
    if (Test-WingetPackage $Id) {
        Write-Ok "$Name est déjà installé"
        return $true
    }
    Write-Host "Installation de $Name via winget..."
    & winget.exe install --id $Id --exact --silent --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -eq 0) {
        Write-Ok "$Name installé"
        return $true
    }
    Write-Warn "winget n'a pas pu installer $Name (code $LASTEXITCODE)"
    return $false
}

# ---------------------------------------------------------------------------
# 0. Droits administrateur (relance automatique avec UAC)
# ---------------------------------------------------------------------------
$PSBoundParametersCopy = @{} + $PSBoundParameters

if (-not (Test-Admin)) {
    if (-not $PSCommandPath) {
        throw "Enregistre ce script dans un fichier .ps1 puis lance-le depuis PowerShell."
    }
    Write-Host 'Relance du script en administrateur (accepte la fenêtre UAC)...'
    $argList = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"") + (ConvertTo-ArgumentList $PSBoundParametersCopy)
    Start-Process -FilePath 'powershell.exe' -Verb RunAs -ArgumentList $argList
    exit 0
}

Write-Host 'Poste DevOps léger : WSL + Ubuntu + Docker + Kubernetes + Claude Desktop' -ForegroundColor Magenta

# ---------------------------------------------------------------------------
# 1. WSL 2
# ---------------------------------------------------------------------------
if (-not $TestOnly) {
    Write-Step '1/6 WSL 2'
    if (Test-WslInstalled) {
        Write-Ok 'WSL est installé'
        & wsl.exe --update *> $null
        & wsl.exe --set-default-version 2 *> $null
    } else {
        Write-Host 'Activation de WSL (Windows redémarrera ensuite)...'
        Invoke-Native -File 'wsl.exe' -Arguments @('--install', '--no-distribution') -What 'wsl --install'
        Register-Resume
        Write-Warn 'Redémarrage nécessaire. Le script reprendra automatiquement après ta reconnexion.'
        $answer = Read-Host 'Redémarrer maintenant ? (O/N)'
        if ($answer -match '^[OoYy]') { Restart-Computer -Force }
        exit 0
    }
    $Results['WSL 2'] = 'OK'

    # Réglages légers : disque virtuel qui rend l'espace libéré, mémoire récupérée.
    $wslConfig = Join-Path $env:USERPROFILE '.wslconfig'
    if (-not (Test-Path $wslConfig)) {
        @(
            '[wsl2]'
            'memory=4GB'
            ''
            '[experimental]'
            'sparseVhd=true'
            'autoMemoryReclaim=gradual'
        ) | Set-Content -Path $wslConfig -Encoding ASCII -ErrorAction Stop
        Write-Ok "Fichier $wslConfig créé (4 Go max pour WSL, disque compact)"
    }
}

# ---------------------------------------------------------------------------
# 2. Ubuntu
# ---------------------------------------------------------------------------
if (-not $TestOnly) {
    Write-Step "2/6 Distribution $Distro"
    if ((Get-WslDistros) -contains $Distro) {
        Write-Ok "$Distro est déjà installée"
    } else {
        Write-Host "Installation de $Distro."
        Write-Warn "Ubuntu va te demander un nom d'utilisateur et un mot de passe Linux (à toi de les choisir)."
        Write-Warn "Quand tu vois l'invite 'tonnom@...:~$', tape  exit  puis Entrée pour continuer."
        Invoke-Native -File 'wsl.exe' -Arguments @('--install', '-d', $Distro) -What "Installation de $Distro"
        if (-not ((Get-WslDistros) -contains $Distro)) {
            throw "$Distro n'apparaît pas dans 'wsl --list'. Termine la configuration d'Ubuntu puis relance le script."
        }
        Write-Ok "$Distro installée"
    }
    $Results['Ubuntu'] = 'OK'
}

if (-not ((Get-WslDistros) -contains $Distro)) {
    throw "$Distro n'est pas installée. Lance le script sans -TestOnly."
}

$LinuxUser = ((& wsl.exe -d $Distro --exec whoami) | Out-String).Trim()
if (-not $LinuxUser -or $LinuxUser -eq 'root') {
    throw "L'utilisateur par défaut de $Distro est '$LinuxUser'. Ouvre Ubuntu une fois pour créer ton utilisateur, puis relance."
}
Write-Ok "Utilisateur Linux : $LinuxUser"

# Script Linux : à côté de ce fichier, sinon téléchargé depuis GitHub.
$localSh = if ($PSScriptRoot) { Join-Path $PSScriptRoot 'linux\setup-docker-k8s.sh' } else { '' }
$tmpSh = Join-Path $env:TEMP 'setup-docker-k8s.sh'
if ($localSh -and (Test-Path $localSh)) {
    $shContent = Get-Content -Path $localSh -Raw -ErrorAction Stop
} else {
    Write-Host 'Téléchargement du script Linux depuis GitHub...'
    $shContent = (Invoke-WebRequest -Uri "$RawBase/linux/setup-docker-k8s.sh" -UseBasicParsing -ErrorAction Stop).Content
}
# Fins de ligne Linux (LF) et UTF-8 sans BOM, sinon bash échoue.
$shContent = $shContent -replace "`r`n", "`n"
[IO.File]::WriteAllText($tmpSh, $shContent, (New-Object System.Text.UTF8Encoding $false))
$wslSh = ((& wsl.exe -d $Distro --exec wslpath -a ($tmpSh -replace '\\', '/')) | Out-String).Trim()

# ---------------------------------------------------------------------------
# 3. Docker Engine dans WSL
# ---------------------------------------------------------------------------
if (-not $TestOnly) {
    Write-Step '3/6 Docker Engine dans Ubuntu (sans Docker Desktop)'
    Invoke-Wsl -Root -Arguments @('bash', $wslSh, 'base', $LinuxUser) -What 'Installation de Docker'
    # Redémarre WSL pour activer systemd, le groupe docker et .wslconfig.
    & wsl.exe --shutdown
    Start-Sleep -Seconds 3
}
Invoke-Wsl -Root -Arguments @('bash', $wslSh, 'start-docker') -What 'Démarrage de Docker'

# ---------------------------------------------------------------------------
# 4. Test Docker
# ---------------------------------------------------------------------------
Write-Step '4/6 Test de Docker'
$hello = (& wsl.exe -d $Distro --exec docker run --rm hello-world 2>&1 | Out-String)
if ($LASTEXITCODE -eq 0 -and $hello -match 'Hello from Docker!') {
    Write-Ok 'docker run hello-world fonctionne'
    $Results['Docker'] = 'OK (hello-world)'
} else {
    Write-Host $hello
    $Results['Docker'] = 'ÉCHEC'
    throw 'Le test Docker a échoué. Voir le message ci-dessus.'
}

# ---------------------------------------------------------------------------
# 5. Kubernetes léger
# ---------------------------------------------------------------------------
Write-Step "5/6 Kubernetes ($Kubernetes)"
if ($Kubernetes -eq 'none') {
    Write-Host 'Kubernetes ignoré (-Kubernetes none).'
    $Results['Kubernetes'] = 'ignoré'
} else {
    if (-not $TestOnly) {
        Invoke-Wsl -Root -Arguments @('bash', $wslSh, 'install-k8s', $Kubernetes) -What "Installation de $Kubernetes"
    }
    Invoke-Wsl -Arguments @('bash', $wslSh, 'cluster', $Kubernetes) -What "Cluster $Kubernetes"
    Write-Ok "Cluster $Kubernetes prêt et testé"
    $Results['Kubernetes'] = "OK ($Kubernetes)"
}

# ---------------------------------------------------------------------------
# 6. Applications Windows : Windows Terminal et Claude Desktop
# ---------------------------------------------------------------------------
if (-not $TestOnly) {
    Write-Step '6/6 Applications Windows'
    if (-not (Test-Winget)) {
        Write-Warn "winget est introuvable. Installe 'App Installer' depuis le Microsoft Store, puis relance."
    }

    if ($SkipTerminal) {
        $Results['Windows Terminal'] = 'ignoré'
    } elseif (Get-Command wt.exe -ErrorAction SilentlyContinue) {
        Write-Ok 'Windows Terminal est déjà installé'
        $Results['Windows Terminal'] = 'OK'
    } elseif ((Test-Winget) -and (Install-WingetPackage 'Microsoft.WindowsTerminal' 'Windows Terminal')) {
        $Results['Windows Terminal'] = 'OK'
    } else {
        $Results['Windows Terminal'] = 'à installer depuis le Microsoft Store'
    }

    if ($SkipClaude) {
        $Results['Claude Desktop'] = 'ignoré'
    } elseif ((Test-Winget) -and (Install-WingetPackage 'Anthropic.Claude' 'Claude Desktop')) {
        $Results['Claude Desktop'] = 'OK'
    } else {
        Write-Warn 'Ouverture de la page de téléchargement officielle de Claude Desktop.'
        Start-Process 'https://claude.ai/download'
        $Results['Claude Desktop'] = 'à installer depuis claude.ai/download'
    }
}

# ---------------------------------------------------------------------------
# Résumé
# ---------------------------------------------------------------------------
Remove-ItemProperty -Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\RunOnce' -Name $RunOnceName -ErrorAction SilentlyContinue
Write-Step 'Résumé'
foreach ($entry in $Results.GetEnumerator()) {
    '{0,-18} {1}' -f $entry.Key, $entry.Value | Write-Host
}
Write-Host ''
Write-Host "Ouvre Ubuntu avec :  wsl -d $Distro" -ForegroundColor Green
Write-Host 'Puis essaie      :  docker ps ; kubectl get nodes' -ForegroundColor Green
Read-Host 'Appuie sur Entrée pour fermer'
