@echo off
rem Double-clic : lance setup-devops.ps1 (demande les droits administrateur).
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup-devops.ps1" %*
