@echo off
rem Double-clic : installe Dolibarr (demande les droits administrateur).
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup-dolibarr.ps1" %*
