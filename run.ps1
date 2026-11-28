# Start the AERONAV workstation service on http://127.0.0.1:8000 (API docs: /docs).
#   .\run.ps1                 default storage: D:\FYP\backend\storage
#   .\run.ps1 -Port 8001
#   $env:AERONAV_STORAGE = 'E:\aeronav-data'; .\run.ps1     keep the data somewhere else
param([int]$Port = 8000, [string]$BindHost = '127.0.0.1')
Set-Location $PSScriptRoot
& (Join-Path $PSScriptRoot '.venv\Scripts\python.exe') -m uvicorn app.main:app --host $BindHost --port $Port
