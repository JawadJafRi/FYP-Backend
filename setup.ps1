# One-time setup of the AERONAV workstation service (run from PowerShell in D:\FYP\backend).
#   .\setup.ps1            CPU build of PyTorch
#   .\setup.ps1 -Cuda      CUDA 12.x build of PyTorch (NVIDIA GPU)
param([switch]$Cuda)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

if (-not (Test-Path .venv)) {
    py -3.12 -m venv .venv
}
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $py -m pip install --upgrade pip
$index = if ($Cuda) { 'https://download.pytorch.org/whl/cu126' } else { 'https://download.pytorch.org/whl/cpu' }
& $py -m pip install torch==2.14.1 torchvision==0.29.1 --index-url $index
& $py -m pip install -r requirements.txt

# Download the model weights once (SuperPoint, LightGlue, DINOv2) so the first run works offline
& $py -c "from app.core.models import get_matcher; get_matcher('superpoint', 2048); from app.core import retrieval; retrieval.load_model(); print('models ready')"
Write-Host 'Setup finished. Start the service with .\run.ps1'
