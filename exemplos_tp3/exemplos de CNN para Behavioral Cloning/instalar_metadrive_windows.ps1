# Execute na pasta VSCode. O script usa o Python 3.11 disponível no comando python.
$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    python -m venv .venv
}

$py = Join-Path (Get-Location) ".venv\Scripts\python.exe"
$ver = & $py --version
Write-Host "Interpretador selecionado: $ver"
if ($ver -notmatch "Python 3\.11\.") {
    throw "Este pacote recomenda Python 3.11. Selecione Python 3.11 e recrie .venv."
}

& $py -m pip install --upgrade pip setuptools wheel
& $py -m pip install -r requirements.txt
& $py -m metadrive.pull_asset
& $py verificar_ambiente.py
