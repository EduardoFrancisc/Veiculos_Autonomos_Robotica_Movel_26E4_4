# Execute na pasta VSCode. Usa diretamente o Python do ambiente virtual.
$ErrorActionPreference = "Stop"
$py = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    throw "Ambiente .venv não encontrado. Crie-o e instale requirements.txt primeiro."
}

Write-Host "[1/3] Pré-verificando MetaDrive, seeds e câmera RGB..."
& $py verificar_ambiente.py
if ($LASTEXITCODE -ne 0) { throw "A pré-verificação falhou. Não prossiga com os exemplos." }

Write-Host "[2/3] Executando Exemplo 01..."
& $py exemplos/01_verificar_instalacao.py
if ($LASTEXITCODE -ne 0) { throw "O Exemplo 01 falhou." }

Write-Host "[3/3] Executando Exemplo 02..."
& $py exemplos/02_criar_ambiente_camera.py
if ($LASTEXITCODE -ne 0) { throw "O Exemplo 02 falhou." }

Write-Host "Pré-teste concluído: os três testes terminaram sem erro."
