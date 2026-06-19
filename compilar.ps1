# compilar.ps1 — compila la presentación Beamer
# Ejecutar desde PowerShell: .\compilar.ps1

$ErrorActionPreference = 'Stop'

# Buscar pdflatex automáticamente
$candidates = @(
  "C:\Users\$env:USERNAME\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe",
  "C:\Program Files\MiKTeX\miktex\bin\x64\pdflatex.exe",
  "C:\texlive\2024\bin\windows\pdflatex.exe"
)

$pdflatex = $null
foreach ($c in $candidates) {
  if (Test-Path $c) { $pdflatex = $c; break }
}

if (-not $pdflatex) {
  # Fallback: search PATH
  $pdflatex = (Get-Command pdflatex -ErrorAction SilentlyContinue)?.Source
}

if (-not $pdflatex) {
  Write-Error "pdflatex no encontrado. Instala MiKTeX desde https://miktex.org/download"
  exit 1
}

Write-Output "Usando: $pdflatex"
Set-Location $PSScriptRoot

# Primera pasada
Write-Output "`n[1/2] Primera compilación..."
& $pdflatex -shell-escape -interaction=nonstopmode "presentacion.tex"

# Segunda pasada (referencias y TOC)
Write-Output "`n[2/2] Segunda compilación (referencias)..."
& $pdflatex -shell-escape -interaction=nonstopmode "presentacion.tex"

if (Test-Path "presentacion.pdf") {
  $size = [math]::Round((Get-Item "presentacion.pdf").Length / 1024)
  Write-Output "`n✅ PDF generado: presentacion.pdf ($size KB)"
  Start-Process "presentacion.pdf"
} else {
  Write-Error "Error: no se generó el PDF. Revisa presentacion.log"
}
