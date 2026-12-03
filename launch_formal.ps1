$ErrorActionPreference = 'Stop'
$Host.UI.RawUI.WindowTitle = 'Document QA | Formal Experiment | 200 Questions'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding
Set-Location -LiteralPath $PSScriptRoot
$environmentInfo = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'environment.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$pythonExecutable = $environmentInfo.python_executable
Write-Host 'Document QA formal experiment: independent local terminal'
Write-Host 'English output is saved under runs/formal. Keep Ollama and this terminal open.'
& $pythonExecutable -X utf8 -u (Join-Path $PSScriptRoot 'run_formal.py')
$formalExitCode = $LASTEXITCODE
if ($formalExitCode -ne 0) {
    Write-Host "Experiment stopped with exit code $formalExitCode. Saved files were preserved."
} else {
    Write-Host 'Experiment finished. Read runs/formal/status.json and table.md for results.'
}
Write-Host 'You may close this terminal after the experiment has stopped.'
