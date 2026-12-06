param(
    [ValidateSet('test','smoke','pilot','analysis')][string]$Mode = 'test',
    [string]$Python = '.\.venv\Scripts\python.exe',
    [string]$Output = 'results/reproduced'
)
$ErrorActionPreference = 'Stop'
$taskPrevious = Get-Location
try {
    Set-Location -LiteralPath $PSScriptRoot
    switch ($Mode) {
        'test' { & $Python -m unittest discover -s tests -v }
        'smoke' { & $Python -m dt_course.cli suite --config configs/smoke.json --output $Output --threads 2 }
        'pilot' { & $Python -m dt_course.cli suite --config configs/pilot.json --output $Output --threads 2 }
        'analysis' { & $Python -m dt_course.analysis --input results/pilot --output $Output }
    }
    if ($LASTEXITCODE -ne 0) { throw "Команда завершилась с кодом $LASTEXITCODE" }
} finally { Set-Location -LiteralPath $taskPrevious }
