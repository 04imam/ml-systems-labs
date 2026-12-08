Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"

$scripts = @(
    "train.py",
    "latency_benchmark.py",
    "batch_benchmark.py",
    "thread_benchmark.py",
    "roofline_benchmark.py",
    "energy_benchmark.py",
    "export_onnx.py"
)

foreach ($script in $scripts) {
    Write-Host "`nRunning $script"
    python -u "src/$script"

    if ($LASTEXITCODE -ne 0) {
        throw "Failed: $script"
    }
}

for ($i = 1; $i -le 5; $i++) {
    Write-Host "`nRuntime benchmark $i of 5"
    python -u src/runtime_comparison.py

    if ($LASTEXITCODE -ne 0) {
        throw "Runtime benchmark failed"
    }

    Copy-Item results/runtime_comparison.json "results/runtime_run_$i.json"
    Copy-Item results/runtime_comparison_measurements.csv "results/runtime_run_$i.csv"
}

Write-Host "`nAll Lab 9 experiments completed successfully"
