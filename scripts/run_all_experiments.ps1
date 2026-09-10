# Run all ELIXIR research experiments sequentially
$ErrorActionPreference = "Continue"
Set-Location "c:\ELIXER\ELIXER"

$logDir = "logs/experiment_suite"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$masterLog = "$logDir/suite_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"

$configs = @(
    "config/experiments/baseline.yaml",
    "config/experiments/resource_moderate.yaml",
    "config/experiments/resource_severe.yaml",
    "config/experiments/resource_full.yaml",
    "config/experiments/observation_50.yaml",
    "config/experiments/observation_100.yaml",
    "config/experiments/observation_delay.yaml",
    "config/experiments/observation_mask_validation.yaml",
    "config/experiments/safety_ablation.yaml",
    "config/experiments/component_ablation.yaml",
    "config/experiments/distribution_shift.yaml",
    "config/experiments/cross_scenario.yaml",
    "config/experiments/multiseed.yaml",
    "config/experiments/pareto_analysis.yaml",
    "config/experiments/failure_analysis.yaml",
    "config/experiments/counterfactual.yaml",
    "config/experiments/resource_aware_eval.yaml",
    "config/experiments/reward_ablation.yaml",
    "config/experiments/neurips_primary.yaml"
)

"=== ELIXIR Experiment Suite Started $(Get-Date -Format o) ===" | Tee-Object -FilePath $masterLog

foreach ($cfg in $configs) {
    $name = Split-Path $cfg -Leaf
    "[$name] START $(Get-Date -Format o)" | Tee-Object -FilePath $masterLog -Append
    python -m experiments.run_experiment --config $cfg --benchmark-only 2>&1 | Tee-Object -FilePath "$logDir/$name.log" -Append
    $code = $LASTEXITCODE
    "[$name] END exit=$code $(Get-Date -Format o)" | Tee-Object -FilePath $masterLog -Append
    if ($code -ne 0) {
        "[$name] FAILED - continuing..." | Tee-Object -FilePath $masterLog -Append
    }
}

"=== ELIXIR Experiment Suite Finished $(Get-Date -Format o) ===" | Tee-Object -FilePath $masterLog -Append
python scripts/generate_research_report.py 2>&1 | Tee-Object -FilePath $masterLog -Append
