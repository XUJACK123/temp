param(
    [ValidateRange(1, 3600)]
    [int]$Interval = 15,
    [switch]$Once
)
$folder = Join-Path $PSScriptRoot 'runs'
function Read-Run([string]$Name) {
    $file = Join-Path $folder "$Name/status.json"
    if (Test-Path -LiteralPath $file) {
        try { Get-Content -LiteralPath $file -Raw | ConvertFrom-Json } catch { $null }
    }
}
function Show-Evaluation([string]$Name, [string]$Label) {
    $s = Read-Run $Name
    if ($null -eq $s) { return }
    if ($s.state -eq 'error') { Write-Output "$Label error $($s.message)"; return }
    $total = $s.fixed_seed_validation_worlds
    if ($null -eq $total) { $total=$s.envs }
    Write-Output "$Label $($s.state) | tick $($s.tick) | dual support $($s.supported_50ms)/$total | handoff $($s.handoffs)/$total | complete $($s.completed_stand_10s)/$total"
}
function Show-Training([string]$Name, [string]$Label, [int]$Updates) {
    $s=Read-Run $Name
    if ($null -eq $s) { return }
    if ($s.state -eq 'error') { Write-Output "$Label error $($s.message)"; return }
    $getup=$s.episodes.getup
    $rate='pending'
    if ($getup.finish -gt 0) { $rate='{0:P1}' -f ($getup.passed/$getup.finish) }
    $count = "$($s.update)"
    if ($Updates -gt 0) { $count += "/$Updates" }
    Write-Output "$Label $($s.state) | update $count | $($s.samples) steps | $([math]::Round([double]$s.fps)) steps/sec"
    Write-Output "Complete rise and hold $($getup.passed)/$($getup.finish) ($rate) | handoffs $($s.handoffs)"
    if ($null -ne $s.transition_restores) { Write-Output "Transition resets $($s.transition_restores)" }
}
do {
    Write-Output (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')
    Show-Evaluation 'port_remote_32' 'Local reference'
    foreach ($mode in @('board','park','kinematics')) { Show-Evaluation "port_${mode}_32" $mode }
    Show-Training 'handoff_local_512' 'Initial PPO' 36
    Show-Evaluation 'handoff_before_96' 'Paired replay before'
    Show-Evaluation 'handoff_local_validation_96' 'Paired replay after'
    $selection = Join-Path $folder 'handoff_specialist_selection.json'
    if (Test-Path -LiteralPath $selection) {
        $selected=Get-Content -LiteralPath $selection -Raw | ConvertFrom-Json
        Write-Output "Specialist start: $($selected.name)"
    }
    $bank=Read-Run 'handoff_state_bank'
    if ($null -ne $bank) {
        Write-Output "Transition bank $($bank.state) | $($bank.bank_cases) states"
        if ($bank.state -eq 'error') { Write-Output $bank.message }
    }
    Show-Training 'handoff_specialist_512' 'Handoff PPO' 100
    Show-Evaluation 'handoff_specialist_validation_96' 'Specialist held-out'
    Show-Evaluation 'six_hour_pair_original_96' 'Six-hour pairing original'
    $sixSelection=Join-Path $folder 'six_hour_start.json'
    if (Test-Path -LiteralPath $sixSelection) {
        $six=Get-Content -LiteralPath $sixSelection -Raw | ConvertFrom-Json
        Write-Output "Six-hour base $($six.selected_model) | paired original $($six.baseline_complete)/96 | specialist $($six.specialist_complete)/96"
    }
    $late=Read-Run 'six_hour_late_bank'
    if ($null -ne $late) { Write-Output "Late bank $($late.state) | $($late.bank_cases) states | near handoff $($late.late_bank_cases)" }
    Show-Training 'six_hour_stability_smoke' 'Six-hour preflight' 4
    $change=Read-Run 'handoff_local_6h_switch'
    $scale=Read-Run 'handoff_local_6h_scale'
    $hardware=Read-Run 'handoff_local_6h_hardware'
    $thermal=Read-Run 'handoff_local_6h_thermal'
    if ($thermal.segments) { $hardware=$thermal }
    elseif ($thermal) { Write-Output "Thermal plan $($thermal.state)" }
    if ($hardware.segments) { $scale=$hardware }
    elseif ($hardware) {
        Write-Output "Hardware test $($hardware.state)"
        if ($hardware.reason) { Write-Output $hardware.reason }
    }
    if ($null -ne $scale) {
        Write-Output "Scale test $($scale.state)"
        if ($scale.probing_envs) { Write-Output "Testing $($scale.probing_envs) parallel environments" }
        if ($scale.reason) { Write-Output $scale.reason }
        foreach ($probe in $scale.benchmarks) {
            if ($probe.state -eq 'complete') {
                $line="  $($probe.envs) envs | $($probe.fps) steps/sec | $($probe.peak_device_mib) MiB sampled"
                if ($probe.gpu) {
                    $line+=" | GPU $($probe.gpu.median_util_pct)% | peak $($probe.gpu.max_temp_c) C"
                }
                Write-Output $line
            } else {
                Write-Output "  $($probe.envs) envs | $($probe.reason)"
            }
        }
        if ($scale.limit_reason) { Write-Output $scale.limit_reason }
        if ($scale.fallback_envs) {
            Write-Output "Thermal guard | $($scale.temperature_guard_c) C for three consecutive readings | fallback $($scale.fallback_envs) envs"
        }
    }
    $segments=@()
    $activeRun='handoff_local_6h'
    $label='Six-hour PPO'
    if ($scale.segments) {
        $segments=@($scale.segments)
        $activeRun=$scale.active_run
        $label="Six-hour PPO ($($scale.envs) envs, resumed segment)"
    } elseif ($null -ne $change) {
        Write-Output "Parallel switch $($change.state)"
        if ($change.reason) { Write-Output $change.reason }
        if ($change.benchmark_fps) {
            Write-Output "Measured throughput | 512: $($change.baseline_fps) | 1024: $($change.benchmark_fps) steps/sec"
        }
        if ($change.active_run) {
            $segments=@($change.original)
            $activeRun=$change.active_run
            $label="Six-hour PPO ($($change.envs) envs, resumed segment)"
        }
    }
    if ($activeRun) {
        Show-Training $activeRun $label 0
        $current=Read-Run $activeRun
        if ($null -ne $current) { $segments+= $current }
    }
    if ($segments.Count -gt 0) {
        $elapsed=0.0
        $snapshots=$updates=$finished=$passed=0
        $samples=0L
        foreach ($segment in $segments) {
            $elapsed+=[double]$segment.elapsed_s
            $samples+=[long]$segment.samples
            $updates+=[int]$segment.update
            $snapshots+=@($segment.snapshots | Where-Object { $_ }).Count
            $finished+=[int]$segment.episodes.getup.finish
            $passed+=[int]$segment.episodes.getup.passed
        }
        if ($scale.segments -or $change.active_run) {
            Write-Output ("Total | update {0} | {1} steps | rise and hold {2}/{3}" -f $updates,$samples,$passed,$finished)
        }
        $spent=[TimeSpan]::FromSeconds($elapsed)
        $left=[TimeSpan]::FromSeconds([Math]::Max(0,21600-$elapsed))
        Write-Output ("Six-hour net budget | elapsed {0:hh\:mm\:ss} | remaining {1:hh\:mm\:ss} | checkpoints {2}" -f $spent,$left,$snapshots)
    }
    Show-Evaluation 'handoff_local_6h_before_96' 'Six-hour held-out before'
    Show-Evaluation 'handoff_local_6h_after_96' 'Six-hour held-out after'
    if ($Once) { break }
    Start-Sleep -Seconds $Interval
} while ($true)
