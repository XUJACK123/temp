param([ValidateRange(2,3600)][int]$Interval=15,[switch]$Once)
$ErrorActionPreference='Stop'
$root=Join-Path $PSScriptRoot 'runs/field_rear_7h_20261122'
function Read-State($path) {
    if (-not [IO.File]::Exists($path)) { return }
    $share=[IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    $file=[IO.File]::Open($path,[IO.FileMode]::Open,[IO.FileAccess]::Read,$share)
    try { $reader=[IO.StreamReader]::new($file); $reader.ReadToEnd() | ConvertFrom-Json } finally { $file.Dispose() }
}
function Rate($n,$d) {
    if ($d -gt 0) { return ('{0}/{1} ({2:P1})' -f $n,$d,([double]$n/$d)) }
    return 'pending (no completed episodes)'
}
do {
    $c=Read-State (Join-Path $root 'controller.json')
    if ($null -eq $c) { Write-Output 'Waiting for supervisor'; if ($Once) { break }; Start-Sleep -Seconds $Interval; continue }
    $s=$null
    if ($c.segment) { $s=Read-State (Join-Path (Join-Path $root $c.segment) 'status.json') }
    $now=[DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    $end=[DateTimeOffset]::FromUnixTimeSeconds([long][math]::Floor($c.deadline_unix)).ToOffset([timespan]::FromHours(8))
    $remain=[timespan]::FromSeconds([math]::Max(0,$c.deadline_unix-$now))
    $base=$c.previous_totals
    $ep=$s.episodes.getup
    $u=[long]$base.update+[long]$s.update; $steps=[long]$base.samples+[long]$s.samples
    $pass=[long]$base.passed+[long]$ep.passed; $count=[long]$base.finish+[long]$ep.finish
    $age=[math]::Max(0, [int]($now-$c.updated_unix))
    $temp=if ($null -eq $c.temp_c) {'unavailable'} else { "$($c.temp_c) C" }
    Write-Output ("{0} | {1} | {2} envs | {3} | {4} left | end {5} HKT" -f (Get-Date -Format 'HH:mm:ss'),$c.state,$c.envs,$c.profile,$remain.ToString('hh\:mm\:ss'),$end.ToString('MM-dd HH:mm:ss'))
    Write-Output ("PPO {0} | {1:N0} steps | {2:N0} steps/s | handoffs {3}" -f $u,$steps,[double]$s.fps,([long]$base.handoffs+[long]$s.handoffs))
    Write-Output ("Training episodes, full rise + 10s balance: total {0} | rolling window {1}" -f (Rate $pass $count),(Rate $ep.recent_passed $ep.recent_finished))
    Write-Output ("GPU {0} | consecutive >=85 C: {1}/3 | thermal latch {2} | supervisor data age {3}s" -f $temp,$c.hot_samples,$c.thermal_latched,$age)
    if ($c.stop_reason) { Write-Output "Switch reason: $($c.stop_reason)" }
    if ($c.error) { Write-Output "Error: $($c.error)" }
    if ($Once -or $c.state -in @('error','finished')) { break }
    Start-Sleep -Seconds $Interval
} while ($true)
