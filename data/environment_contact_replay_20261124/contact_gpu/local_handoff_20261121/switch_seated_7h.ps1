[CmdletBinding(SupportsShouldProcess=$true)]
param([Parameter(Mandatory=$true)][ValidateSet('fast','cool','uniform','mixed')][string]$Mode)
$ErrorActionPreference='Stop'
$root=Join-Path $PSScriptRoot 'runs/field_rear_7h_20261122'
$ctrl=Join-Path $root 'controller.json'
$status=Get-Content -LiteralPath $ctrl -Raw | ConvertFrom-Json
if ($status.state -in @('finished','error')) { throw "Training is $($status.state)" }
if ($Mode -eq 'fast' -and $status.thermal_latched) { throw 'The thermal cap is latched at 2048 for this run' }
if (-not $PSCmdlet.ShouldProcess($root,"Request $Mode at the next completed PPO update")) { return }
$id=[guid]::NewGuid().ToString('N')
$tmp=Join-Path $root "request_$id.tmp"
$target=Join-Path $root 'request.json'
[IO.File]::WriteAllText($tmp,(@{mode=$Mode.ToLowerInvariant();id=$id}|ConvertTo-Json),[Text.UTF8Encoding]::new($false))
try {
    if ([IO.File]::Exists($target)) { [IO.File]::Replace($tmp,$target,$null) } else { [IO.File]::Move($tmp,$target) }
} finally { if ([IO.File]::Exists($tmp)) { [IO.File]::Delete($tmp) } }
Write-Output "Requested $Mode. The supervisor saves the current update before switching. The original deadline is retained."
