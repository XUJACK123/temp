param(
    [ValidateRange(2,3600)][int]$Interval=20,
    [switch]$Once
)
$wsl = "$env:SystemRoot\System32\wsl.exe"
$base = '/home/xuyue/zhongzhuang-wsl-gpu/runs/board_handoff_short_20261123'
$folder = & $wsl -d Ubuntu-22.04 -- cat "$base/latest_gate_breaks.txt"
if ($LASTEXITCODE -ne 0 -or -not $folder) { throw 'Could not read the current firmware-gate job path.' }
$root = "$($folder.Trim())/train"
$mode = if ($Once) {'status'} else {'watch'}
& $wsl -d Ubuntu-22.04 --cd "$PSScriptRoot" -- /usr/bin/python3 -u manage_transfer_long.py $mode --root $root --interval $Interval
exit $LASTEXITCODE
