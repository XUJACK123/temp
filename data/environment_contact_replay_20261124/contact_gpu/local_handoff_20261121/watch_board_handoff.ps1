param(
    [ValidateRange(2, 3600)][int]$Interval = 20,
    [switch]$Once
)

$mode = if ($Once) { 'status' } else { 'watch' }
$runDirectory = '/home/xuyue/zhongzhuang-wsl-gpu/runs/board_handoff_short_20261123/train'
& "$env:SystemRoot\System32\wsl.exe" -d Ubuntu-22.04 --cd "$PSScriptRoot" -- /usr/bin/python3 -u manage_transfer_long.py $mode --root $runDirectory --interval $Interval
exit $LASTEXITCODE
