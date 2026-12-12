param(
    [ValidateRange(2,3600)][int]$Interval = 20,
    [switch]$Once
)
$mode = if ($Once) { 'status' } else { 'watch' }
& "$env:SystemRoot\System32\wsl.exe" -d Ubuntu-22.04 --cd "$PSScriptRoot" -- /usr/bin/python3 -u manage_transfer_long.py $mode --interval $Interval
exit $LASTEXITCODE
