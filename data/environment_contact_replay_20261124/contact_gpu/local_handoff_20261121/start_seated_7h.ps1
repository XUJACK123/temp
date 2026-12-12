$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
Add-Type -TypeDefinition 'using System.Runtime.InteropServices; public static class WheellegSevenHourPower { [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags); }'
$hold = [WheellegSevenHourPower]::SetThreadExecutionState([uint32]2147483649)
try {
    & "$env:SystemRoot\System32\wsl.exe" -d Ubuntu-22.04 --cd $PSScriptRoot -- /home/xuyue/zhongzhuang-wsl-gpu/ref_document/fifty_mujoco/.venv/bin/python -u train_seated_7h.py
    $code = $LASTEXITCODE
} finally {
    if ($hold -ne 0) { [void][WheellegSevenHourPower]::SetThreadExecutionState([uint32]2147483648) }
}
exit $code
