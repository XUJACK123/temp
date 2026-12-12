$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
Add-Type -TypeDefinition 'using System.Runtime.InteropServices; public static class WheellegPower { [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags); }'
$hold = [WheellegPower]::SetThreadExecutionState([uint32]2147483649)
try {
    & 'C:\Windows\System32\wsl.exe' -e bash run_handoff_local_6h.sh
    $result = $LASTEXITCODE
} finally {
    if ($hold -ne 0) {
        [void][WheellegPower]::SetThreadExecutionState([uint32]2147483648)
    }
}
exit $result
