$ErrorActionPreference = 'Stop'
$wsl = "$env:SystemRoot\System32\wsl.exe"
$python = '/home/xuyue/zhongzhuang-wsl-gpu/ref_document/fifty_mujoco/.venv/bin/python'
$job = '/home/xuyue/zhongzhuang-wsl-gpu/runs/transfer_long_20261123'
Add-Type -Namespace 'LocalTraining' -Name 'Power' -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
try {
    [void][LocalTraining.Power]::SetThreadExecutionState([uint32]2147483649)
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        & $wsl -d Ubuntu-22.04 --cd "$PSScriptRoot" -- $python -u manage_transfer_long.py run --recipe "$job/promotion.json" --seconds 25200 --envs 5096
        if ($LASTEXITCODE -eq 0) { exit 0 }
        $raw = & $wsl -d Ubuntu-22.04 -- cat "$job/long/controller.json"
        if (-not $raw) { exit 1 }
        $state = ($raw -join [Environment]::NewLine) | ConvertFrom-Json
        if ($state.state -eq 'error') { exit 1 }
        Start-Sleep -Seconds 10
    }
    exit 1
}
finally {
    [void][LocalTraining.Power]::SetThreadExecutionState([uint32]2147483648)
}
