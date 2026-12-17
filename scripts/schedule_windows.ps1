<#
.SYNOPSIS
    Windows タスクスケジューラに WSL2 (Ubuntu) 上の PLaMo バッチ学習を登録します（スリープ自動解除対応）。

.DESCRIPTION
    指定時刻に Windows のスリープを解除し、WSL2 内の ./scripts/run_finetune.sh を自動実行します。
    既定では --if-changed（変更検知）と --log（logs/finetune_*.log へ出力）が有効です。

.EXAMPLE
    # 毎日 03:00 に実行するよう登録（PowerShell で実行）
    .\scripts\schedule_windows.ps1 -Action Install -Time "03:00" -Distro "Ubuntu" -WslRepoPath "~/localllm"

.EXAMPLE
    # 登録せずに設定内容だけ確認
    .\scripts\schedule_windows.ps1 -Action Install -Time "03:00" -DryRun

.EXAMPLE
    # 登録状態の確認 / 解除
    .\scripts\schedule_windows.ps1 -Action Status
    .\scripts\schedule_windows.ps1 -Action Uninstall
#>

[CmdletBinding()]
param(
    [ValidateSet("Install", "Uninstall", "Status")]
    [string]$Action = "Install",

    [string]$Time = "03:00",
    [string]$Distro = "Ubuntu",
    [string]$WslRepoPath = "~/localllm",
    [string]$ConfigPath = "context.yaml",
    [string]$TaskName = "PLaMoLocalFinetune",
    [switch]$AlwaysRun,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

if ($Action -eq "Install") {
    if ($Time -notmatch '^\d{1,2}:\d{2}$') {
        throw "-Time は 'HH:mm' 形式（例: '03:00'）で指定してください: $Time"
    }

    $ifChangedFlag = if ($AlwaysRun) { "" } else { " --if-changed" }
    $bashCmd = "cd $WslRepoPath && ./scripts/run_finetune.sh --config $ConfigPath --step all --log$ifChangedFlag"
    $wslArgs = "-d $Distro -- bash -lc `"$bashCmd`""

    if ($DryRun) {
        Write-Host "=== Scheduled Task Preview [DRY RUN] ==="
        Write-Host "TaskName : $TaskName"
        Write-Host "Schedule : Daily at $Time"
        Write-Host "WakeToRun: True (AC power only, MultipleInstances=IgnoreNew)"
        Write-Host "Program  : wsl.exe"
        Write-Host "Arguments: $wslArgs"
        exit 0
    }

    $trigger = New-ScheduledTaskTrigger -Daily -At $Time
    $taskAction = New-ScheduledTaskAction -Execute "wsl.exe" -Argument $wslArgs
    $settings = New-ScheduledTaskSettingsSet `
        -WakeToRun `
        -StartWhenAvailable `
        -MultipleInstances IgnoreNew `
        -DisallowHardTerminate:$false `
        -DontStopIfGoingOnBatteries:$false `
        -DisallowStartIfOnBatteries

    Register-ScheduledTask `
        -TaskName $TaskName `
        -Trigger $trigger `
        -Action $taskAction `
        -Settings $settings `
        -Description "PLaMo Local Translate batch LoRA fine-tuning on WSL2 ($Distro)" `
        -Force | Out-Null

    Write-Host "[OK] タスクスケジューラに登録しました: $TaskName (毎日 $Time / スリープ解除有効)"
    Write-Host ""
    Write-Host "スリープ解除タイマーを Windows 電源設定で確実に有効化するには、管理者 PowerShell で以下を実行してください:"
    Write-Host "  powercfg /SETACVALUEINDEX SCHEME_CURRENT SUB_SLEEP RTCWAKE 1"
    Write-Host "  powercfg /SETACTIVE SCHEME_CURRENT"
}
elseif ($Action -eq "Uninstall") {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "[OK] タスクスケジューラから削除しました: $TaskName"
}
elseif ($Action -eq "Status") {
    $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($null -eq $task) {
        Write-Host "タスクは未登録です: $TaskName"
        exit 0
    }
    $info = Get-ScheduledTaskInfo -TaskName $TaskName
    Write-Host "TaskName      : $($task.TaskName)"
    Write-Host "State         : $($task.State)"
    Write-Host "NextRunTime   : $($info.NextRunTime)"
    Write-Host "LastRunTime   : $($info.LastRunTime)"
    Write-Host "LastTaskResult: $($info.LastTaskResult)"
}
