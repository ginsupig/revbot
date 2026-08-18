# Schedule Revbot paper trading to launch at market open
# Run this script with admin privileges

$taskName = "Revbot-Paper"
$taskDescription = "Revbot mean-reversion paper trading (validation mode)"
$scriptPath = "C:\3rev\run_paper.py"
$pythonPath = "C:\3rev\.venv\Scripts\python.exe"

# Time to launch: 9:30 AM ET (8:30 AM CT) on weekdays
$launchTime = "08:30"
$daysOfWeek = "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"

Write-Host "Scheduling Revbot paper trading..."
Write-Host "Task: $taskName"
Write-Host "Launch time: $launchTime CT (9:30 AM ET)"
Write-Host "Days: Mon-Fri"
Write-Host ""

# Remove existing task if present
try {
    $existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($existing) {
        Write-Host "[*] Removing existing task..."
        Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
    }
} catch { }

# Create trigger (daily at 8:30 AM CT, weekdays only)
$trigger = New-ScheduledTaskTrigger -At $launchTime -Daily
$trigger.DaysOfWeek = $daysOfWeek

# Create action
$action = New-ScheduledTaskAction `
    -Execute $pythonPath `
    -Argument $scriptPath `
    -WorkingDirectory "C:\3rev"

# Create settings
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -RunOnlyIfNetworkAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Hours 16)  # 16-hour timeout for daemon

# Register task
Write-Host "[+] Creating scheduled task..."
Register-ScheduledTask `
    -TaskName $taskName `
    -Trigger $trigger `
    -Action $action `
    -Settings $settings `
    -Description $taskDescription `
    -Force | Out-Null

Write-Host "[✓] Task scheduled successfully"
Write-Host ""
Write-Host "Task details:"
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName, State, LastRunTime, NextRunTime

Write-Host ""
Write-Host "Launch command (manual start):"
Write-Host "  $pythonPath $scriptPath"
Write-Host ""
Write-Host "Stop command:"
Write-Host "  taskkill /IM python.exe /FI `"WINDOWTITLE eq Revbot*`" /F"
