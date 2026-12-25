param(
  [string]$Config = "",
  [string]$TaskName = "manga-server",
  [string]$Python = "",
  [string]$ProjectDir = ""
)
$ErrorActionPreference = "Stop"

if (-not $ProjectDir) {
  $ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
} else {
  $ProjectDir = (Resolve-Path $ProjectDir).Path
}
if (-not $Config) {
  $Config = Join-Path $ProjectDir "config.yaml"
} else {
  if (-not [System.IO.Path]::IsPathRooted($Config)) {
    $Config = Join-Path $ProjectDir $Config
  }
  $Config = [System.IO.Path]::GetFullPath($Config)
}

if (-not $Python) {
  if ($env:MANGA_SERVER_PYTHON) {
    $Python = $env:MANGA_SERVER_PYTHON
  }
}
if (-not $Python) {
  $candidates = @(
    (Join-Path $ProjectDir ".venv\Scripts\python.exe"),
    (Join-Path $ProjectDir "venv\Scripts\python.exe"),
    (Join-Path $env:USERPROFILE "opt\venv-ml\Scripts\python.exe"),
    (Join-Path $env:USERPROFILE ".venv\Scripts\python.exe"),
    (Join-Path $env:USERPROFILE "venv\Scripts\python.exe")
  )
  foreach ($candidate in $candidates) {
    if ($candidate -and (Test-Path $candidate)) { $Python = $candidate; break }
  }
}
if (-not $Python) {
  $cmd = Get-Command python -ErrorAction SilentlyContinue
  if ($cmd) { $Python = $cmd.Source } else { $Python = "python" }
}

$launcher = Join-Path $ProjectDir "manga-server"
if (-not (Test-Path $launcher)) {
  throw "launcher not found: $launcher"
}

# Build argument string with proper quoting for paths containing spaces
function Quote-Arg([string]$value) {
  if ($value -match '\s|\"') {
    return '"' + ($value -replace '"','\"') + '"'
  }
  return $value
}

$launcherQ = Quote-Arg $launcher
$configQ = Quote-Arg $Config
$arguments = "$launcherQ serve --config $configQ"

Write-Host "[install-task] ProjectDir : $ProjectDir"
Write-Host "[install-task] Config     : $Config"
Write-Host "[install-task] Python     : $Python"
Write-Host "[install-task] TaskName   : $TaskName"
Write-Host "[install-task] Arguments  : $arguments"
Write-Host "[install-task] WorkingDir : $ProjectDir"

$action = New-ScheduledTaskAction -Execute $Python -Argument $arguments -WorkingDirectory $ProjectDir
$trigger = New-ScheduledTaskTrigger -AtStartup
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType S4U -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable

try {
  $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
  if ($existing) {
    Write-Host "[install-task] Updating existing task $TaskName"
    Set-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings | Out-Null
  } else {
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Description "manga-server auto-start" -Force | Out-Null
  }
  Write-Host "[install-task] Registered task $TaskName"
  try {
    Start-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Write-Host "[install-task] Started task $TaskName"
  } catch {
    Write-Warning "[install-task] Failed to start task immediately: $_"
  }
} catch {
  Write-Error "[install-task] Failed to register task: $_"
  throw
}
