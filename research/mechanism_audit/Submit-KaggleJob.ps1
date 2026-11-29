param([Parameter(Mandatory=$true)][string]$CodePath, [string]$Tag='research', [int]$TimeoutSeconds=180)
$ErrorActionPreference = 'Stop'
$queueRoot = 'D:\training free\.colab_bridge'
$jobId = 'kaggle_' + ($Tag -replace '[^a-zA-Z0-9_-]','_') + '_' + [guid]::NewGuid().ToString('N').Substring(0,12)
$source = [IO.File]::ReadAllText((Resolve-Path -LiteralPath $CodePath).Path)
$guard = "from pathlib import Path`nassert Path('/kaggle/working').is_dir(), 'Kaggle runtime required'`n"
$job = @{id=$jobId; notebook_path='training-free.ipynb'; timeout_seconds=$TimeoutSeconds; code=$guard+$source}
$temporary = Join-Path $queueRoot ('jobs\' + $jobId + '.tmp')
[IO.File]::WriteAllText($temporary,($job | ConvertTo-Json -Depth 8),[Text.UTF8Encoding]::new($false))
Move-Item -LiteralPath $temporary -Destination ([IO.Path]::ChangeExtension($temporary,'.json'))
Write-Output $jobId
