param([Parameter(Mandatory=$true)][string]$JobId)
$resultFile = Join-Path 'D:\training free\.colab_bridge\results' ($JobId+'.json')
if (!(Test-Path -LiteralPath $resultFile)) { Write-Output 'PENDING'; exit 0 }
$record = Get-Content -LiteralPath $resultFile -Raw | ConvertFrom-Json
$record | Select-Object id,status,error,timing,truncated | ConvertTo-Json -Depth 6
$record.outputs.items | ForEach-Object { if ($_.encoding -eq 'utf8') { $_.data } }
