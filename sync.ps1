<#
.SYNOPSIS
Downloads the research server's results into this checkout.
.EXAMPLE
.\sync.ps1
.EXAMPLE
.\sync.ps1 -Folder results/retriever/docscope/test
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateNotNullOrEmpty()]
    [string]$Folder = 'results'
)

$ErrorActionPreference = 'Stop'
$remoteResults = '/root/autodl-fs/VisFuseRR/results'
$localResults = Join-Path $PSScriptRoot 'results'
$normalizedFolder = $Folder.Replace('\', '/').TrimEnd('/')
$segments = $normalizedFolder.Split('/')

foreach ($segment in $segments) {
    if ($segment -notmatch '\A[\p{L}\p{M}\p{N}_. -]+\z' -or $segment.EndsWith('.') -or $segment.EndsWith(' ')) {
        throw "Specify 'results' or a relative subfolder, for example 'retriever/docscope/test'."
    }
}

if ($normalizedFolder -ceq 'results') {
    $remoteFolder = $remoteResults
    $localFolder = $localResults
} else {
    $relativeFolder = $normalizedFolder -creplace '\Aresults/', ''
    $remoteFolder = "$remoteResults/$relativeFolder"
    $localFolder = Join-Path $localResults ($relativeFolder.Replace('/', '\'))
}

$destinationParent = Split-Path -LiteralPath $localFolder
if (-not (Test-Path -LiteralPath $destinationParent -PathType Container)) {
    New-Item -ItemType Directory -Path $destinationParent -Force | Out-Null
}

Write-Host "Downloading research:$remoteFolder -> $localFolder"
Push-Location -LiteralPath $destinationParent
try {
    & scp -pr -P 56770 -o 'HostName=connect.westc.seetacloud.com' "root@research:$remoteFolder" .
    if ($LASTEXITCODE -ne 0) {
        throw "scp failed with exit code $LASTEXITCODE."
    }
} finally {
    Pop-Location
}
