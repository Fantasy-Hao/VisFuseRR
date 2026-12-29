<#
.SYNOPSIS
Downloads the research server's results or output artifacts into this checkout.
.EXAMPLE
.\sync.ps1
.EXAMPLE
.\sync.ps1 -Folder results/retriever/docscope/test-unseen
.EXAMPLE
.\sync.ps1 -Folder output/reranker/prepared
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateNotNullOrEmpty()]
    [string]$Folder = 'results'
)

$sshUser = 'root'
$sshHostName = 'connect.westb.seetacloud.com'
$sshPort = 49471
$sshKeyPath = ''

$ErrorActionPreference = 'Stop'
$remoteResults = '/root/autodl-fs/VisFuseRR/results'
$remoteOutput = '/root/autodl-fs/VisFuseRR/output'
$normalizedFolder = $Folder.Replace('\', '/').TrimEnd('/')
$segments = $normalizedFolder.Split('/')

foreach ($segment in $segments) {
    if ($segment -notmatch '\A[\p{L}\p{M}\p{N}_. -]+\z' -or $segment.EndsWith('.') -or $segment.EndsWith(' ')) {
        throw "Specify 'results', 'output' or a relative subfolder, for example 'retriever/docscope/test-unseen'."
    }
}

$folderRoot = 'results'
$relativeFolder = $normalizedFolder
if ($segments[0] -ceq 'output') {
    $folderRoot = 'output'
    $relativeFolder = ($segments | Select-Object -Skip 1) -join '/'
} elseif ($segments[0] -ceq 'results') {
    $relativeFolder = ($segments | Select-Object -Skip 1) -join '/'
}

$remoteRoot = if ($folderRoot -ceq 'output') { $remoteOutput } else { $remoteResults }
$localRoot = Join-Path $PSScriptRoot $folderRoot
if ([string]::IsNullOrEmpty($relativeFolder)) {
    $remoteFolder = $remoteRoot
    $localFolder = $localRoot
} else {
    $remoteFolder = "$remoteRoot/$relativeFolder"
    $localFolder = Join-Path $localRoot ($relativeFolder.Replace('/', '\'))
}

$destinationParent = Split-Path -LiteralPath $localFolder
if (-not (Test-Path -LiteralPath $destinationParent -PathType Container)) {
    New-Item -ItemType Directory -Path $destinationParent -Force | Out-Null
}

$remoteTarget = "${sshUser}@${sshHostName}:$remoteFolder"
Write-Host "Downloading $remoteTarget -> $localFolder"
Push-Location -LiteralPath $destinationParent
try {
    $scpArgs = @('-pr', '-P', $sshPort, '-o', "User=$sshUser", '-o', "HostName=$sshHostName")
    if ($sshKeyPath) {
        $scpArgs += @('-i', $sshKeyPath)
    }
    $scpArgs += @($remoteTarget, '.')
    & scp @scpArgs
    if ($LASTEXITCODE -ne 0) {
        throw "scp failed with exit code $LASTEXITCODE."
    }
} finally {
    Pop-Location
}
