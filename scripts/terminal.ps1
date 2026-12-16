# Opt-in Docker observer. Compatible with Windows PowerShell 5.1 and PowerShell 7.
[CmdletBinding()]
param(
    [Parameter(Position=0)][ValidateSet('check','demo','run')][string]$Action = 'run',
    [string]$Image = 'fraud-pipeline-serving:a22',
    [string]$InputFile = 'data/stream_sessions.csv',
    [string]$ModelDir = 'artifacts/releases/ua-major-i00-v1',
    [string]$OutputRoot = 'outputs',
    [Nullable[int]]$ExpectedRecordCount,
    [Nullable[double]]$ReplayRate,
    [int]$QueueCapacity = 64,
    [switch]$Plain
)
$ErrorActionPreference = 'Stop'
$repoPath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$modelPath = (Resolve-Path -LiteralPath $ModelDir).Path
$outputPath = [IO.Path]::GetFullPath($OutputRoot)
if ($outputPath.TrimEnd('\','/') -eq $modelPath.TrimEnd('\','/') -or
    $outputPath.StartsWith($modelPath.TrimEnd('\','/') + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Output root must not be inside the model directory.'
}
New-Item -ItemType Directory -Force -Path $outputPath | Out-Null
$containerName = 'fraud-terminal-' + [Guid]::NewGuid().ToString('N').Substring(0,12)
$dockerArgs = @('run','--rm','--init','--platform','linux/amd64','--cpus=1','--name',$containerName)
if (-not $Plain -and -not [Console]::IsOutputRedirected -and -not [Console]::IsInputRedirected) {
    $dockerArgs += @('-it','-e','TERM=xterm-256color')
}
$dockerArgs += @('--mount',"type=bind,source=$repoPath,target=/code,readonly",
    '--mount',"type=bind,source=$modelPath,target=/models,readonly",
    '--mount',"type=bind,source=$outputPath,target=/outputs",'-e','PYTHONPATH=/code/src:/code',
    '-e',"TERMINAL_HOST_OUTPUT_ROOT=$outputPath",'-e','NO_COLOR')
if ($Action -eq 'run') {
    $inputPath = (Resolve-Path -LiteralPath $InputFile).Path
    $inputName = Split-Path -Leaf $inputPath
    $dockerArgs += @('--mount',"type=bind,source=$inputPath,target=/input/$inputName,readonly")
}
$dockerArgs += @($Image,'python','-m','fraud_pipeline.terminal',$Action,'--model-dir','/models','--output-root','/outputs')
if ($Action -eq 'run') { $dockerArgs += @('--input',"/input/$inputName",'--queue-capacity',[string]$QueueCapacity) }
if ($null -ne $ExpectedRecordCount) { $dockerArgs += @('--expected-record-count',[string]$ExpectedRecordCount) }
if ($null -ne $ReplayRate) { $dockerArgs += @('--replay-rate',([double]$ReplayRate).ToString([Globalization.CultureInfo]::InvariantCulture)) }
if ($Plain) { $dockerArgs += @('--display','plain') }
$runExit = 130
try {
    & docker @dockerArgs
    $runExit = $LASTEXITCODE
} catch [System.Management.Automation.PipelineStoppedException] {
    $runExit = 130
} catch {
    $runExit = 1
    [Console]::Error.WriteLine($_.Exception.Message)
} finally {
    # If the host cancels docker attach, stop only this invocation's container.
    $running = & docker ps -q --filter "name=^/$containerName$"
    if ($running) { & docker stop --time 35 $containerName | Out-Null }
    # A cancelled PowerShell pipeline can skip statements after finally.
    # Return the original Docker status (or interruption default) from cleanup.
    exit $runExit
}
