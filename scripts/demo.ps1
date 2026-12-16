# One Docker session for the menu, replay and evidence navigation. PS 5.1 / 7.
[CmdletBinding()]
param(
    [Parameter(Position=0)][ValidateSet('menu','monitoring','synthetic','explain','inspect')][string]$Action='menu',
    [Parameter(Position=1)][string]$Records='representative',
    [switch]$Plain, [switch]$Ascii, [switch]$NoInteract, [switch]$Synthetic,
    [Nullable[double]]$ReplayRate
)
$ErrorActionPreference='Stop'
$repoPath=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
function LocalPath([string]$Value) {
    if ([IO.Path]::IsPathRooted($Value)) { return [IO.Path]::GetFullPath($Value) }
    return [IO.Path]::GetFullPath((Join-Path $repoPath $Value))
}
$cfg=@{ image='fraud-pipeline-serving:a24'; model_dir='artifacts/releases/ua-major-i00-v1'; input_file='data/stream_sessions.csv'; output_root='outputs'; profile_dir=''; profile_manifest_sha256=''; reference_id='' }
$localConfig=Join-Path $repoPath '.demo.local.json'
if (Test-Path -LiteralPath $localConfig) {
    $settings=Get-Content -Raw -LiteralPath $localConfig | ConvertFrom-Json
    foreach ($entry in $settings.PSObject.Properties) {
        if (-not $cfg.ContainsKey($entry.Name) -or $entry.Value -isnot [string]) { throw "Invalid local demo setting: $($entry.Name)" }
        $cfg[$entry.Name]=$entry.Value
    }
}
$containerName='fraud-demo-'+[Guid]::NewGuid().ToString('N').Substring(0,12)
$runExit=130
try {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { throw 'Docker is missing. Install/start Docker Desktop with Linux containers.' }
    $engine=& docker info --format '{{.OSType}}/{{.Architecture}}' 2>$null
    if ($LASTEXITCODE -ne 0 -or $engine -ne 'linux/x86_64') { throw 'Start Docker Desktop with its Linux x86-64 engine, then retry demo.' }
    $savedPreference=$ErrorActionPreference
    $ErrorActionPreference='Continue'
    & docker image inspect $cfg.image *> $null
    $imageStatus=$LASTEXITCODE
    $ErrorActionPreference=$savedPreference
    if ($imageStatus -ne 0) {
        Write-Host 'Preparing the pinned serving image (first use only)...'
        & docker build --platform linux/amd64 --target serving -t $cfg.image $repoPath
        if ($LASTEXITCODE -ne 0) { throw 'Serving image build failed. Resolve the Docker error above and retry.' }
    }
    $kind=& docker image inspect --format '{{.Os}}/{{.Architecture}}' $cfg.image
    if ($LASTEXITCODE -ne 0 -or $kind -ne 'linux/amd64') { throw 'Demo image must be Linux/amd64. Rebuild the serving target.' }
    $modelPath=LocalPath $cfg.model_dir
    foreach ($name in @('model.joblib','manifest.json','feature_schema.json')) {
        if (-not (Test-Path -LiteralPath (Join-Path $modelPath $name) -PathType Leaf)) { throw "Required model artifact is missing: $name" }
    }
    $outputPath=LocalPath $cfg.output_root
    $inputPath=LocalPath $cfg.input_file
    $sep=[IO.Path]::DirectorySeparatorChar
    if ($outputPath -eq $modelPath -or $outputPath.StartsWith($modelPath.TrimEnd('\','/')+$sep,[StringComparison]::OrdinalIgnoreCase) -or
        $modelPath.StartsWith($outputPath.TrimEnd('\','/')+$sep,[StringComparison]::OrdinalIgnoreCase) -or
        $outputPath -eq $inputPath -or $inputPath.StartsWith($outputPath.TrimEnd('\','/')+$sep,[StringComparison]::OrdinalIgnoreCase)) {
        throw 'Output root overlaps protected model/input paths. Choose a separate output directory.'
    }
    New-Item -ItemType Directory -Force -Path $outputPath | Out-Null
    $dockerArgs=@('run','--rm','--init','--platform','linux/amd64','--cpus=1','--name',$containerName)
    if (-not [Console]::IsOutputRedirected -and -not [Console]::IsInputRedirected) {
        $dockerArgs+=@('-it','-e','TERM=xterm-256color','-e',"COLUMNS=$([Console]::WindowWidth)",'-e',"LINES=$([Console]::WindowHeight)")
    }
    $dockerArgs+=@('--mount',"type=bind,source=$repoPath,target=/code,readonly",
        '--mount',"type=bind,source=$modelPath,target=/models,readonly",
        '--mount',"type=bind,source=$outputPath,target=/outputs",'-e','PYTHONPATH=/code/src:/code','-e','NO_COLOR')
    if (Test-Path -LiteralPath $inputPath -PathType Leaf) { $dockerArgs+=@('--mount',"type=bind,source=$inputPath,target=/input/stream.csv,readonly") }
    $moduleArgs=@($Action,$Records,'--model-dir','/models','--output-root','/outputs')
    if ($cfg.profile_dir -and $Action -in @('menu','monitoring')) {
        $profilePath=LocalPath $cfg.profile_dir
        $profileReady=(Test-Path -LiteralPath $profilePath -PathType Container) -and $cfg.profile_manifest_sha256 -match '^[a-f0-9]{64}$' -and $cfg.reference_id -match '^[a-f0-9]{64}$'
        if (-not $profileReady -and $Action -eq 'monitoring') { throw 'Private profile directory or trusted pins are invalid. Correct .demo.local.json; see docs/demo.md.' }
        if ($profileReady) {
            $dockerArgs+=@('--mount',"type=bind,source=$profilePath,target=/reference,readonly")
            $moduleArgs+=@('--profile-dir','/reference','--profile-manifest-sha256',$cfg.profile_manifest_sha256,'--reference-id',$cfg.reference_id)
        }
    }
    if ($Plain) { $moduleArgs+='--plain' }
    if ($Ascii) { $moduleArgs+='--ascii' }
    if ($NoInteract) { $moduleArgs+='--no-interact' }
    if ($Synthetic) { $moduleArgs+='--synthetic' }
    if ($null -ne $ReplayRate) { $moduleArgs+=@('--replay-rate',([double]$ReplayRate).ToString([Globalization.CultureInfo]::InvariantCulture)) }
    $dockerArgs+=@($cfg.image,'python','-m','fraud_pipeline.presentation')+$moduleArgs
    & docker @dockerArgs
    $runExit=$LASTEXITCODE
} catch [System.Management.Automation.PipelineStoppedException] {
    $runExit=130
} catch {
    $runExit=2
    [Console]::Error.WriteLine('Demo: '+$_.Exception.Message)
} finally {
    if (Get-Command docker -ErrorAction SilentlyContinue) {
        $running=& docker ps -q --filter "name=^/$containerName$" 2>$null
        if ($running) { & docker stop --time 35 $containerName | Out-Null }
    }
    exit $runExit
}
