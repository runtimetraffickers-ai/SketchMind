# Run from SketchMind with .\web\prepare-models.ps1
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$source = Join-Path $project 'public\models'
$destination = Join-Path $PSScriptRoot 'models'
$files = @('classifier.onnx','encoder.onnx','decoder.onnx','classifier.json','generator.json')
foreach ($name in $files) {
    $path = Join-Path $source $name
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Missing $path. Export the classifier and generator in SketchMind first."
    }
}
New-Item -ItemType Directory -Path $destination -Force | Out-Null
foreach ($name in $files) {
    Copy-Item -LiteralPath (Join-Path $source $name) -Destination $destination -Force
}
Write-Host "Copied the five SketchMind model files to $destination"
