<#
Packs the study-2 results kept outside Kaggle (one folder per session,
Hasil_kaggle_new\<session>\results_s2\AML-Small-<LI|HI>-MEGA-PNA-<config>-gpu0\<seed>\...)
into one zip for `thesis/analysis.py --study 2`. Upload the zip to Kaggle as a
private dataset and run Analisis_Studi2_Kaggle.ipynb with it as Input.

  powershell -ExecutionPolicy Bypass -File thesis\pack_results_s2.ps1 `
      -Root "C:\...\project_aml\Hasil_kaggle_new" -Out "C:\...\project_aml\hasil_s2_bundle.zip" `
      [-MetaFile "C:\...\meta_Small-LI.csv.gz"] [-MetaFileHI "C:\...\meta_Small-HI.csv.gz"] [-NoVal]

Zip layout (same as thesis/pack_results.ps1):
  bundle_manifest.csv                     one line per packed run
  runs/<session>/<run folder>/<seed>/     run_summary.json, val/stats.json, scores_test.npz,
                                          scores_val.npz (left out with -NoVal)
  meta/meta_Small-LI.csv.gz               (thesis/metadata.py; same daily split as study 1)
  meta/meta_Small-HI.csv.gz               (only when HI runs are packed; added 2026-12-14)

Scores are packed only for the runs analysis.py treats as valid (orig, prep and the
pilot orig-b2048, which is orig seed 1). The batch-8192 pilot and prept2v keep only
run_summary.json and val/stats.json. A run found in several session folders
(earlier sessions carried over as Input) is packed once. The first copy in path order wins,
which keeps the first completed run of a seed (rule of 2026-12-12: the HI seed-2 rerun in
results_s2_hismall3 loses to results_s2_hismall2).
#>
param(
    [Parameter(Mandatory = $true)][string]$Root,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$MetaFile = "",
    [string]$MetaFileHI = "",
    [switch]$NoVal
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

$runRe = '^AML-Small-(HI|LI)-MEGA-PNA-(orig|prep|orig-b2048|orig-b8192|prept2v)-gpu\d+$'
$validCfg = @('orig', 'prep', 'orig-b2048')
$summaries = Get-ChildItem -Path $Root -Recurse -Filter 'run_summary.json' |
    Where-Object { $_.Directory.Parent.Name -match $runRe -and $_.Directory.Parent.Parent.Name -eq 'results_s2' } |
    Sort-Object FullName

if (-not $MetaFile) {
    $projectDir = Split-Path -Parent ((Resolve-Path -LiteralPath $Root).Path)
    $hit = Get-ChildItem -Path $projectDir -Recurse -Filter 'meta_Small-LI.csv.gz' -ErrorAction SilentlyContinue |
        Sort-Object FullName | Select-Object -First 1
    if (-not $hit) { throw "meta_Small-LI.csv.gz not found under $projectDir (pass -MetaFile)" }
    $MetaFile = $hit.FullName
}
if (-not (Test-Path -LiteralPath $MetaFile)) { throw "$MetaFile not found" }
"metadata: $MetaFile"
$hasHI = [bool]($summaries | Where-Object { $_.Directory.Parent.Name -like "AML-Small-HI-*" })
if ($hasHI -and -not $MetaFileHI) {
    $hit = Get-ChildItem -Path (Split-Path -Parent $MetaFile) -Filter "meta_Small-HI.csv.gz" -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $hit) {
        $projectDir = Split-Path -Parent ((Resolve-Path -LiteralPath $Root).Path)
        $hit = Get-ChildItem -Path $projectDir -Recurse -Filter "meta_Small-HI.csv.gz" -ErrorAction SilentlyContinue |
            Sort-Object FullName | Select-Object -First 1
    }
    if (-not $hit) { throw "HI runs found but meta_Small-HI.csv.gz not found (pass -MetaFileHI)" }
    $MetaFileHI = $hit.FullName
}
if ($hasHI) {
    if (-not (Test-Path -LiteralPath $MetaFileHI)) { throw "$MetaFileHI not found" }
    "metadata HI: $MetaFileHI"
}

if (Test-Path -LiteralPath $Out) { Remove-Item -LiteralPath $Out }
$zip = [System.IO.Compression.ZipFile]::Open($Out, 'Create')
$store = [System.IO.Compression.CompressionLevel]::NoCompression   # npz / gz are compressed already
$deflate = [System.IO.Compression.CompressionLevel]::Optimal
$seen = @{}
$manifest = New-Object System.Collections.Generic.List[string]
$manifest.Add('session,run,seed,valid,scores')
$nValid = 0; $nOther = 0
try {
    foreach ($s in $summaries) {
        $seedDir = $s.Directory
        $runDir = $seedDir.Parent
        $session = $runDir.Parent.Parent.Name
        [void]($runDir.Name -match $runRe)
        $cfg = $Matches[2]
        $key = "$($runDir.Name)/$($seedDir.Name)"
        if ($seen.ContainsKey($key)) { continue }
        $seen[$key] = $true
        $valid = $validCfg -contains $cfg

        $prefix = "runs/$session/$($runDir.Name)/$($seedDir.Name)"
        [void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $s.FullName, "$prefix/run_summary.json", $deflate)
        $stats = Join-Path $seedDir.FullName 'val\stats.json'
        if (Test-Path -LiteralPath $stats) {
            [void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $stats, "$prefix/val/stats.json", $deflate)
        }
        $scores = 'no'
        if ($valid) {
            $files = @('scores_test.npz')
            if (-not $NoVal) { $files += 'scores_val.npz' }
            foreach ($name in $files) {
                $path = Join-Path $seedDir.FullName $name
                if (Test-Path -LiteralPath $path) {
                    [void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $path, "$prefix/$name", $store)
                    $scores = 'yes'
                } else {
                    Write-Warning "$prefix has no $name"
                }
            }
            $nValid++
        } else {
            $nOther++
        }
        $manifest.Add("$session,$($runDir.Name),$($seedDir.Name),$valid,$scores")
    }
    [void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $MetaFile, 'meta/meta_Small-LI.csv.gz', $store)
    if ($hasHI) {
        [void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $MetaFileHI, "meta/meta_Small-HI.csv.gz", $store)
    }
    $entry = $zip.CreateEntry('bundle_manifest.csv')
    $w = New-Object System.IO.StreamWriter($entry.Open(), (New-Object System.Text.UTF8Encoding($false)))
    try { foreach ($line in $manifest) { $w.WriteLine($line) } } finally { $w.Dispose() }
} finally {
    $zip.Dispose()
}
$size = (Get-Item -LiteralPath $Out).Length / 1MB
"valid runs: $nValid | pilot/eksplorasi runs (summary only): $nOther | zip: {0:N0} MB -> $Out" -f $size
