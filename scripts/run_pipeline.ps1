[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$FramesDir,
    [string]$Homography,
    [string]$Pitch,
    [string]$Model = 'yolov8s.pt',
    [string]$ReportTitle = 'goalX Match Report',
    [string]$OutputDir = 'outputs/windows',
    [int]$BallClass = 32,
    [switch]$SkipDetection
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $ProjectRoot
$LogDir = Join-Path $ProjectRoot 'logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogPath = Join-Path $LogDir ("pipeline-{0}.log" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
Start-Transcript -Path $LogPath | Out-Null

try {
    $Python = Join-Path $ProjectRoot '.venv312\Scripts\python.exe'
    if (-not (Test-Path $Python)) { $Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe' }
    if (-not (Test-Path $Python)) { throw "Project environment is missing: $Python. Run scripts/setup_windows.ps1 first." }

    function Assert-Output([string]$Path) {
        if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Expected pipeline output was not created: $Path" }
        if ((Get-Item -LiteralPath $Path).Length -eq 0) { throw "Expected pipeline output is empty: $Path" }
    }

    $FramesDir = (Resolve-Path $FramesDir).Path
    & $Python -m goalx.dataset $FramesDir
    if ($LASTEXITCODE -ne 0) { throw "Frame sequence validation failed with exit code $LASTEXITCODE" }
    $Frames = @(Get-ChildItem -LiteralPath $FramesDir -File -Filter '*.jpg' | Sort-Object Name)
    if ($Frames.Count -eq 0) { throw "No .jpg frame images found in $FramesDir" }
    if ($Frames.Count -lt 2) { throw "At least two frames are required; found $($Frames.Count)." }
    $BadNames = @($Frames | Where-Object { $_.BaseName -notmatch '^\d+$' })
    if ($BadNames.Count -gt 0) { throw "Frame filenames must be numeric (for example 000001.jpg); found $($BadNames[0].Name)." }
    $EmptyFrames = @($Frames | Where-Object Length -eq 0)
    if ($EmptyFrames.Count -gt 0) { throw "Frame file is empty: $($EmptyFrames[0].FullName)" }
    New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
    $OutputDir = (Resolve-Path $OutputDir).Path

    if (-not $SkipDetection) {
        if ($Model -eq 'yolov8s.pt' -and -not (Test-Path $Model)) {
            Write-Host 'Ultralytics will fetch its official pretrained yolov8s.pt checkpoint if it is not cached.'
        } elseif (Test-Path -LiteralPath $Model -PathType Leaf) {
            $Model = (Resolve-Path $Model).Path
        } else {
            throw "Model checkpoint not found: $Model"
        }
        Write-Host "[detection] Model: $Model; ball class: $BallClass"
        & $Python -m goalx.ps1_cv.detect_ball --seq $FramesDir --out-csv (Join-Path $OutputDir 'detections.csv') --model $Model --ball-class $BallClass
        if ($LASTEXITCODE -ne 0) { throw "Detection failed with exit code $LASTEXITCODE" }
        Assert-Output (Join-Path $OutputDir 'detections.csv')
    } else {
        Write-Host '[detection] Skipped by request; using existing detections.csv.'
    }

    $Detections = Join-Path $OutputDir 'detections.csv'
    if (-not (Test-Path $Detections)) { throw "Detection input missing: $Detections" }
    Write-Host '[tracking] ByteTrack'
    & $Python -m goalx.ps1_cv.track_players --detections $Detections --out (Join-Path $OutputDir 'tracked.csv') --sample-img $Frames[0].FullName
    if ($LASTEXITCODE -ne 0) { throw "Tracking failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'tracked.csv')

    if (-not $Homography -or -not $Pitch) {
        throw 'Detection and tracking finished, but coordinate projection needs a manually selected homography .npz and pitch image. Supply -Homography and -Pitch to continue.'
    }
    $Homography = (Resolve-Path $Homography).Path
    $Pitch = (Resolve-Path $Pitch).Path

    Write-Host '[projection] Homography and camera motion'
    & $Python -m goalx.ps1_cv.project_tracks --tracks (Join-Path $OutputDir 'tracked.csv') --homography $Homography --pitch $Pitch --frames-dir $FramesDir --out-dir (Join-Path $OutputDir 'projected')
    if ($LASTEXITCODE -ne 0) { throw "Projection failed with exit code $LASTEXITCODE" }

    $Projected = Join-Path $OutputDir 'projected\projected_tracks.csv'
    Assert-Output $Projected
    Write-Host '[smoothing] Trajectories'
    & $Python -m goalx.ps1_cv.smooth_tracks --tracks $Projected --out (Join-Path $OutputDir 'smoothed.csv')
    if ($LASTEXITCODE -ne 0) { throw "Smoothing failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'smoothed.csv')

    Write-Host '[analytics] Spatial metrics'
    & $Python -m goalx.ps1_cv.spatial_analytics --tracks (Join-Path $OutputDir 'smoothed.csv') --out (Join-Path $OutputDir 'spatial_analytics.csv')
    if ($LASTEXITCODE -ne 0) { throw "Spatial analytics failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'spatial_analytics.csv')

    Write-Host '[events] Extraction'
    & $Python -m goalx.ps1_cv.extract_events --tracks (Join-Path $OutputDir 'smoothed.csv') --out (Join-Path $OutputDir 'events.csv')
    if ($LASTEXITCODE -ne 0) { throw "Event extraction failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'events.csv')

    Write-Host '[teams] Classification and formations'
    & $Python -m goalx.ps2_ml.team_classifier --tracks (Join-Path $OutputDir 'tracked.csv') --frames-dir $FramesDir --projected-tracks $Projected --out (Join-Path $OutputDir 'team_labels.csv')
    if ($LASTEXITCODE -ne 0) { throw "Team classification failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'team_labels.csv')
    & $Python -m goalx.ps2_ml.formation_detector --tracks (Join-Path $OutputDir 'smoothed.csv') --teams (Join-Path $OutputDir 'team_labels.csv') --out (Join-Path $OutputDir 'formations.csv')
    if ($LASTEXITCODE -ne 0) { throw "Formation detection failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'formations.csv')

    Write-Host '[tactics] Pitch control, clutch scores, and radar charts'
    & $Python -m goalx.ps2_ml.pitch_control --tracks (Join-Path $OutputDir 'smoothed.csv') --teams (Join-Path $OutputDir 'team_labels.csv') --pitch $Pitch --out-dir (Join-Path $OutputDir 'pitch_control') --heatmap
    if ($LASTEXITCODE -ne 0) { throw "Pitch control failed with exit code $LASTEXITCODE" }
    $Control = Join-Path $OutputDir 'pitch_control\pitch_control.csv'
    Assert-Output $Control
    Assert-Output (Join-Path $OutputDir 'pitch_control\control_heatmap.csv')
    & $Python -m goalx.ps2_ml.clutch_score --events (Join-Path $OutputDir 'events.csv') --tracks (Join-Path $OutputDir 'smoothed.csv') --pitch-control $Control --teams (Join-Path $OutputDir 'team_labels.csv') --out (Join-Path $OutputDir 'clutch_scores.csv')
    if ($LASTEXITCODE -ne 0) { throw "Clutch scoring failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'clutch_scores.csv')
    & $Python -m goalx.ps2_ml.tactical_radar --tracks (Join-Path $OutputDir 'smoothed.csv') --teams (Join-Path $OutputDir 'team_labels.csv') --control $Control --clutch (Join-Path $OutputDir 'clutch_scores.csv') --out-dir (Join-Path $OutputDir 'radar')
    if ($LASTEXITCODE -ne 0) { throw "Tactical radar generation failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'radar\player_stats.csv')

    Write-Host '[ball / passes / actions] Inference'
    & $Python -m goalx.ps3_ml.ball_trajectory --ball (Join-Path $OutputDir 'smoothed.csv') --out-dir (Join-Path $OutputDir 'ball_trajectory')
    if ($LASTEXITCODE -ne 0) { throw "Ball trajectory processing failed with exit code $LASTEXITCODE" }
    $Ball = Join-Path $OutputDir 'ball_trajectory\interpolated_ball.csv'
    Assert-Output $Ball
    & $Python -m goalx.ps3_ml.pass_network --events (Join-Path $OutputDir 'events.csv') --tracks (Join-Path $OutputDir 'smoothed.csv') --teams (Join-Path $OutputDir 'team_labels.csv') --ball $Ball --pitch $Pitch --out-dir (Join-Path $OutputDir 'pass_network')
    if ($LASTEXITCODE -ne 0) { throw "Pass network failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'pass_network\pass_network.csv')
    & $Python -m goalx.ps3_ml.action_classifier --tracks (Join-Path $OutputDir 'smoothed.csv') --teams (Join-Path $OutputDir 'team_labels.csv') --ball $Ball --events (Join-Path $OutputDir 'events.csv') --out-dir (Join-Path $OutputDir 'actions')
    if ($LASTEXITCODE -ne 0) { throw "Action classification failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'actions\actions.csv')

    Write-Host '[research / visualisation] Offside, momentum, ratings, heatmaps, videos, and report'
    & $Python -m goalx.ps4_research.offside_detector --tracks (Join-Path $OutputDir 'smoothed.csv') --teams (Join-Path $OutputDir 'team_labels.csv') --ball $Ball --passes (Join-Path $OutputDir 'pass_network\pass_network.csv') --pitch $Pitch --out-dir (Join-Path $OutputDir 'offside')
    if ($LASTEXITCODE -ne 0) { throw "Offside analysis failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'offside\offside_events.csv')
    & $Python -m goalx.ps4_research.momentum_score --tracks (Join-Path $OutputDir 'smoothed.csv') --events (Join-Path $OutputDir 'events.csv') --teams (Join-Path $OutputDir 'team_labels.csv') --out-dir (Join-Path $OutputDir 'momentum')
    if ($LASTEXITCODE -ne 0) { throw "Momentum analysis failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'momentum\momentum_timeline.csv')
    & $Python -m goalx.ps4_research.player_rating --tracks (Join-Path $OutputDir 'smoothed.csv') --teams (Join-Path $OutputDir 'team_labels.csv') --clutch (Join-Path $OutputDir 'clutch_scores.csv') --centrality (Join-Path $OutputDir 'pass_network\centrality_all.csv') --events (Join-Path $OutputDir 'events.csv') --actions (Join-Path $OutputDir 'actions\actions.csv') --analytics (Join-Path $OutputDir 'spatial_analytics.csv') --control $Control --out-dir (Join-Path $OutputDir 'player_ratings')
    if ($LASTEXITCODE -ne 0) { throw "Player rating failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'player_ratings\player_ratings.csv')
    & $Python -m goalx.velocity_heatmap --tracks (Join-Path $OutputDir 'smoothed.csv') --teams (Join-Path $OutputDir 'team_labels.csv') --pitch $Pitch --out-dir (Join-Path $OutputDir 'heatmaps')
    if ($LASTEXITCODE -ne 0) { throw "Velocity heatmap failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'heatmaps\heatmap_all_speed.png')
    & $Python -m goalx.ps1_cv.visualise_tracks --csv (Join-Path $OutputDir 'tracked.csv') --frames $FramesDir --out (Join-Path $OutputDir 'tracking_visualisation.mp4')
    if ($LASTEXITCODE -ne 0) { throw "Tracking visualisation failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'tracking_visualisation.mp4')
    & $Python -m goalx.ps2_ml.broadcast_overlay --frames-dir $FramesDir --tracks (Join-Path $OutputDir 'smoothed.csv') --teams (Join-Path $OutputDir 'team_labels.csv') --events (Join-Path $OutputDir 'events.csv') --pitch-control $Control --homography $Homography --pitch $Pitch --out (Join-Path $OutputDir 'broadcast_overlay.mp4')
    if ($LASTEXITCODE -ne 0) { throw "Broadcast overlay failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'broadcast_overlay.mp4')
    & $Python -m goalx.ps3_ml.export_report --tracks (Join-Path $OutputDir 'smoothed.csv') --events (Join-Path $OutputDir 'events.csv') --clutch (Join-Path $OutputDir 'clutch_scores.csv') --pass-net-dir (Join-Path $OutputDir 'pass_network') --actions (Join-Path $OutputDir 'actions\actions.csv') --radar-dir (Join-Path $OutputDir 'radar') --heatmaps-dir (Join-Path $OutputDir 'heatmaps') --formation (Join-Path $OutputDir 'formations.csv') --out (Join-Path $OutputDir 'match_report.html') --title $ReportTitle
    if ($LASTEXITCODE -ne 0) { throw "Report generation failed with exit code $LASTEXITCODE" }
    Assert-Output (Join-Path $OutputDir 'match_report.html')

    Write-Host '[complete] All implemented non-training stages completed.'
    Write-Host 'The xG training, temporal xG LSTM, and YOLO fine-tuning modules were not run.'
    Write-Host "Outputs: $OutputDir"
    Write-Host "Log: $LogPath"
} catch {
    Write-Error $_
    Write-Host "Pipeline failed. See log: $LogPath"
    exit 1
} finally {
    Stop-Transcript | Out-Null
}
