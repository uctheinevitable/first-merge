# Run once from PowerShell 7 on Windows. Only static assets are fetched.
$ErrorActionPreference = 'Stop'
$static = Join-Path $PSScriptRoot '..\web\static'
$fonts = Join-Path $static 'fonts'
$vendor = Join-Path $static 'vendor'
New-Item -ItemType Directory -Force -Path $fonts,$vendor | Out-Null

function Save-FirstMergeAsset([string]$Url, [string]$Destination) {
    if (!(Test-Path -LiteralPath $Destination -PathType Leaf)) {
        Invoke-WebRequest -Uri $Url -OutFile "$Destination.part"
        Move-Item -LiteralPath "$Destination.part" -Destination $Destination
    }
}

$pin = Join-Path $fonts 'revision.txt'
if (!(Test-Path $pin)) {
    $revision = (Invoke-RestMethod 'https://api.github.com/repos/google/fonts/commits/main').sha
    if ($revision -notmatch '^[0-9a-f]{40}$') { throw 'Invalid font revision' }
    Set-Content -Path $pin -Value $revision
}
$revision = Get-Content $pin
if ($revision -notmatch '^[0-9a-f]{40}$') { throw 'Invalid font revision' }
$source = "https://raw.githubusercontent.com/google/fonts/$revision/ofl"
Save-FirstMergeAsset "$source/ibmplexsans/IBMPlexSans%5Bwdth,wght%5D.ttf" "$fonts\plex.ttf"
Save-FirstMergeAsset "$source/jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf" "$fonts\mono.ttf"
Save-FirstMergeAsset "$source/ibmplexsans/OFL.txt" "$fonts\plex-OFL.txt"
Save-FirstMergeAsset "$source/jetbrainsmono/OFL.txt" "$fonts\mono-OFL.txt"
$htmx = 'https://raw.githubusercontent.com/bigskysoftware/htmx/v2.0.4'
Save-FirstMergeAsset "$htmx/dist/htmx.min.js" "$vendor\htmx-2.0.4.min.js"
Save-FirstMergeAsset "$htmx/LICENSE" "$vendor\htmx-LICENSE.txt"

Add-Type -AssemblyName System.Drawing
$bitmap = [System.Drawing.Bitmap]::new(1200,630)
$canvas = [System.Drawing.Graphics]::FromImage($bitmap)
$accent = [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml('#71d9e1'))
$pen = [System.Drawing.Pen]::new($accent, 5)
$title = [System.Drawing.Font]::new('Segoe UI', 68, [System.Drawing.FontStyle]::Bold)
$label = [System.Drawing.Font]::new('Segoe UI', 26)
try {
    $canvas.Clear([System.Drawing.ColorTranslator]::FromHtml('#091b1d'))
    $canvas.SmoothingMode = 'AntiAlias'
    $canvas.TextRenderingHint = 'AntiAliasGridFit'
    $canvas.DrawString('FirstMerge', $title, [System.Drawing.Brushes]::White, 84, 130)
    $canvas.DrawString('Follow an issue from code to tests.', $label, $accent, 94, 266)
    $canvas.DrawLine($pen, 114, 420, 1000, 420)
    foreach ($point in @(114, 550, 1000)) {
        $canvas.FillEllipse($accent, ($point - 14), 406, 28, 28)
    }
    $canvas.DrawString('Issue', $label, $accent, 94, 452)
    $canvas.DrawString('Code', $label, $accent, 528, 452)
    $canvas.DrawString('Tests', $label, $accent, 975, 452)
    $bitmap.Save((Join-Path $static 'preview.png'), [System.Drawing.Imaging.ImageFormat]::Png)
} finally {
    $canvas.Dispose()
    $bitmap.Dispose()
    $pen.Dispose()
    $accent.Dispose()
    $title.Dispose()
    $label.Dispose()
}
Write-Output 'FirstMerge UI assets ready.'
