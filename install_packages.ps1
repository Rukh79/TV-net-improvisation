# Quick Install Script for TVNet Dependencies
# Run this if you get "ModuleNotFoundError"

Write-Host "Installing TVNet Dependencies..." -ForegroundColor Cyan
Write-Host ""

# Get script directory
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$reqFile = Join-Path $ScriptDir "TVNet_code\requirements.txt"

# Check if we're in a virtual environment
$inVenv = $env:VIRTUAL_ENV -ne $null
if (-not $inVenv)
{
    Write-Host "WARNING: Not in a virtual environment!" -ForegroundColor Yellow
    Write-Host "It's recommended to use a virtual environment." -ForegroundColor Yellow
    Write-Host ""
    $response = Read-Host "Continue anyway? (y/n)"
    if ($response -ne 'y')
    {
        exit 0
    }
}

# Install packages
Write-Host "Installing required packages..." -ForegroundColor Yellow
Write-Host "This may take several minutes..." -ForegroundColor Cyan
Write-Host ""

if (Test-Path $reqFile)
{
    Write-Host "Installing from requirements.txt..." -ForegroundColor Cyan
    python -m pip install -r "$reqFile"
}
else
{
    Write-Host "requirements.txt not found. Installing packages individually..." -ForegroundColor Yellow
    $packages = @(
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
        "scipy>=1.10.0",
        "tqdm>=4.65.0",
        "sktime>=0.24.0",
        "patool>=2.0.0"
    )
    
    foreach ($pkg in $packages)
    {
        Write-Host "  Installing $pkg..." -ForegroundColor Gray
        python -m pip install $pkg
    }
}

Write-Host ""
Write-Host "============================================" -ForegroundColor Green
Write-Host "  Installation Complete!" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Green
Write-Host ""
Write-Host "You can now run the model with:" -ForegroundColor Cyan
Write-Host "  cd TVNet_code" -ForegroundColor White
Write-Host "  python run.py [parameters]" -ForegroundColor White
