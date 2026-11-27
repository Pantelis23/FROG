$ErrorActionPreference = "Continue"

Write-Host "=== Local Research Agent Setup (Windows 11) ===" -ForegroundColor Cyan

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "[ok] Created .env from .env.example"
}

if (-not (Test-Path ".venv")) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Host "[err] Failed to create Python venv." -ForegroundColor Red; exit 1 }
    Write-Host "[ok] Created .venv"
}

& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\pip.exe install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Host "[err] Failed to install Python dependencies." -ForegroundColor Red; exit 1 }
Write-Host "[ok] Installed Python dependencies"

# Enable Flash Attention + Q8 KV cache in Ollama (critical for 8 GB VRAM cards on Windows 11)
[System.Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "User")
[System.Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "q8_0", "User")
Write-Host "[ok] Set OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE=q8_0 (restart Ollama tray app once for these to apply)"

if (Get-Command ollama -ErrorAction SilentlyContinue) {
    Write-Host "[..] Pulling gemma4:e4b (~4.5-5.0 GB, best 8 GB VRAM RAG/research default)..."
    ollama pull gemma4:e4b
    Write-Host "[tip] Optional heavier reasoning model: ollama pull qwen3.5:9b" -ForegroundColor DarkGray
} else {
    Write-Host "[!] Ollama not found. Install from https://ollama.com/download/windows then run: ollama pull gemma4:e4b" -ForegroundColor Yellow
}

if (Get-Command docker -ErrorAction SilentlyContinue) {
    cmd /c "docker info >nul 2>&1"
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[..] Starting local SearXNG search container..."
        docker compose up -d
    } else {
        Write-Host "[!] Docker Desktop is not running. Start Docker Desktop for SearXNG, or run without it (ddgs fallback)." -ForegroundColor Yellow
    }
} else {
    Write-Host "[!] Docker not found. SearXNG container skipped (agent will use ddgs fallback automatically)." -ForegroundColor Yellow
}

Write-Host "`n[tip] For LAN access on Windows 11, allow TCP 8000 on your Private network (run once in Admin PowerShell):" -ForegroundColor DarkGray
Write-Host '  New-NetFirewallRule -DisplayName "Local Research Agent" -Direction Inbound -Protocol TCP -LocalPort 8000 -Profile Private -Action Allow' -ForegroundColor DarkGray
Write-Host "`nSetup complete. Double-click start.bat to launch." -ForegroundColor Green
