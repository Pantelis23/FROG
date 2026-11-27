$ErrorActionPreference = "Continue"

if (Get-Command docker -ErrorAction SilentlyContinue) {
    cmd /c "docker info >nul 2>&1"
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[..] Ensuring SearXNG container is running..." -ForegroundColor DarkGray
        docker compose up -d
    } else {
        Write-Host "[!] Docker Desktop is not running — SearXNG skipped (using ddgs fallback)." -ForegroundColor Yellow
    }
}

$lanIp = (Get-NetIPAddress -AddressFamily IPv4 -InterfaceAlias "Wi-Fi*","Ethernet*" -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notlike "169.254.*" } | Select-Object -First 1 -ExpandProperty IPAddress)
Write-Host "Starting Local Research Agent:" -ForegroundColor Cyan
Write-Host "  Local: http://127.0.0.1:8000" -ForegroundColor Green
if ($lanIp) { Write-Host "  LAN:   http://${lanIp}:8000" -ForegroundColor Green }
Start-Process "http://127.0.0.1:8000"
& .\.venv\Scripts\python.exe -m research_agent --serve
