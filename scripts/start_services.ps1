# Start local infrastructure without Docker (portable installs in ..\tools).
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\start_services.ps1
# With Docker instead:  docker compose up -d   (see docker-compose.yml)

$ErrorActionPreference = "Stop"
$Root  = Split-Path -Parent $PSScriptRoot
$Tools = if ($env:GRAPHMIND_TOOLS) { $env:GRAPHMIND_TOOLS } else { Join-Path (Split-Path -Parent $Root) "tools" }
$Logs  = Join-Path $Root "logs"
New-Item -ItemType Directory -Force $Logs | Out-Null

function Test-Port($port) {
    try { $c = New-Object Net.Sockets.TcpClient; $c.Connect("127.0.0.1", $port); $c.Close(); return $true } catch { return $false }
}

# ---- Neo4j (needs Java 21) ----
if (Test-Port 7687) { Write-Host "Neo4j already running on 7687" } else {
    $jdk = Get-ChildItem $Tools -Directory -Filter "jdk-21*" | Select-Object -First 1
    $neo = Get-ChildItem $Tools -Directory -Filter "neo4j-community-*" | Select-Object -First 1
    if (-not $jdk -or -not $neo) { Write-Warning "Neo4j/JDK not found in $Tools - knowledge graph will be unavailable" }
    else {
        $env:JAVA_HOME = $jdk.FullName
        $env:PATH = "$($jdk.FullName)\bin;$env:PATH"
        Start-Process -FilePath (Join-Path $neo.FullName "bin\neo4j.bat") -ArgumentList "console" -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $Logs "neo4j.log") -RedirectStandardError (Join-Path $Logs "neo4j.err.log")
        Write-Host "Starting Neo4j ($($neo.Name))..."
    }
}

# ---- Qdrant server ----
if (Test-Port 6333) { Write-Host "Qdrant already running on 6333" } else {
    $q = Join-Path $Tools "qdrant\qdrant.exe"
    if (Test-Path $q) {
        $storage = Join-Path $Root "data\qdrant_server"
        New-Item -ItemType Directory -Force $storage | Out-Null
        $env:QDRANT__STORAGE__STORAGE_PATH = $storage
        $env:QDRANT__TELEMETRY_DISABLED = "true"
        Start-Process -FilePath $q -WorkingDirectory (Join-Path $Tools "qdrant") -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $Logs "qdrant.log") -RedirectStandardError (Join-Path $Logs "qdrant.err.log")
        Write-Host "Starting Qdrant server..."
    } else { Write-Warning "qdrant.exe not found; set QDRANT_URL= (empty) in .env to use embedded local mode" }
}

# ---- Ollama (local LLM, used when GEMINI_API_KEY is empty) ----
if (Test-Port 11434) { Write-Host "Ollama already running on 11434" } else {
    $o = Join-Path $Tools "ollama\ollama.exe"
    if (Test-Path $o) {
        $env:OLLAMA_MODELS = Join-Path $Tools "ollama_models"
        Start-Process -FilePath $o -ArgumentList "serve" -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $Logs "ollama.log") -RedirectStandardError (Join-Path $Logs "ollama.err.log")
        Write-Host "Starting Ollama..."
    } else { Write-Warning "ollama.exe not found; a GEMINI_API_KEY is then required for LLM features" }
}

foreach ($p in @(@{n="Neo4j";p=7687}, @{n="Qdrant";p=6333}, @{n="Ollama";p=11434})) {
    $ok = $false
    for ($i = 0; $i -lt 60; $i++) { if (Test-Port $p.p) { $ok = $true; break }; Start-Sleep -Seconds 2 }
    Write-Host ("{0,-7} port {1,-6} {2}" -f $p.n, $p.p, $(if ($ok) { "UP" } else { "NOT RUNNING" }))
}
