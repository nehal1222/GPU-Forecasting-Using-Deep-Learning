# GPU Performance Prediction - Live Demo
# ========================================

Write-Host "`n╔═══════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║   GPU PERFORMANCE PREDICTION SYSTEM - DEMO       ║" -ForegroundColor Cyan
Write-Host "╚═══════════════════════════════════════════════════╝`n" -ForegroundColor Cyan

# 1. Server Health
Write-Host "► Step 1: Checking server status..." -ForegroundColor Yellow
Invoke-WebRequest -Uri http://localhost:5050/health -UseBasicParsing | Select-Object -ExpandProperty Content
Start-Sleep -Seconds 2

# 2. V100 Prediction
Write-Host "`n► Step 2: Predicting V100 performance (4096×4096 MatMul)..." -ForegroundColor Yellow
$body = '{"gpu":"V100_32GB","op":"matmul","batch":1,"m":4096,"n":4096,"k":4096,"dtype":"fp32"}'
$result = Invoke-WebRequest -Uri http://localhost:5050/predict -Method POST -ContentType "application/json" -Body $body -UseBasicParsing | Select-Object -ExpandProperty Content
Write-Host $result -ForegroundColor Green
Start-Sleep -Seconds 2

# 3. A100 Prediction
Write-Host "`n► Step 3: Comparing with A100 (faster GPU)..." -ForegroundColor Yellow
$body = '{"gpu":"A100_80GB","op":"matmul","batch":1,"m":4096,"n":4096,"k":4096,"dtype":"fp32"}'
$result = Invoke-WebRequest -Uri http://localhost:5050/predict -Method POST -ContentType "application/json" -Body $body -UseBasicParsing | Select-Object -ExpandProperty Content
Write-Host $result -ForegroundColor Green
Start-Sleep -Seconds 2

# 4. Available GPUs
Write-Host "`n► Step 4: Supported GPUs in system..." -ForegroundColor Yellow
Invoke-WebRequest -Uri http://localhost:5050/gpus -UseBasicParsing | Select-Object -ExpandProperty Content
Start-Sleep -Seconds 2

# 5. Cross-GPU Sweep
Write-Host "`n► Step 5: Comparing attention operation across ALL GPUs..." -ForegroundColor Yellow
$body = '{"op":"attention","batch":8,"heads":12,"seq":512,"dim":64,"dtype":"fp32"}'
Invoke-WebRequest -Uri http://localhost:5050/sweep -Method POST -ContentType "application/json" -Body $body -UseBasicParsing | Select-Object -ExpandProperty Content

Write-Host "`n╔═══════════════════════════════════════════════════╗" -ForegroundColor Green
Write-Host "║              DEMO COMPLETE ✓                      ║" -ForegroundColor Green
Write-Host "╚═══════════════════════════════════════════════════╝`n" -ForegroundColor Green