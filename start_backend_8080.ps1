# Start MedRAG Backend on port 8080
# Compatible with Python 3.11

Write-Host "🚀 Starting MedRAG Backend on port 8080..." -ForegroundColor Green
Write-Host "Backend URL: http://0.0.0.0:8080" -ForegroundColor Cyan
Write-Host "API Docs: http://127.0.0.1:8080/docs" -ForegroundColor Yellow
Write-Host ""
Write-Host "Press CTRL+C to stop the server" -ForegroundColor Gray
Write-Host ""

# Start uvicorn with Python 3.11
& "D:/medRAG assistant/.venv/Scripts/python.exe" -m uvicorn app.main:app --host 0.0.0.0 --port 8080

