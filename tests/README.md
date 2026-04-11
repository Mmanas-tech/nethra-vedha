# Smoke Tests

Run GPU smoke tests:

```powershell
.\tests\smoke_tests.ps1 -ImagePath "C:\path\to\sample.jpg"
```

Run CPU smoke tests:

```powershell
.\tests\smoke_tests.ps1 -ImagePath "C:\path\to\sample.jpg" -UseCpu
```

Outputs are written under `outputs/`.
