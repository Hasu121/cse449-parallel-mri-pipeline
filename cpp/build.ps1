$ErrorActionPreference = "Stop"
$cppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$src = Join-Path $cppDir "preprocess_omp.cpp"
$exe = Join-Path $cppDir "preprocess_omp.exe"

Write-Output "[Build] Compiling $src -> $exe with MinGW GCC -O3 -fopenmp -march=native"
& g++ -std=c++17 -O3 -fopenmp -march=native -Wall -Wextra -Wno-unused-parameter $src -o $exe
if ($LASTEXITCODE -ne 0) {
    throw "g++ compilation failed with exit code $LASTEXITCODE"
}
$info = Get-Item $exe
Write-Output ("[Build] Success: {0} ({1} bytes)" -f $info.FullName, $info.Length)
