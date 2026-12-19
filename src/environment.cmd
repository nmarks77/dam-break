@echo off
if not defined VSCMD_VER (
  set "vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
  if not exist "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" (
    echo Install Visual Studio 2022 C++ Build Tools and the Windows SDK.
    exit /b 1
  )
)
if not defined VSCMD_VER (
  pushd "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
  for /f "usebackq delims=" %%I in (`vswhere.exe -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%I"
  popd
)
if not defined VSCMD_VER call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
where cl.exe >nul 2>&1 || exit /b 1
if not defined CUDA_PATH set "CUDA_PATH=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
if not exist "%CUDA_PATH%\bin\nvcc.exe" (
  echo CUDA Toolkit required. Set CUDA_PATH to your CUDA Toolkit installation.
  exit /b 1
)
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "HOSTFLAGS=/nologo /O2 /EHsc /std:c++17 /MT /utf-8 /DUNICODE /D_UNICODE /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_CRT_SECURE_NO_WARNINGS"
set "CUDAFLAGS=-O3 -std=c++17 -gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_89,code=compute_89 -Xcompiler=/MT,/O2,/EHsc,/utf-8 -DNOMINMAX -DWIN32_LEAN_AND_MEAN"
exit /b 0
