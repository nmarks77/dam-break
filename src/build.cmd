@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "OUT=build\native"
set "NGX_FLAGS="
set "NGX_LIBS="
if /i "%~1"=="dlss" (
  set "OUT=build\dlss"
  shift
)
if not "%~1"=="" if /i not "%~1"=="host" goto usage
if not "%~2"=="" goto usage
if "%OUT%"=="build\dlss" (
  if not defined DLSS_SDK goto sdk_missing
  for %%F in (include\nvsdk_ngx_helpers_dlssd_d3d.h lib\Windows_x86_64\x64\nvsdk_ngx_s.lib lib\Windows_x86_64\rel\nvngx_dlss.dll lib\Windows_x86_64\rel\nvngx_dlssd.dll LICENSE.txt) do (
    if not exist "%DLSS_SDK%\%%F" goto sdk_missing
  )
  set NGX_FLAGS=/DDAM_ENABLE_DLSS /I"%DLSS_SDK%\include"
  set NGX_LIBS="%DLSS_SDK%\lib\Windows_x86_64\x64\nvsdk_ngx_s.lib" wintrust.lib bcrypt.lib crypt32.lib version.lib advapi32.lib shlwapi.lib userenv.lib
)
call environment.cmd || exit /b 1
if not exist "%OUT%" mkdir "%OUT%" || exit /b 1
where dxc.exe >nul 2>&1 || (echo Windows SDK DXC required. & exit /b 1)
for %%F in (fluid surface inspect) do (
  if /i "%~1"=="host" (
    if not exist "%OUT%\%%F.obj" (echo Run a full build before using host. & exit /b 1)
  ) else (
    nvcc %CUDAFLAGS% -c %%F.cu -o %OUT%\%%F.obj || exit /b 1
  )
)
for %%S in (mesh path guides) do (
  dxc.exe -nologo -T cs_6_5 -E main -O3 -WX -Fo %OUT%\%%S.cso %%S.hlsl || exit /b 1
)
cl %HOSTFLAGS% /I"%CUDA_PATH%\include" %NGX_FLAGS% /MP /c /Fo:%OUT%\ main.cpp renderer.cpp ui.cpp dxr.cpp ngx.cpp || exit /b 1
rc /nologo /i %OUT% /fo %OUT%\app.res app.rc || exit /b 1
link /nologo /SUBSYSTEM:WINDOWS /OPT:REF /OPT:ICF /OUT:%OUT%\DamBreak.exe ^
  %OUT%\app.res %OUT%\main.obj %OUT%\fluid.obj %OUT%\surface.obj %OUT%\inspect.obj ^
  %OUT%\renderer.obj %OUT%\ui.obj %OUT%\dxr.obj %OUT%\ngx.obj %NGX_LIBS% ^
  /LIBPATH:"%CUDA_PATH%\lib\x64" cudart_static.lib d3d12.lib dxgi.lib dxguid.lib kernel32.lib ^
  opengl32.lib gdi32.lib gdiplus.lib user32.lib shell32.lib ole32.lib dwmapi.lib || exit /b 1
if "%OUT%"=="build\dlss" (
  for %%S in (nvngx_dlss.dll nvngx_dlssd.dll) do copy /Y "%DLSS_SDK%\lib\Windows_x86_64\rel\%%S" "%OUT%\%%S" >nul || exit /b 1
  copy /Y "%DLSS_SDK%\LICENSE.txt" "%OUT%\NVIDIA_LICENSE.txt" >nul || exit /b 1
)
echo Built "%CD%\%OUT%\DamBreak.exe"
exit /b 0

:usage
echo Usage: build.cmd [dlss] [host]
exit /b 1

:sdk_missing
echo Set DLSS_SDK to the root of the NVIDIA DLSS SDK, or run build.cmd for a native build.
exit /b 1
