# Dam Break

Release two walls of water into a glass tank, freeze the collision, then move the light around the crest. Dam Break runs the fluid solver on the GPU and lets you switch between a real-time surface renderer, a compute path tracer and hardware ray tracing while keeping the same wave.

![A moonlit wave breaks against an opposing wave in a glass tank, casting blue caustics on the floor.](docs/collision.png)

*Unthinkable at maximum fill. The native build rendered 15,456,000 water particles with DirectX Raytracing, 32 samples per pixel and up to 10 bounces.*

## Build and run

This is a Windows x64 source project. The default build includes the full CUDA solver, foam, spray, dynamic lighting and both ReSTIR path tracing backends. DLSS is optional.

- Use a CUDA GPU with OpenGL 4.5 and matching graphics drivers. The build targets compute capability 8.9 with `sm_89` machine code and `compute_89` PTX. Older GPUs need a different target in [environment.cmd](src/environment.cmd) and are untested.
- Install Visual Studio 2022 Build Tools with **Desktop development with C++**, the Windows SDK with `dxc.exe` and `rc.exe`, and the CUDA Toolkit. Tested with Windows SDK 10.0.22621.0 and CUDA 12.6. Set `CUDA_PATH` if the toolkit is outside the default location.
- Hardware tracing additionally needs DXR 1.1, Shader Model 6.5 and D3D12 resource sharing. On a multi-GPU system, assign the app to the same GPU for CUDA, OpenGL and D3D12.

From the repository root in **Command Prompt**, start with a smaller two-wave scene.

```bat
src\build.cmd
src\build\native\DamBreak.exe --tier 3 --collision --fill 56 --light 1
```

Without arguments the app starts in Ludicrous Turbo, with a larger memory footprint. For a lighter first run, use `--tier 1`. The build embeds the DirectX shaders in the executable.

## Try a collision

1. Press **U** for Unthinkable, then **M** for maximum fill. Press **R** to release the water again.
2. Hit **Space** as the waves collide. Drag to orbit, scroll to zoom, or use the right arrow to advance a single physics step.
3. Press **X** to try hardware path tracing. Open **I** to adjust the light angle and trace resolution. Increase samples with **+** and let the paused image refine for 25 frames.
4. Use **G** to compare Studio, Daylight, Sunset and Moonlight. Press **H** to hide the interface and **F12** to save a PNG to Pictures.

| Control | Action |
| --- | --- |
| Click water, **W**, **V** | Splash at the cursor, make a wave, add a vortex |
| **C**, **R** | Switch single dam / opposing walls, restart |
| **S**, **P** | Open simulation settings, switch surface / particles |
| **J**, **X** | Toggle path tracing, switch compute / hardware tracing |
| **I**, **G**, **[** / **]** | Open lighting, cycle presets, rotate light |
| **+** / **−** | Change fresh samples per internal pixel from 1 to 32 |
| **B**, **T** | Switch Full / Balanced, toggle Ludicrous Turbo |
| **Home**, **F11**, **F1** | Reset camera, toggle fullscreen, open help |

## Particle tiers

All tiers run physics on CUDA. The counts below exclude foam and spray. The key and the command-line tier differ for the last two rows.

| Key | `--tier` | Mode | Water particles at maximum fill |
| --- | ---: | --- | ---: |
| 1 | 1 | Standard | 123,648 |
| 2 | 2 | Ultra | 989,184 |
| 3 | 3 | Extreme | 3,338,496 |
| 4 | 4 | Overdrive | 7,913,472 |
| 5 or U | 5 | Unthinkable | 15,456,000 |
| 8 or L | 8 | Ludicrous | 63,307,776 |
| 9 | 10 | Colossal | 123,648,000 |
| 0 | 12 | Singularity | 213,663,744 |

The two biggest modes use Turbo, which updates every particle on a coarser pressure grid. That can make Colossal faster than Ludicrous on Full. Colossal and Singularity check for 11.25 and 18.75 GiB of free GPU memory, respectively. Higher resolutions, hardware tracing and reconstruction may need more. Interactive mode can fall back to a smaller tier if allocation fails.

**FPS and simulated time measure different things.** The solver keeps small steps even when the GPU is busy. Check the simulation panel for the ratio of simulated time to wall time. This is a visual simulation with approximate light transport, intended for exploration and rendering.

## Optional reconstruction

For a local build with DLSS Super Resolution, DLAA and Ray Reconstruction, review the [SDK terms](https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt) and obtain the [tested SDK version](https://github.com/NVIDIA/DLSS/tree/v310.9.16) separately. Keep it outside this repository. If using Git, fetch the actual Git LFS files. Point `DLSS_SDK` at the directory containing `include`, `lib` and `LICENSE.txt`.

```bat
set "DLSS_SDK=C:\SDKs\DLSS"
src\build.cmd dlss
src\build\dlss\DamBreak.exe --tier 5 --collision --fill 56 --light 2 --dlaa --rr --spp 4
```

The optional build puts the runtime DLLs and their license beside its executable in `src\build\dlss`. The native build stays separate. Press **D** to cycle Off, Quality, Balanced, Performance and DLAA. Press **N** to toggle Ray Reconstruction. DLAA traces at the window's native resolution. Lower input resolutions can soften moving spray and glass edges. Neither mode changes the number of water particles.

## Reproduce the image and run checks

This command captures a similar frame to the one above. GPU scheduling can change individual droplets.

```bat
src\build\native\DamBreak.exe --bench --width 1280 --height 800 --tier 5 --collision --fill 56 --light 3 --spp 32 --bounces 10 --rtx --trace-scale 100 --frames 69 --warmup 8 --clean --capture collision.png
```

Run `.\tools\check.ps1` from PowerShell after building the native version. Add `-Dlss` after building both variants to exercise all four reconstruction modes with Ray Reconstruction off and on. These checks require a DXR-capable GPU and a desktop session. Reports go to `src\build\checks`. For a separate CPU-only check, `python tools\mesh_table.py` verifies the 256 packed Marching Cubes cases in the shader.

## Source guide

- [Fluid solver](src/fluid.cu) and [surface construction](src/surface.cu) implement the FLIP/PIC simulation and reconstruct the density field.
- [Renderer](src/renderer.cpp) and [shaders](src/shaders.h) handle OpenGL rendering, volumetric light and caustics.
- [DXR backend](src/dxr.cpp) builds a [triangle mesh](src/mesh.hlsl) on the GPU. The [path tracer](src/path.hlsl) uses spatial and temporal resampling. See Lin et al., [Generalized Resampled Importance Sampling](https://research.nvidia.com/labs/rtr/publication/lin2022generalized/).
- [Reconstruction adapter](src/ngx.cpp) isolates the optional SDK. [Playback tests](src/playback.h) exercise rendering and interaction.

## License

The original project code, assets and documentation use the [MIT License](LICENSE). This repository contains no third-party SDKs, runtime DLLs or prebuilt executables. External dependencies retain their own licenses. Before distributing a compiled build, review the applicable redistribution, notice, attribution and trademark terms. The optional SDK also has a notification requirement before commercial release.
