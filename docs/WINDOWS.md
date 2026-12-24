# Saguaro on Windows

Back to the [README](../README.md).

The same installer sets Saguaro up natively on Windows 10/11 (64-bit), and the engine and the image
encoder compile there with Visual Studio 2022 and CUDA 12.8 (CUDA 13 works for RTX 20 and newer). Saguaro is developed
and measured on Linux; on Windows 11 a user runs Maya-L on an RTX 4090, built with CUDA 13.4
([#63](https://github.com/mw00/project-maya/issues/63)). Tell us how it runs on yours. GitHub Actions compiles the QFN
engine, its picture reader vision-qfn, saguaro-glm, saguaro-ds4, saguaro-mm3 and saguaro-model (NemoChonk Nano,
Muse Glimmer) here when a maintainer starts it by hand ([windows.yml](../.github/workflows/windows.yml): VS 2022, CUDA 12.8, sm_75 - compile only, no GPU on the
runner).
Qwen4, Qwen3.8-Flash-Next and Hy4-Flash are offered since 1.3.5 as source builds - builds on Windows, not yet run there with a graphics card ([below](#qwen4-qwen38-flash-next-and-hy4-flash-on-windows)).

1. Install once:
   - The NVIDIA driver and [CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive).
     CUDA 13 also works for RTX 20 and newer; V100 needs CUDA 12.x. The CUDA version shown by `nvidia-smi` is the
     driver's capability, not proof that the toolkit (`nvcc`) is installed.
   - On an AMD GPU instead: [AMD's HIP SDK for Windows](https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html),
     or nothing - with none found the setup offers AMD's ROCm SDK wheels in its `.venv`
     ([AMD_SAGUARO.md](AMD_SAGUARO.md#windows)).
   - [Visual Studio **2022** Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe), with
     **Desktop development with C++**, **MSVC v143 - VS 2022 C++ x64/x86 build tools** and a **Windows 10 or 11 SDK**.
     The full Visual Studio IDE is optional. **VS 2026 Build Tools work too with CUDA 13.2 or newer** - which
     Visual Studio a CUDA release supports is in its installation guide ([13.2 onward list VS 2026's MSVC 195x](
     https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html), 13.1 and every 12.x stop
     at VS 2022); with a CUDA 12.x toolkit, 2026 alone does not satisfy the installer's check;
     2022 can be installed alongside it.
   - **clang-cl** for the engines' C++: every engine's C++ on Windows - `saguaro-qfn`, `saguaro-glm`,
     `saguaro-ds4`, `saguaro-mm3` and the picture reader - is compiled by clang-cl (MSVC's cl alone does not
     compile `engines/qfn`'s generate.cpp), while the CUDA host code stays Visual Studio's cl. The setup finds it
     first in Visual Studio's **'C++ Clang tools for Windows'** component (the installer's *Modify > Individual
     components* adds it), then under `C:\Program Files\LLVM`, then on PATH; with none of the three, install
     [LLVM](https://llvm.org/builds/) - `winget install -e --id LLVM.LLVM` - or add the component, and run the
     setup again.
   - **64-bit Python 3.10+**, for example `winget install -e --id Python.Python.3.12 --scope user`.
   - [Git for Windows](https://git-scm.com/download/win) to clone and update the repository, or download and extract
     its source zip instead.
2. Open a **new PowerShell or Command Prompt** after installing the prerequisites - a console opened before an
   install does not see the new PATH, and a "missing DLL" message (exit 0xC0000135) when Saguaro starts means this.
   Clone the repository (or open the extracted folder), then check the PC:

   ```powershell
   git clone https://github.com/ksanislo/saguaro.git
   cd saguaro
   .\START-SAGUARO.bat --check
   ```

    `--check` reports the GPUs, toolkit, compiler, RAM and page file without downloading the model or building the
    engine. Saguaro finds Visual Studio's compiler environment and clang-cl itself (Visual Studio's 'C++ Clang
    tools for Windows' component, LLVM under Program Files, or PATH); a Developer Command Prompt is not needed.
3. Start the setup, putting the model on an NVMe SSD with enough [free space](SETUP.md#what-you-need) for the chosen model.
   Change the drive and folder to suit your PC:

   ```powershell
   .\START-SAGUARO.bat --setup --models-dir "D:\Maya-models"
   ```

   Choose the model and context when asked. The launcher creates its own `.venv`; setup installs its Python
   packages, CMake and Ninja there, builds the engine, and asks before downloading the model. Later, run
   `.\START-SAGUARO.bat` (or double-click it) to start the installed model, then open `http://127.0.0.1:8080`.
   All `./saguaro.sh` options also work here; PowerShell needs the leading `.\`. Add `--plain` for plain-text setup.

- **Check the page-file size, even with "System managed" enabled.** Windows' GPU allocations and Saguaro's pinned
  RAM tier consume commit capacity (RAM + page file). A small page file can keep the RAM tier below the free RAM
  available, leaving more experts on the SSD. `--check` recommends roughly the selected GPUs' total VRAM plus
  9 GB of page-file capacity (about 57 GB for a 48 GB card). If it warns, set a custom size at least as large as it
  recommends, with enough free disk space: System > About > Advanced system settings > Performance > Settings >
  Advanced > Virtual memory. Restart Windows after changing it. "System managed" can remain too small on a
  large-RAM PC ([#20](https://github.com/mw00/project-maya/issues/20)). On an AMD APU (Strix Halo, Gorgon Halo)
  the page file needs to be at least about the GPU's share of the memory: see
  [AMD_SAGUARO.md](AMD_SAGUARO.md#windows) ("The page file on a Windows APU").
- **A GPU filled to the brim pages instead of failing.** Windows' driver moves GPU memory to system RAM when the card
  runs out, and decode then falls to a few tokens per second. The expert pool checks the free VRAM again once it is
  written (`--expert-cache auto`, the default), and the engine log says at start how much is free on each GPU
  (`LOW` below 256 MiB). A drafter (DFlash2) takes a few hundred MB more on its first request. If it warns, or
  answers slow down after the first one, add `"--vram-reserve-mib", "1500"` (say) to the config's `"args"`, or set up
  again with `--vram-reserve-mib 1500` ([the expert pool's size](SETTINGS.md#the-expert-pools-size)).
- **A small desktop card (8-12 GB):** `--vram-reserve-mib` is the VRAM left free beside the expert pool, for the
  desktop and the engine's later allocations; the setup writes 1536 MiB on a card this size. The engine's start line
  suggests a number when the reserve needs changing - raise it when that number is larger (or when answers slow down
  after the first one, Windows paging), and lower it when the number is smaller (the reserve left the expert pool no
  room).
- With several CUDA toolkits installed, setup chooses the newest compatible one. To select one explicitly, add
  `--nvcc "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe"` to the setup command.
- After setup, stop any running Saguaro server and run `.\START-SAGUARO.bat --calibrate --no-start` to tune the CPU/PCIe
  split and thread count for your PC. Then start Saguaro normally. See [Tuning](SETTINGS.md) for the optional RAM-resident
  tier and other settings, and [Something went wrong?](TROUBLESHOOTING.md) for `--bench` / `--report`.
- Not WSL2: WSL2's GPU driver pins only about 1 GB of RAM, and Saguaro pins tens of GB. Run
  `START-SAGUARO.bat` in Windows itself.
- A Tesla V100 runs it too, built with CUDA 12.4 ([#57](https://github.com/mw00/project-maya/issues/57)). Run
  `--calibrate` once: it tunes Saguaro for your PC, and a setup for another context keeps its settings.
- AMD on Windows, Strix Halo / Gorgon Halo included: `START-SAGUARO.bat --backend hip --gpu 0
  --setup` builds the HIP engine with AMD's HIP SDK, or offers AMD's ROCm SDK wheels in `.venv` when there is none
  ([docs/AMD_SAGUARO.md](AMD_SAGUARO.md#windows)).
  `tools\hip\build_maya_windows.bat` builds it by hand (an RX 7900 XTX,
  [#54](https://github.com/mw00/project-maya/pull/54)).

## Qwen4, Qwen3.8-Flash-Next and Hy4-Flash on Windows

Since 1.3.5 the setup builds `saguaro-qfn` (Qwen4-35B-A3B and Qwen3.8-Flash-Next, `engines/qfn`) and `saguaro-hy4`
(Hy4-Flash) on Windows too, for NVIDIA (CUDA 12.8 + VS 2022, sm_75 and newer) and for AMD (the HIP SDK, as GLM's
engine above). The NVIDIA builds are made and started on Windows 11 (12-23, a PC without a graphics card); **nobody has run
them there with a card yet**, and the AMD builds have not been tried there. The setup says so once. Tell us how they run.

```bat
START-SAGUARO.bat --backend hip --gpu 0 --setup --model qwen4-35b-a3b
START-SAGUARO.bat --setup --model qwen3.8-flash-next
START-SAGUARO.bat --setup --model hy4-flash-maya-s
```

What differs from Linux:
- **Memory.** Windows pins against its commit limit (RAM + page file), not the RAM alone: the expert RAM tier is
  locked (VirtualLock) where the driver will not register it, and a conversation's K/V host copy grows as it is
  used (address space reserved, pages committed and registered step by step - `SAGUARO_KV_HOST_ELASTIC=0` pins the
  whole context at load instead). The memory-pressure response reads the free RAM and the commit left (Linux also
  reads PSI and swap-ins). The GPU-side K/V growth (virtual memory) stays Linux-only: on Windows the card's context
  state is carved at load.
- **Saved conversations** are whole files (as `SAGUARO_SESSION_APPEND=0` on Linux): the appending log is Linux-only.
- **CPU threads**: the expert pool is pinned to cores as on Linux; the helper threads and the NUMA placement are not
  (one socket assumed).
- The engine's test programs are not built on Windows.

## Updating

The dashboard's **About** says when a new version is out, and its **Update** button does it: Saguaro downloads the
new code, stops and starts again by itself, compiles only the engine files that changed and loads the same model
again - the model is not downloaded again, and your settings stay
([SETUP.md](SETUP.md#next-time-and-updating)).

By hand, stop Saguaro first (Ctrl+C in its window, or close the window - [below](#known-limits)), then run

```powershell
.\START-SAGUARO.bat --update
.\START-SAGUARO.bat
```

(A folder from the source zip has no git: download the new release into a new folder and set it up there. From 1.3.x to
1.4: [UPGRADING-1.4.md](UPGRADING-1.4.md).) `--update` moves the checkout itself (default: the latest release tag;
`--ref <tag|branch|commit>` for another) and rebuilds the engines of every installed config whose source changed; it never starts a server, so start Saguaro afterwards as usual - it
is the update path for an install a supervisor starts
([SETUP.md](SETUP.md#running-under-llama-swap--systemd)). A build that fails leaves the engine from before in place
and exits non-zero.

## Known limits

- **Stop Saguaro before updating by hand.** Windows keeps the files a running program holds locked, so an update
  that rebuilds while the server is up cannot replace the engine that is running - the files are in use. The
  dashboard's Update button stops and restarts Saguaro itself, so it needs nothing by hand.
- **Not a service.** Saguaro is not installed as a Windows service and does not start at boot: run
  `START-SAGUARO.bat` (in a terminal, or by double-click), and the server and the engine end with it - Ctrl+C, or
  closing the window, stops them (the engine keeps its conversations where there is time for that). A Linux box can
  run Saguaro under systemd instead ([SETUP.md](SETUP.md#running-saguaro-as-a-systemd-service)).
