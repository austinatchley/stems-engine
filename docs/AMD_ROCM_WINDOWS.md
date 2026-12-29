# Installing ROCm PyTorch on Windows for an AMD RX 6650 XT

Target machine: Windows 11, AMD Radeon RX 6650 XT (RDNA2, chip **gfx1032**, 8 GB).
Goal: StemPrompt's Python server runs Demucs on the GPU through PyTorch on
ROCm/HIP. This is native Windows, not WSL.

> **For the agent doing this install:** follow the steps in order and run
> every *Verify* command. Stop and report the full output if a Verify fails;
> don't improvise around it. Ask the user before installing a driver or any
> system-wide software (the driver and HIP SDK are system-wide). The
> fallback when everything fails is CPU mode (step 6), which always works.

Sources (checked 2026-12-04; nightly builds change, so re-check them if a
step fails):
- AMD TheRock `RELEASES.md` and `SUPPORTED_GPUS.md`: https://github.com/ROCm/TheRock.
  `SUPPORTED_GPUS.md` lists **RDNA2 gfx1032 on Windows** as Build Passing,
  Sanity Tested and Release Ready.
- Community fallback: https://github.com/ssubedir/RCOm-windows-gfx1030.
- Nightly build status: https://therock-hud.amd.com/

Background: AMD's *officially announced* Windows PyTorch wheels (the Adrenalin
"PyTorch on Windows" release) cover RX 7000/9000 only. TheRock's per-GPU
("multi-arch") wheels are the route that covers gfx1032. They're nightly
builds, so expect some breakage.

---

## 0. Prerequisites

| Item | Requirement |
|---|---|
| GPU driver | Latest **AMD Software: Adrenalin Edition**, from https://www.amd.com/en/support. The community route says 26.1.1 or newer. |
| Python | **3.12, 64-bit** (https://www.python.org/downloads/windows/). Use 3.12 even if a newer Python is installed: it's the version both routes are known to work with. |
| Disk | ~6 GB free for the ROCm and PyTorch wheels plus model weights |
| Git | Needed to clone the repo |

Verify (in a terminal opened *after* installing Python: terminals that were
already open don't see `py` and report it as not found):
```powershell
py -3.12 --version                     # Python 3.12.x
(Get-CimInstance Win32_VideoController).Name, (Get-CimInstance Win32_VideoController).DriverVersion
```
The GPU name should include "RX 6650 XT".

## 1. Get the code and make a dedicated venv

The ROCm build of torch must live in its own virtual environment. Never
install it into a Python that already has a CUDA or CPU torch.

```powershell
cd $HOME
git clone https://github.com/austinatchley/stems-engine
cd stems-engine\backend
py -3.12 -m venv .venv-rocm
.\.venv-rocm\Scripts\Activate.ps1
python -m pip install --upgrade pip
```
If PowerShell blocks `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` first (ask the user).

## 2. Install ROCm PyTorch (route A: TheRock, preferred)

```powershell
pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ "torch[device-gfx1032]" "torchvision[device-gfx1032]" torchaudio
```
- `device-gfx1032` is the RX 6600 / 6600 XT / 6650 XT chip.
- A stable channel also exists at `https://stable.repo.amd.com/rocm/whl-next/`.
  Try it first if the nightly install fails or crashes at runtime.
- **Don't** set `HSA_OVERRIDE_GFX_VERSION`. These wheels are built for
  gfx1032 natively, and the override is a workaround for builds that aren't.

Verify:
```powershell
python -c "import torch; print(torch.__version__, torch.version.hip); print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Expected: a version containing `rocm`, a non-empty HIP version, then
`True AMD Radeon RX 6650 XT` (exact name may vary). ROCm builds deliberately
use the `torch.cuda` API name, so "cuda" here is correct.

If `is_available()` is `False` or the import fails, go to step 2B.

### 2B. Fallback: community route (RCOm)

Use this only if route A fails. Its wheels are pinned to a February 2026
nightly, and their host couldn't be reached when these docs were written,
so they may be gone.

```powershell
deactivate; Remove-Item -Recurse -Force .venv-rocm
cd $HOME; git clone https://github.com/ssubedir/RCOm-windows-gfx1030; cd RCOm-windows-gfx1030
```
Follow its README: AMD HIP SDK
(https://rocm.docs.amd.com/projects/install-on-windows/en/latest/), then
`scripts\setup-nightly.bat`, then `run-test.bat nightly`.

If its test passes:
1. Use that venv (`RCOm-windows-gfx1030\.venv-nightly`) for the steps below.
2. Activate it, then `cd $HOME\stems-engine\backend`.
3. Keep `HSA_OVERRIDE_GFX_VERSION` unset unless its README says otherwise.
   Its table lists `10.3.2` for RX 6600-series cards on the *official*
   wheels, which isn't this route.

## 3. Install StemPrompt **without letting pip replace the ROCm torch**

`pip install -e ".[demucs]"` could pull a CPU torch from PyPI over the ROCm
build. Install the dependencies explicitly instead:

```powershell
pip install -e .                       # server deps only; no torch
pip install --no-deps demucs           # Demucs itself, without its torch pin
pip install julius einops openunmix pyyaml tqdm dora-search pytest httpx
```
pip may then warn `demucs ... requires sphn, which is not installed`. That's
harmless: StemPrompt doesn't use the code that needs it, so ignore the
warning (don't install packages to silence it).

Verify torch is still the ROCm build:
```powershell
python -c "import torch, demucs; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"
```

### 3b. Register the backend with the plugin

```powershell
stemprompt-server --register
```
This records this venv's Python in `%APPDATA%\StemPrompt\server.json`. The
plugin reads that file to start the server by itself, so nobody ever enters a
path in the plugin. Expected output: `registered ...\.venv-rocm\Scripts\python.exe`.
Every later server start refreshes the file automatically. If you switch to
another venv (e.g. the CPU fallback), run `--register` from that venv.

## 4. Acceptance test (no model download needed)

```powershell
python scripts\check_gpu.py
```
It checks, on the GPU:
- basic math
- a complex STFT round trip (Demucs' spectrogram branch: the most likely
  failure point on AMD)
- attention
- the full StemPrompt Demucs code path with a full-size, randomly-initialized
  network

It prints a GPU vs CPU timing and exits 0 only if everything passed.

Notes:
- **The first GPU run can take several minutes.** MIOpen, AMD's equivalent
  of cuDNN, compiles kernels on first use. Later runs reuse its cache.
- **If it fails,** re-run with logging and report the output:
  ```powershell
  $env:MIOPEN_LOG_LEVEL=5; python scripts\check_gpu.py
  ```
- **If only step 3 (STFT) fails,** report that specifically. It means the
  GPU works but Demucs' spectrogram op doesn't, and there's a workaround on
  the StemPrompt side.

Also run the unit tests: `python -m pytest -q`. All should pass.

## 5. Real run

```powershell
stemprompt-server
```
Expected startup lines:
- `device: {'device': 'cuda', ... 'gpu': 'AMD Radeon RX 6650 XT' ...}`
- `separation profile: ... htdemucs_ft ...` (8 GB is enough for the balanced preset)
- a `warmed up in ...s` line

The first start downloads the model weights (~320 MB). Then, in a second
terminal:

```powershell
curl.exe -s http://127.0.0.1:47800/health
```

Report the `device`, `gpu` and `profile` fields, the `check_gpu.py` timings,
and the time for one real song (`seconds` in the finished job's JSON) back
to the user.

### Measured on an RX 6650 XT (ROCm, TheRock wheels)

| Test | Time |
|---|---|
| `check_gpu.py`, 30 s clip, full-size network | GPU 1.76 s vs CPU 72.9 s (41× faster) |
| `htdemucs_ft` (balanced, the 8 GB default), 2:36 song | 21.6 s |
| `htdemucs_ft`, 4–5 minute songs | 33–37 s |
| `htdemucs` (fast), 4–5 minute songs | 8–9 s |

Times are for the first separation of a clip; re-prompting a clip whose stems
are cached skips Demucs entirely. If yours are several times slower,
check the server log's `device:` line says `cuda`, not `cpu`.

## 5b. Connect the plugin

Nothing to configure. After step 3b, opening StemPrompt in FL starts the
server by itself, and the footer goes from "Server starting: …" to
`GPU (ROCm): AMD Radeon RX 6650 XT ... | htdemucs_ft`. Settings → Backend
shows the registered Python. (A server you started by hand in step 5 is
simply reused.)

## 6. Fallback: CPU mode (always works)

Use this if both routes fail:
1. Make a separate venv (`py -3.12 -m venv .venv-cpu`).
2. `pip install torch torchaudio` (plain PyPI on Windows is the CPU build).
3. `pip install -e ".[demucs,dev]"`.
4. `stemprompt-server --register`, so the plugin uses this venv.
5. `stemprompt-server` (or just open the plugin) then auto-selects the
   `fast` preset on CPU.

Measured here: the full-size Demucs network separates a 30 s stereo clip in
~9.5 s on 4 CPU cores, so expect roughly 1 minute per 3-minute song with
`htdemucs`. Pre-separation on drop hides much of that.

## Known risks

- Nightly wheels can break from one day to the next. Check
  https://therock-hud.amd.com/ and try the stable index.
- The RX 6650 XT isn't named in either project's tested list; only its chip,
  gfx1032, is. It's the same silicon family as the RX 6600 XT, which is listed.
- 8 GB of VRAM is shared with FL Studio and any GPU-using plugins. If the
  server logs "GPU memory low", start it with `--segment 4`.
