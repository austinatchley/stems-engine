# StemPrompt — Low-Level Design

Text-prompted stem separation inside FL Studio. You drag a clip into a VST3,
type what you want ("drums without the kick"), and drag a single WAV back
onto the Playlist.

## 1. Architecture

```
┌──────────── FL Studio ────────────┐          ┌──────── stemprompt-server (Python) ────────┐
│ Browser / Edison ──drag──┐        │          │                                             │
│                          ▼        │  HTTP    │  server.py   FastAPI on 127.0.0.1:47800     │
│  StemPrompt.vst3 (JUCE)           │  JSON    │     │                                       │
│   ClipView(source) ← file path    │ ───────► │  jobs.py     queue + 1 worker thread        │
│   TextEditor(prompt)              │          │     │                                       │
│   JobRunner (bg thread) ──poll──► │ ◄─────── │  engine.py   plan → separate → combine      │
│   ClipView(result) ──drag──┐      │          │     ├─ planner.py    prompt → Plan          │
│                            ▼      │          │     ├─ demucs_sep    fixed stems (cached)   │
│  Playlist / Channel Rack          │          │     └─ audiosep_sep  text queries (cached)  │
└───────────────────────────────────┘          │  writes ~/Documents/StemPrompt/*.wav        │
                                               └─────────────────────────────────────────────┘
```

**Why two processes?**
- The models are PyTorch. Embedding Python or libtorch in a plugin makes FL
  load gigabytes into its own process, and a model crash would take FL down.
- A separate process keeps models loaded between jobs, so the plugin stays
  small (~5 MB) and every instance in a project shares one GPU.
- Plugin and server run on the same machine, so the plugin sends **file paths,
  not audio bytes**. Nothing is uploaded.

## 2. Repository layout

```
backend/
  pyproject.toml                 deps; extras: [demucs], [audiosep], [dev]
  stemprompt/
    server.py                    HTTP API + CLI entry point (stemprompt-server)
    jobs.py                      JobManager: queue, single worker, cancellation
    engine.py                    Engine.run(): executes a Plan; StemCache
    planner.py                   parse_prompt(): text → Plan
    audio.py                     load/save/resample/channel+length matching
    gpu.py                       device pick, CUDA-install check, quality presets, OOM ladder
    separators/
      base.py                    StemSeparator / QuerySeparator protocols
      demucs_sep.py              Demucs adapter
      deformer_sep.py            DeFormer adapter (12 stems, optional, experimental)
      audiosep_sep.py            AudioSep adapter (text queries)
    registration.py              server.json: tells the plugin which Python to run
    testing.py                   fake separators for tests and --dev-fake-separators
  scripts/
    check_gpu.py                 GPU vs CPU timing check
    eval_separation.py           SDR against real stems, every kept-stem combination
    compare_models.py            speed, memory, SDR and listening files per model
    compare_on_gpu.sh            runs compare_models.py on a rented GPU over ssh
  tests/                         pytest; fake separators, no model downloads
plugin/
  CMakeLists.txt                 JUCE 8 via FetchContent (or -DJUCE_DIR)
  Source/
    PluginProcessor.{h,cpp}      pass-through audio, owns JobRunner, saves state
    PluginEditor.{h,cpp}         UI layout and wiring
    ClipView.{h,cpp}             waveform tile; drop target / drag source; part selection
    ClipRegion.h                 selected part + drag maths (no JUCE, tested)
    JobRunner.{h,cpp}            background thread: submit, poll, cancel
    BackendClient.{h,cpp}        blocking JSON-over-HTTP (juce::URL)
  tools/smoke_test.cpp           headless JobRunner test against a live server
  tools/region_test.cpp          tests for ClipRegion.h
```

## 3. HTTP API (v0)

All JSON. Errors are `{"detail": "<message>"}` with a 4xx status, and the
plugin shows `detail` as-is, so messages are written for musicians.

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | – | `{status: loading\|ok\|error, stage, error, version, pid, device, backend, gpu, vram_gb, profile, gpu_hint}`; when ok also `stems[], stem_model, text_model, output_dir, queued` |
| POST | `/prepare` | `{source_path, start?, end?}` | 202 + Job (`kind: "prepare"`). Pre-separates stems; duplicates merged |
| POST | `/plan` | `{prompt, bpm?, source_path?, start?, end?}` | Plan dict incl. `summary`, `runnable`, `problem`, `stem_fx`, `length_factor` (dry run, no audio). `bpm` is the DAW's tempo; with `source_path` the summary also says how long the result is |
| POST | `/jobs` | `{source_path, prompt, output_dir?, bpm?, start?, end?}` | 202 + Job |
| GET | `/jobs/{id}` | – | Job |
| DELETE | `/jobs/{id}` | – | Job (cancel requested) |
| POST | `/shutdown` | – | 202; the server exits (used by the plugin's Settings panel) |

`start` and `end` select part of the clip, in seconds; either can be left out
to mean the clip's own edge, and both left out means the whole clip (§4.2c).
Values past the clip are clamped. A selection that is entirely outside the clip
or under 0.1 s gets a 400.

**Startup.** The server binds its port first and loads the model in a
background thread. `/health` answers right away with `status: "loading"` and
a `stage` such as "Loading htdemucs_ft (first run downloads it)". Every other
endpoint returns 503 until the status is `ok`. A failed load sets
`status: "error"` with the message, and the server keeps running so the
plugin can show it.

**`stemprompt-server --detach`** starts the server in the background, log
written to `--log-file`. On Windows it gets a *hidden* console
(`CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP`), not `DETACHED_PROCESS`: a
process with no console at all pops up a visible terminal the first time it,
or a library it runs, needs one. Child processes inherit the hidden console.
Elsewhere it runs in its own session. It returns once the server is listening and does nothing if a
server is already running on that port. `launcher.py` never imports torch, so
this takes a second or two. The detached server outlives the plugin and FL.

`Job = {id, status, stage, progress, error, result_path, plan_summary, ...}`
`status ∈ queued | running | done | error | cancelled`

**Fail fast.** `/plan` answers `runnable: false` with a `problem` written for
musicians when this server can't run the prompt (for example, a free-text
query with no text model loaded); the plugin shows the problem and disables
Separate. `POST /jobs` parses the prompt and makes the same check before
queueing, so an unparseable *or* unrunnable prompt gets a 400 right away
instead of failing after the queue and the audio decode.

## 4. Backend

### 4.1 Planner (`planner.py`)

Rule-based so it is instant, offline and predictable. Output:

```python
Plan(keep_stems=[...],                     # subset of the Demucs stems
     add_queries=[Term(value, host, fx)],  # text queries to add
     remove_queries=[Term(value, host)],
     stem_fx={stem: (effect, ...)})        # effects on kept stems (§4.2b)
```

- **Effects first.** Each term loses its effect words before it is
  resolved (`fx.extract`, §4.2b): "chipmunk vocals" is the vocals stem with
  `chipmunk`. A term that is *only* effect words ("drums with reverb" splits
  into "drums" and "reverb") attaches to the item before it, or to the next
  item if nothing came before; if nothing is named at all ("chipmunk") it goes
  on everything kept. Effects on excluded items are ignored.
- **Key changes skip grouped drums.** A transposition (`pitch±N`) that reaches
  the drums through a group ("instrumental up 2 semitones", "beat", nothing
  named) leaves them alone; "drums up 2 semitones" pitches them. Character
  effects (chipmunk, deep) and tempo changes always include the drums.

- **Tokenizing.** The prompt is split on marker words. Exclude markers
  (`except, without, minus, no, but not, remove, mute, …`) switch to
  *exclude* mode. Include switches (`plus, with, keep, but keep, …`) switch
  back. Separators (`and , & /`) keep the current mode, so "no vocals and
  bass" excludes both.
- **Term resolution, in order:**
  1. Group alias: `everything`, `instrumental`/`karaoke` (= all − vocals),
     `beat`/`rhythm section` (= drums + bass)
  2. Stem synonym: `vox` → vocals, `percussion` → drums, …
  3. Otherwise it's a **free-text query**, routed to a *host stem* by keyword
     (`kick, hats` → drums; `808, sub` → bass; `pad, pluck, strings` →
     other; …). An unknown term searches the whole mix.
- **Simplifications:**
  - Only exclusions → start from the full mix.
  - An added query whose host stem is already kept is dropped, since that
    sound is already in the output.
  - A removal from a stem that isn't kept is dropped.
- Words for guitar/piano become stems with `htdemucs_6s`, and queries inside
  `other` with the 4-stem models.

Swap point: an LLM planner only has to return the same `Plan`. It's worth
adding for prompts like "the part that comes in at the drop".

### 4.2 Engine (`engine.py`)

`run` does the cheap checks first and decodes audio only when a step needs it:

1. **Validate.** The file exists and has a supported extension.
2. **Plan.** `parse_prompt` → Plan, then `Engine.problem(plan)`: can this
   server run it (text model loaded, Demucs loaded)? An unrunnable prompt
   fails here, before the file is read. `/plan` and `POST /jobs` use the same
   check (§3).
3. **Hash.** `sha1(file bytes)` for the cache key. The sample rate comes from
   the file header (`sf.info`), so nothing is decoded yet.
4. **Stems.** Skipped if the plan is pass-through or keeps every stem with no
   hosted query. Otherwise they come from the `StemCache`; on a miss the
   source is decoded, separated, fitted to the source's length and channel
   count, **made mixture-consistent**, and cached. A job on a clip whose
   stems are already cached never decodes it (the source is wrapped in
   `_LazyAudio`, which decodes at most once, on first use).
5. **Combine the fixed stems:**
   - all kept → the original mix (decoded now), with no separation artifacts
   - none kept → silence, then the queries below
   - else → `Σ kept`. Consistent stems sum to the mix, so this is the same
     as `mix − Σ dropped`; one rule covers both and there is no
     `residual_mode` any more.
6. **Queries.** `result ± QuerySeparator(host stem, or the mix for host-less
   additions, query)`. Host-less removals search the current result. Each
   estimate is cached per (file, host, query); a host-less removal's host
   key includes the plan summary, since what it searches depends on the
   plan. The source is decoded here only on a cache miss that needs the mix.
7. **Write** a **32-bit float WAV** with the same rate, channels and length
   as the source (tempo effects excepted, §4.2b), so the result lines up sample-for-sample when dropped at
   the clip's start. Float means summing and subtracting can't clip, and
   levels match the original. Name: `<source>__<prompt-slug>__<hash6>.wav`
   in the output dir. Every result gets a new name, so FL never plays a
   stale cached sample.

**Mixture consistency.** Demucs stems don't add up to the mix: `htdemucs_ft`
runs one model per stem and nothing ties them together, so part of the mix
is in no stem (or in two). `make_consistent` takes the residual
`mix − Σ stems` and adds an equal share to each stem, so the stems sum to the
mix exactly. Evaluated with `scripts/eval_separation.py` on six songs with
real stems (SDR averaged over all 14 kept-stem combinations), equal sharing
beat the old rule (`Σ kept`, or `mix − Σ dropped` when fewer stems were
dropped than kept) on every song: +0.2, +5.6, +0.1, +0.1 (a mastered,
limited mix), +0.3 and +0.1 dB. On the song with the largest residual,
single stems went from drums 5.2 / bass 14.0 / other 11.0 / vocals 7.5 dB to
11.7 / 17.5 / 13.7 / 11.9 dB.

**Cache.** `<cache>/<stem_key>/<sha1>/<stem>.npy` at the source rate, plus
`q_<hash>.npy` query estimates in the same folder.
`stem_key = <separator cache_id>_v<STEM_CACHE_VERSION>`; for Demucs,
`cache_id = demucs:<model>_shifts<n>_overlap<x>`, so switching quality
presets on the same model doesn't reuse stems made with other settings.
`STEM_CACHE_VERSION` (now 2: consistent stems) is bumped whenever cached
stems would come out differently for the same file and settings; old folders
are simply never read again. Every `.npy` is written to a `.tmp` file next to
it and renamed into place (`os.replace`), so a crash mid-write can't leave a
truncated file that breaks every later job on that clip.

Progress: reading the clip 2 %, stems 5–60 % (decode, then Demucs per
chunk), queries 60–95 %, writing 97 %, done 100 %. Every progress report is
also a cancellation point (§4.4b).

### 4.2b Effects (`fx.py`)

Creative effects named in the prompt, applied after separation. The engine
groups the kept stems by effect chain, sums each group, runs the chain once per
group and adds the groups up. Every kept stem with one chain (including
"chipmunk" on its own) runs on the original mix and skips Demucs. Hosted
removals ("chipmunk drums without the kick") happen *before* the effects, so
they cancel the sound the stem really contains; a host-less removal combined
with effects is refused by `problem()`. Added queries get their own chain.

Every effect except tempo keeps the clip's length and sample alignment, and
reverb tails stop at the end of the audio. Tempo effects change the length on
purpose. Parts all start at 0, the shorter ones are padded with silence, and
the result is as long as its longest part (`Plan.length_factor`), so "slowed
vocals and drums" keeps the drums in place. "At 150 bpm" assumes the clip is at
the DAW's tempo, which the plugin reads from the host and sends as `bpm`;
"from 140 to 150 bpm" overrides it. Effects
are cheap next to Demucs (about 3.5 s for pitch on a full song, about 1 s for
the rest), so their output isn't cached.

| Effect | Words (examples) | What it does |
|---|---|---|
| `slowed` / `spedup` | slowed, screwed / sped up, nightcore | tape-style 0.8x / 1.25x: pitch and tempo together |
| `speed<r>` | half time, double time, 75% speed, 10% faster, 1.5x slower | new tempo, same pitch (0.25x to 4x) |
| `bpm<a>to<b>` | at 150 bpm, from 140 to 150 bpm | new tempo, same pitch |
| `chipmunk` | chipmunk, helium, pitched up | +12 semitones, formants move with the pitch |
| `deep` | deep, demon, pitched down | −12 semitones, formants move with the pitch |
| `pitch±N` | up 3 semitones, down a whole step, up a fifth, an octave lower, -5 st | key change of ±N semitones (at most 24) |
| `telephone` | telephone, phone | 300–3400 Hz band-pass, light drive |
| `radio` | radio, megaphone, walkie talkie | 500–4500 Hz band-pass, more drive |
| `muffled` | muffled, underwater, behind a wall | 700 Hz low-pass |
| `lofi` | lo-fi, tape | 4 kHz low-pass, light drive, 10-bit, half rate |
| `bitcrush` | bitcrushed, 8-bit | 6-bit, quarter rate |
| `distorted` | distorted, overdriven, saturated, fuzz | tanh drive |
| `reverb` | reverb, wet, hall, spacey | synthetic 2.2 s room, 35 % wet |

A chain always runs in a fixed order (tempo, pitch, tone, then reverb), so the
word order doesn't matter. Tone effects bring the level back near the input's,
so "telephone vocals" isn't just quieter vocals.

Pitch and tempo (not tape) use Signalsmith Stretch through `python-stretch` (MIT, wheels for
Windows, macOS and Linux). Its output has the input's length with the latency
compensated (checked against a transient). A plain transpose moves the
formants with the pitch, which is the chipmunk/demon sound. A
formant-preserving shift ("same voice, higher") needs formant control the
binding doesn't expose yet; `pyworld` (MIT) is the candidate for vocals. The
filters are zero-phase (`sosfiltfilt`), and the reverb uses fixed seeds, so
the same prompt always gives the same file. No GPL code is involved
(Rubber Band and pedalboard were ruled out for that reason).

### 4.2c Processing part of a clip

A job with a region decodes, separates and writes only that part, so time and
memory follow the selection's length rather than the song's.

- **Context.** Separators do worse at the edges of what they are given, so
  `REGION_CONTEXT_S` (1 s) more is separated on each side where the clip has
  it, then cut off. The result is exactly the selection.
- **Cache.** A region's stems are stored in `<sha1>_<first>-<last>` (samples)
  next to the whole clip's `<sha1>`, whose format is unchanged. A lookup
  accepts any entry that contains the region: the whole clip, or a larger
  region. So narrowing a selection is instant; extending or moving it past what
  was separated is a new separation. Cached stems are memory-mapped, so only
  the needed part is read. Query estimates are cached per region.
- **Result.** It starts at the *selection's* start, not the clip's. The file
  name says where (`…__from-12.50s__…`) and so does the plugin's status line.
- **MP3.** Seeking into an MP3 returns some silence first, so MP3s are decoded
  from the beginning and cut. Other formats seek directly.

### 4.3 Separators

The `StemSeparator` and `QuerySeparator` protocols in `separators/base.py` are
the only things the engine depends on.

- **Demucs** (`demucs_sep.py`): low-level `get_model` + `apply_model` API
  (works on demucs 4.0.x from PyPI). Handles resampling to the model rate and
  mono↔stereo conversion, then converts back. Device is auto-picked:
  CUDA → MPS → CPU. Models: `htdemucs` (default, fast), `htdemucs_ft` (better,
  4× slower), `htdemucs_6s` (adds guitar/piano).
- **DeFormer** (`deformer_sep.py`), experimental and opt-in: 12 stems (drums,
  bass, vocals, piano, acoustic guitar, electric guitar, wind, pitched
  percussion, keys, sitar, sound effects, strings).
  - *License.* Code and weights are **CC-BY-NC 4.0: non-commercial use only**.
    They aren't in this repo or its dependencies. The server prints the
    install command if the package is missing; `--model deformer_s` downloads
    the weights (~185 MB) on first use, pinned to one revision.
  - *Prompts.* `guitar` means both guitar stems. The model has no "other", so
    `other` means the nine stems that aren't drums, bass or vocals.
    Free-text queries search inside the closest of the 12
    (`DEFORMER_HOST_KEYWORDS`).
  - *Cost.* `deformer_s` needs about 26 TFLOP per second of audio, against
    0.044 for `htdemucs` (counted with PyTorch's FLOP counter). A 4-minute
    song is ~6,300 TFLOP, so a GPU that peaks at 10.8 TFLOPS in fp32 (RX 6650
    XT) needs 10 minutes *at best*; expect several times that. On a CPU it
    takes hours. `deformer_m` is 3× heavier than `deformer_s`.
  - *Memory.* The released code decodes all 12 stems as one batch and ran out
    of memory on a 15 GB machine. `limit_memory` runs the same layers in
    slices, with the same output. There is no CPU fallback: running out of
    GPU memory is an error that suggests a Demucs model.
  - *Precision.* `--precision`: bf16 on NVIDIA, fp32 on ROCm (RDNA2 has no
    fast bf16). `fp16` is opt-in: faster on RDNA2 and half the temporary
    memory, but it can overflow, in which case the job fails with a message. On
    the real `deformer_s` weights with one synthetic full-scale clip, no layer
    output exceeded 804 (fp16's limit is 65,504).
  - *Cache.* 12 stems take three times the disk space of four: about 1 GB for
    a 4-minute stereo song at 44.1 kHz.
  - *Weak stems.* Pitched percussion and sound effects score near 0 dB in the
    paper: bells tend to land in keys, risers in drums.
  - **Not yet run on a GPU or on real music.** Checked so far: the real
    `deformer_s` weights on CPU, one 4 s synthetic clip. To compare it with Demucs on the same four
    stems: `python scripts/eval_separation.py songs --model deformer_s`.
    To compare speed, memory and sound as well, on a rented NVIDIA machine:
    `scripts/compare_on_gpu.sh songs user@host` (its header explains the
    folder layout and options). It also tests whether each model runs in 7 GB,
    which is a hint for an 8 GB card, not proof: ROCm allocates differently.
- **AudioSep** (`audiosep_sep.py`): 32 kHz mono model, run per channel to keep
  stereo. Not on PyPI: clone `Audio-AGI/AudioSep`, download its checkpoint,
  and start with `--text-backend audiosep --audiosep-root <clone>`.
  **Not yet exercised end-to-end.**
- **SAM Audio / others:** add a sibling adapter with the same
  `separate(audio, sr, query)` method and a `--text-backend` choice.

### 4.4 Jobs (`jobs.py`)

One worker thread. Separation already saturates the GPU or CPU, and two jobs
at once would also double VRAM use, so jobs run one at a time from a
**priority queue**:

- Priority 0, `separate`: the user pressed Separate.
- Priority 1, `prepare`: a clip was dropped. Duplicate prepares for a path
  already queued or running are merged.

A user job never waits behind a *queued* pre-separation, only behind one
that has already started. If that running prepare is for the same clip, the
user job then finds the stems cached and finishes in well under a second. Callers get snapshots of jobs, never live
objects. The last 100 finished jobs are kept in memory and older ones are
pruned. There is no persistence: a server restart forgets jobs, but cached
stems stay on disk.

Expected failures (`PlanError`, `SeparatorUnavailable`, `FileNotFoundError`:
a bad prompt, a missing model, a moved clip) are logged as one line with the
message the plugin shows. Anything else is a bug and is logged with its full
traceback.

### 4.4b Cancellation

Every progress report doubles as a cancellation point
(`engine._cancellable`). Demucs reports once per chunk, so Cancel stops a
running separation within a second or two even on CPU. Partial results are
never cached.

### 4.5 GPU performance

The server runs on NVIDIA (CUDA), AMD (ROCm; ROCm builds of PyTorch use the
same `torch.cuda` API, so no separate code path), Apple Silicon (MPS) or CPU.
For AMD RX 6000-series cards on Windows, see
[AMD_ROCM_WINDOWS.md](AMD_ROCM_WINDOWS.md). Run `backend/scripts/check_gpu.py`
to confirm any GPU actually runs the Demucs code path.

| Technique | Where | Effect |
|---|---|---|
| **Pre-separation on drop** | plugin → `POST /prepare` | Demucs runs while you type, so most jobs only combine cached stems (~instant) |
| **Quality presets by hardware** | `gpu.auto_profile` | NVIDIA ≥ 6 GB VRAM → `balanced` (`htdemucs_ft`); otherwise `fast` (`htdemucs`). Override with `--quality fast/balanced/best` |
| Model resident on the GPU | `DemucsSeparator.__init__` | Loaded and moved once; no per-job load cost |
| Warm-up at start | `DemucsSeparator.warmup` | CUDA init and cuDNN autotuning happen before the first real job |
| TF32 + `cudnn.benchmark` | `gpu.configure_torch` | ~1.5–2× faster convolutions and matmuls on RTX 30xx and newer, no audible change |
| Work stays on the device | `_separate_on` | Resampling (`julius`) and normalisation on GPU: one upload, one download |
| `torch.inference_mode` | both adapters | No autograd bookkeeping |
| Batched channels | AudioSep, unchunked | L/R processed in one forward pass instead of two |
| **Out-of-memory ladder** | `gpu.run_with_oom_fallback` | On CUDA OOM: retry with ½ then ¼ segment length, then CPU. The plugin shows the fallback in its status line. Matters because other GPU-heavy plugins in the project share VRAM |
| ROCm specifics | `gpu.configure_torch` | `cudnn.benchmark` off on ROCm: it makes MIOpen search kernels exhaustively for every new input length, which can take minutes |
| Real progress | `_chunk_progress` | Demucs ≥ 4.1 reports each finished chunk; the bar moves steadily instead of sitting at 5 % for a minute on CPU |
| CPU threads | `--threads` | Defaults to torch's choice (usually all physical cores); lower it to leave room for FL |
| Small-GPU guard | `auto_profile` | < 4 GB VRAM → 4 s segments from the start |
| AMD check | `gpu.amd_hint` | AMD GPU present but torch can't use it → the server logs a pointer to the ROCm guide, and the plugin footer shows "CPU mode: GPU not set up" |
| CUDA install check | `gpu.cuda_install_hint` | Plain `pip install torch` on Windows installs the **CPU-only** build. If `nvidia-smi` exists but torch can't see CUDA, the server prints the exact reinstall command |

Measured in CI (4 CPU cores, full-size htdemucs architecture): a 30 s
stereo clip in ~9.5 s, so ~1 min per 3-minute song on CPU with `fast`.

Rough expectations for a 3-minute stereo song on a recent mid-range NVIDIA
GPU (from published Demucs numbers, not measured here): `fast` ≈ 3–6 s,
`balanced` ≈ 12–25 s, `best` ≈ 2× balanced. CPU is typically 10–30× slower.
With pre-separation, the wait after pressing Separate is usually just the
text-query step (if any) plus writing the WAV.

The plugin's footer shows what the server is running on, e.g.
`GPU: NVIDIA GeForce RTX 4070 (12.0 GB) | htdemucs_ft`. If the server is on
CPU, it shows a warning instead.

Not done yet:
- fp16/bf16 autocast for Demucs. It could roughly halve VRAM and time, but
  needs a listening test for artifacts first.
- Splitting a long file into segments as a batch.
- Multi-GPU.

## 5. Plugin (JUCE 8, VST3)

### 5.1 Threads

| Thread | Does | Never does |
|---|---|---|
| Audio | `processBlock`: pass-through, plus mixing in the preview player | locks, HTTP, allocation, disk I/O |
| Message (UI) | editor, settings panel, `JobRunner::start/cancel`, preview start/stop | blocking HTTP |
| Processor `ThreadPool` (2) | `/prepare` on drop (waits for the server if it's starting), `/health` for the footer, `/plan` preview, start/stop from Settings | touch components (results go back through `callAsync` + `SafePointer`) |
| `JobRunner` | ensure server (launch if allowed, wait through loading) → submit → poll every 250 ms → DELETE on cancel | touch components |
| Preview `TimeSliceThread` | read-ahead for the preview file | – |

On unload, the processor sets `shuttingDown` and every background wait
checks it. The thread pool is the last member, so it's destroyed first and
waits for its jobs, which means the host can't unload the DLL under a
running task.

`JobRunner` keeps `JobStatus` behind a `CriticalSection` and calls
`sendChangeMessage()`, which JUCE delivers asynchronously on the message
thread to the editor's `ChangeListener`. The runner belongs to the
**processor**, so closing the plugin window doesn't stop a job. Reopening it
picks up the current status.

### 5.2 Components

- `ClipView(source)`: `FileDragAndDropTarget` for wav/aif/flac/ogg/mp3, with
  an `AudioThumbnail` waveform so you can confirm the right clip went in.
  A drop immediately sends `POST /prepare`.
- **Selecting a part** (source view): drag across the waveform to select, drag
  an edge to resize, drag the middle to slide the selection along the clip.
  Shift makes the drag ten times finer; double-click selects the whole clip
  again. The unselected part is dimmed and the label shows start, end and
  length. The selection is saved in the project, is reset by dropping another
  clip, and can't be changed while a job runs. Changing it cancels the
  pre-separation in progress and, after 700 ms without another change, starts
  one for the new selection.
- Prompt `TextEditor`: Enter submits. 350 ms after you stop typing, it calls
  `POST /plan` and shows "Will keep: …", so you see the interpretation before
  running anything. The line has room for two rows of text.
- `Separate` / `Cancel` button. **Separate is disabled** while `/plan` says
  the prompt can't be read (400) or can't run on this server
  (`runnable: false`); the interpretation line shows why, in red. Typing
  re-enables it until the next `/plan` answer. `/plan` isn't asked while a
  job runs, so a prompt edited during a job is checked when the job ends.
  Older servers that don't send `runnable` are treated as runnable, and the
  server still validates on submit either way. Cancel is always enabled.
- "Interpreted as: …" label: the server's `plan_summary`, so you can see how
  the prompt was read.
- `ProgressBar`: spinner while connecting or queued, then real progress.
  An error or cancel resets it to empty rather than leaving it half full.
- Status label (two rows): the job's stage, error or result.
- `ClipView(result)`: `mouseDrag` →
  `DragAndDropContainer::performExternalDragDropOfFiles`, plus a "Show in
  folder" button.
- **Play/Stop**: previews the result through the plugin's own output. The
  file is read ahead on a background thread, resampled to the host rate, and
  mixed on top of the slot's audio (which is silence when FL is stopped).
  While it plays, the status label shows "Previewing m:ss / m:ss through this
  mixer insert". FL's Smart Disable can stop calling the plugin when its
  input is silent. The processor counts `processBlock` calls; if the count
  stops moving for about half a second while a preview is on, the label says
  the preview is silent and to turn off Smart Disable or start playback.
  When the preview stops, the job status comes back.
- Footer: server state, polled every second while starting and every 10 s
  once ready. It shows "Server starting: <stage>", "GPU (ROCm): AMD Radeon RX
  6650 XT (8 GB) | htdemucs_ft", "CPU mode (8 threads) | htdemucs", or
  "Server not set up: open Settings".
- **Settings panel** (overlay):
  - Backend: read-only, shows which Python was found, or "Not installed"
    with the one command to run. There is no Python path setting
    (see "Finding the backend" below).
  - Quality, CPU threads, port, and "start the server automatically".
  - Start/restart, Stop and Open log buttons.


### 5.2b Server lifecycle from the plugin

1. **Opening the plugin** checks `/health`. If nothing answers and auto-start
   is on, it runs `<python> -m stemprompt.server --detach --port P --quality
   Q [--threads N] --log-file <log>` through `juce::ChildProcess` (Windows:
   `CREATE_NO_WINDOW`). The model then loads while you pick a clip.
2. **Pressing Separate** goes through `ServerControl::waitUntilReady`: it
   launches the server if needed (once), then shows "Server starting: …"
   until ready. Load failures come back with the server's message.
3. **Several plugin instances** share one server. A second launch sees the
   port answering and does nothing.
4. **The server stops by itself** (`lifetime.py`). The plugin launches it with
   `--exit-without-client 120 --idle-exit 600`. Every loaded plugin instance
   sends `POST /heartbeat` every 30 s, even with its window closed, so the server
   exits ~2 min after FL closes. It also exits after 10 min with no job queued
   or running, which frees the GPU mid-session; the footer then reads "Server
   asleep", and dropping a clip or pressing Separate starts it again (~10 s
   model load). A running job always keeps it alive. A server started by hand
   has both clocks off and runs until stopped (Settings, or `POST /shutdown`).

**Finding the backend.** The user never enters a Python path. The backend
registers itself: `stemprompt-server --register`, and also every server
start, writes `server.json` (`{python, version, backend_dir}`) into the
plugin's settings folder below (`registration.py`). The plugin reads it on
every launch attempt (`AppSettings::resolvePython`), so installing or
switching venvs takes effect without restarting FL. If there's no
registration, it falls back to the venvs the setup docs create:
`~/stems-engine/backend/.venv-rocm|.venv-cuda|.venv-cpu|.venv`, and the
community ROCm venv.

Machine-wide settings (`AppSettings`, a JUCE `PropertiesFile`) are stored at:
- Windows: `%APPDATA%\StemPrompt\StemPrompt.settings`
- macOS: `~/Library/Application Support/StemPrompt/`
- Linux: `~/.config/StemPrompt/`

The server log goes to `%LOCALAPPDATA%\StemPrompt\server.log` on Windows,
`~/Library/Logs/StemPrompt/server.log` on macOS, or
`~/.cache/stemprompt/server.log` on Linux.

### 5.3 State saved in the .flp

A `ValueTree` holding `sourcePath`, `prompt` and `resultPath`, saved through
`get/setStateInformation`. Server settings are machine-wide, not per project
(§5.2b). Audio isn't stored: the paths point
at files on disk.

## 6. FL Studio specifics and caveats

- **Getting audio in.** Dragging from FL's **Browser**, Windows Explorer or
  Edison's drag handle passes a real file path. Dragging a clip straight off
  the Playlist may not give a usable path (needs testing). If it doesn't, the
  workaround is the clip's sample in the Browser, or **Edison → drag**.
- **Edited clips.** The source is the whole file on disk. Trims, fades and
  stretching done in FL aren't applied. For those, consolidate or render the
  clip first, then drop the rendered file.
- **Getting audio out.** Dragging from the plugin onto the Playlist creates an
  audio clip. Dragging onto the Channel Rack creates a sampler channel.
  Results also stay in `~/Documents/StemPrompt`; add it to FL's Browser
  folders (*Options → File settings*).
- **Keyboard.** FL sends keystrokes to a focused plugin window. If typing
  triggers FL shortcuts, click the prompt box first. The
  `EDITOR_WANTS_KEYBOARD_FOCUS` flag is set.
- **Placement.** It's an effect (pass-through), so put it in any mixer slot.
  The plugin never changes the audio passing through it.

## 7. Build and run

Backend (NVIDIA GPU; install the CUDA build of torch **first**):
```bash
cd backend
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[demucs,dev]"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pytest                             # model-free tests (+ random-weight Demucs test)
stemprompt-server                  # auto: balanced on GPU; downloads htdemucs_ft (~320 MB) once
stemprompt-server --quality best   # slower, cleaner
stemprompt-server --segment 4      # cap VRAM if other GPU plugins need room
stemprompt-server --model htdemucs_6s --text-backend audiosep --audiosep-root ~/src/AudioSep
```

Plugin (Windows: VS 2022 Build Tools with the C++ workload, plus CMake;
`pip install cmake` in a venv works):
```bash
cd plugin
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
# copy build/StemPrompt_artefacts/Release/VST3/StemPrompt.vst3
#   to C:\Program Files\Common Files\VST3 (admin), then rescan plugins in FL
```

After installing the plugin, open it in FL: Settings opens on first run.
Run `stemprompt-server --register` once from the backend's venv; after that,
opening the plugin starts the server automatically. Nothing to configure in
the plugin.

Headless check of the plugin's job and server-control code:
```bash
cmake -B build -DSTEMPROMPT_BUILD_SMOKE_TEST=ON && cmake --build build --target stemprompt_smoke
# against a running server on 47800:
build/stemprompt_smoke_artefacts/Release/stemprompt_smoke loop.wav "drums without the kick"
# or let it launch one, like the plugin does:
build/stemprompt_smoke_artefacts/Release/stemprompt_smoke loop.wav "drums" 47800 --autostart
```
The selection maths has its own test, `build/stemprompt_region_test`, built by
the same option. The smoke test takes `--region <start> <end>` (seconds).

UI work without real models: `stemprompt-server --dev-fake-separators`
(hidden flag) serves sine-wave stand-ins instantly.

## 8. Next steps (in rough priority order)

1. Finish testing inside FL on Windows. Tested by the owner so far (RX 6650
   XT, ROCm): dragging clips in and results out (§6), GPU use, and server
   auto-start. Waiting for the owner's retest of this round's fixes:
   - no console window when the server auto-starts (hidden console, §3)
   - preview playback and its status line, including the Smart Disable
     message
   - Separate disabled for a prompt the server can't run
   - selecting part of a clip (§5.2)

   Then adjust `auto_profile`'s thresholds to the measured timings
   (`AMD_ROCM_WINDOWS.md`).
2. Exercise the AudioSep adapter end-to-end, then add a SAM Audio adapter and
   compare them on real material.
3. Decide whether DeFormer (§4.3) is worth its cost: run it on a GPU and
   compare it with `htdemucs_ft` using the eval script.
4. LLM planner fallback for prompts the rules can't parse. Show its plan
   before running.
5. A/B preview: toggle between the source and the result at the same
   position.

Done: server auto-start and settings panel (§5.2b), preview playback, live
prompt preview, mid-job cancellation (§4.4b), mixture-consistent stems and
the separation eval script (§4.2).
