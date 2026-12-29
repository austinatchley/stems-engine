# StemPrompt

Text-prompted stem separation for FL Studio (and any VST3 host).
Drag a clip into the plugin, type `drums without the kick`, drag one WAV back out.
Only need a few bars? Drag across the waveform to process just that part.

- `backend/`: Python server (FastAPI, Demucs, optional AudioSep for free-text queries)
- `plugin/`: JUCE 8 VST3 / Standalone
- `docs/DESIGN.md`: low-level design, API, threading, FL Studio caveats
- `docs/AMD_ROCM_WINDOWS.md`: running on an AMD GPU (RX 6000 series) on Windows

Quick start:

```bash
cd backend && python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[demucs,dev]"       # AMD GPU on Windows: follow docs/AMD_ROCM_WINDOWS.md instead
cd ../plugin && cmake -B build && cmake --build build --config Release
```

Then register the backend once (from the same venv) and open the plugin:

```bash
stemprompt-server --register   # tells the plugin where Python is; nothing to set in the plugin
```

The plugin starts the server by itself from then on.

### Building the plugin on Windows

Needs **Visual Studio 2022 Build Tools** with the *Desktop development with
C++* workload, and **CMake** (3.22+). If CMake isn't installed, a Python venv
works: `pip install cmake`. From a new terminal (so it sees the new tools):

```powershell
cd plugin
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

The first configure downloads JUCE. Then copy
`build\StemPrompt_artefacts\Release\VST3\StemPrompt.vst3` (a folder) to
`C:\Program Files\Common Files\VST3`. That needs an administrator terminal
or Explorer's admin prompt. Rescan plugins in FL and add StemPrompt to a mixer
insert.

Example prompts: `vocals`, `drums and bass`, `instrumental`, `no vocals and bass`,
`everything without drums plus vocals`, `drums minus the hi-hats` (needs a text model),
`vocals and the pluck synth` (needs a text model).

Add effects in the same prompt: `chipmunk vocals`, `deep vocals`, `vocals up 3 semitones`,
`telephone vocals and drums`, `drums with reverb`, `lo-fi instrumental`,
`drums and distorted bass`. These keep the clip's length, so the result still lines up.

Change the key or tempo: `instrumental up 2 semitones` (the drums stay unpitched),
`vocals down a fourth`, `slowed vocals with reverb`, `drums at half time`,
`everything at 150 bpm` (from your project's tempo) or `from 140 to 150 bpm`.
Tempo changes make the result longer or shorter; the plugin says by how much.
The full list is in `docs/DESIGN.md` §4.2b.
