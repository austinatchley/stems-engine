# StemPrompt

Text-prompted stem separation for FL Studio (and any VST3 host).
Drag a clip into the plugin, type `drums without the kick`, drag one WAV back out.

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

Example prompts: `vocals`, `drums and bass`, `instrumental`, `no vocals and bass`,
`everything without drums plus vocals`, `drums minus the hi-hats` (needs a text model),
`vocals and the pluck synth` (needs a text model).
