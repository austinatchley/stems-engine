#pragma once

#include <juce_core/juce_core.h>

// Machine-wide settings, shared by every StemPrompt instance and project
// (Python path, server options). Stored in the user's app-data folder.
// Per-project state (clip, prompt, result) lives in the processor instead.
struct AppSettings
{
    juce::File python;               // venv python that has stemprompt installed
    juce::String quality { "auto" }; // auto | fast | balanced | best
    int threads = 0;                 // 0 = server default
    int port = 47800;
    bool autoStart = true;

    juce::String serverUrl() const { return "http://127.0.0.1:" + juce::String (port); }
    bool canLaunch() const { return python.existsAsFile(); }

    // Same location the Python launcher uses by default.
    static juce::File logFile();

    static AppSettings load();
    void save() const;

    // Looks for the venvs the setup docs create (.venv-rocm, .venv-cpu, ...).
    static juce::File detectPython();

    bool operator== (const AppSettings& o) const
    {
        return python == o.python && quality == o.quality && threads == o.threads
            && port == o.port && autoStart == o.autoStart;
    }
    bool operator!= (const AppSettings& o) const { return ! (*this == o); }
};
