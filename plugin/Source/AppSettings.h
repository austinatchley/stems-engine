#pragma once

#include <juce_core/juce_core.h>

// Machine-wide settings, shared by every StemPrompt instance and project.
// Stored in the user's app-data folder. Per-project state (clip, prompt,
// result) lives in the processor instead.
//
// The Python to launch is never configured here: the backend registers itself
// (server.json, written by `stemprompt-server --register` and on every server
// start), and `python` is resolved from that on each use.
struct AppSettings
{
    juce::File python;               // resolved, not saved: see resolvePython()
    juce::String pythonSource;       // "registered" | "found" | "" (for display)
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

    // Folder holding the plugin's settings and the backend's server.json.
    static juce::File configDir();
    static juce::File registrationFile();

    // 1. server.json written by the backend; 2. the venvs the setup docs create.
    static juce::File resolvePython (juce::String* source = nullptr);
    static juce::File detectPython();

    bool operator== (const AppSettings& o) const
    {
        return quality == o.quality && threads == o.threads
            && port == o.port && autoStart == o.autoStart;
    }
    bool operator!= (const AppSettings& o) const { return ! (*this == o); }
};
