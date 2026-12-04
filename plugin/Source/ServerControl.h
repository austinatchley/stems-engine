#pragma once

#include "AppSettings.h"
#include "BackendClient.h"

// Starting, checking and stopping the Python server. All functions block:
// call them from a background thread only.
namespace ServerControl
{
    struct Health
    {
        bool reachable = false;
        juce::String status;   // "loading" | "ok" | "error"
        juce::String stage;    // e.g. "Loading htdemucs_ft (first run downloads it)"
        juce::String error;
        juce::var json;

        bool ready() const noexcept { return reachable && status == "ok"; }
    };

    struct Result
    {
        bool ok = false;
        juce::String message;
    };

    Health checkHealth (const AppSettings&, int timeoutMs = 1500);

    // Runs `<python> -m stemprompt.server --detach ...`. Returns once the server
    // is listening (it may still be loading its model) or the launch failed.
    Result launch (const AppSettings&);

    Result shutdown (const AppSettings&);

    // Waits until the server reports "ok". Launches it (at most once) if it
    // isn't running and settings allow. `onStage` gets human-readable
    // progress ("Starting server", "Server starting: Loading ..."). Returns
    // early with ok=false when shouldStop() turns true.
    Result waitUntilReady (const AppSettings&,
                           std::function<void (const juce::String&)> onStage,
                           std::function<bool()> shouldStop,
                           bool allowLaunch);

    juce::String notRunningMessage (const AppSettings&);
}
