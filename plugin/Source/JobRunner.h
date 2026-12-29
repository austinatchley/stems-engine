#pragma once

#include <juce_events/juce_events.h>
#include "BackendClient.h"
#include "AppSettings.h"
#include "ClipRegion.h"

struct JobStatus
{
    enum class State { idle, connecting, queued, running, done, error, cancelled };

    State state = State::idle;
    double progress = 0.0;      // 0..1
    juce::String jobId;
    juce::String stage;         // e.g. "Separating stems"
    juce::String planSummary;   // e.g. "keep: drums; remove: 'kick' (from drums)"
    juce::String error;
    juce::File resultFile;
    double sourceStart = 0.0;   // where the processed part begins in the clip (seconds)

    bool isBusy() const noexcept
    {
        return state == State::connecting || state == State::queued || state == State::running;
    }
};

// Owns one separation job at a time: submits it, polls the server, and
// broadcasts status changes (delivered asynchronously on the message thread).
// Lives in the processor so a job keeps running when the editor is closed.
class JobRunner : private juce::Thread,
                  public juce::ChangeBroadcaster
{
public:
    JobRunner();
    ~JobRunner() override;

    void setSettings (const AppSettings&);
    AppSettings getSettings() const;

    // Message thread. Returns false if a job is already running. `bpm` is the
    // host tempo (0 = unknown), for prompts like "at 150 bpm".
    bool start (const juce::File& source, const juce::String& prompt, double bpm = 0.0,
                ClipRegion region = {});
    void cancel();

    JobStatus getStatus() const;

private:
    void run() override;
    void setStatus (const JobStatus& s);
    static JobStatus fromJson (const juce::var& json);

    mutable juce::CriticalSection lock;
    JobStatus status;
    AppSettings settings;
    juce::File pendingSource;
    juce::String pendingPrompt;
    double pendingBpm = 0.0;
    ClipRegion pendingRegion;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (JobRunner)
};
