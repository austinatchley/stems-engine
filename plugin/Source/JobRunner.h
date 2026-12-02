#pragma once

#include <juce_events/juce_events.h>
#include "BackendClient.h"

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

    void setServerUrl (const juce::String& url);
    juce::String getServerUrl() const;

    // Message thread. Returns false if a job is already running.
    bool start (const juce::File& source, const juce::String& prompt);
    void cancel();

    JobStatus getStatus() const;

private:
    void run() override;
    void setStatus (const JobStatus& s);
    static JobStatus fromJson (const juce::var& json);

    mutable juce::CriticalSection lock;
    JobStatus status;
    juce::String serverUrl { "http://127.0.0.1:47800" };
    juce::File pendingSource;
    juce::String pendingPrompt;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (JobRunner)
};
