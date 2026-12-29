#include "JobRunner.h"
#include "ServerControl.h"

JobRunner::JobRunner() : juce::Thread ("StemPrompt job") {}

JobRunner::~JobRunner()
{
    stopThread (4000);
}

void JobRunner::setSettings (const AppSettings& s)
{
    const juce::ScopedLock sl (lock);
    settings = s;
}

AppSettings JobRunner::getSettings() const
{
    const juce::ScopedLock sl (lock);
    return settings;
}

bool JobRunner::start (const juce::File& source, const juce::String& prompt, double bpm,
                       ClipRegion region)
{
    if (isThreadRunning())
    {
        if (getStatus().isBusy())
            return false;
        stopThread (1000);  // previous run finished, thread is just winding down
    }

    {
        const juce::ScopedLock sl (lock);
        pendingSource = source;
        pendingPrompt = prompt;
        pendingBpm = bpm;
        pendingRegion = region;
    }

    JobStatus s;
    s.state = JobStatus::State::connecting;
    s.stage = "Connecting";
    setStatus (s);
    startThread();
    return true;
}

void JobRunner::cancel()
{
    signalThreadShouldExit();
    notify();  // wake the polling wait() immediately
}

JobStatus JobRunner::getStatus() const
{
    const juce::ScopedLock sl (lock);
    return status;
}

void JobRunner::setStatus (const JobStatus& s)
{
    {
        const juce::ScopedLock sl (lock);
        status = s;
    }
    sendChangeMessage();
}

JobStatus JobRunner::fromJson (const juce::var& j)
{
    using State = JobStatus::State;
    JobStatus s;
    const auto st = j.getProperty ("status", "").toString();
    s.state = st == "queued"    ? State::queued
            : st == "running"   ? State::running
            : st == "done"      ? State::done
            : st == "cancelled" ? State::cancelled
                                : State::error;
    s.jobId       = j.getProperty ("id", "").toString();
    s.progress    = (double) j.getProperty ("progress", 0.0);
    s.stage       = j.getProperty ("stage", "").toString();
    s.planSummary = j.getProperty ("plan_summary", "").toString();
    if (j.getProperty ("error", {}).isString())
        s.error = j.getProperty ("error", {}).toString();
    if (j.getProperty ("result_path", {}).isString())
        s.resultFile = juce::File (j.getProperty ("result_path", {}).toString());
    if (j.getProperty ("start", {}).isDouble() || j.getProperty ("start", {}).isInt())
        s.sourceStart = (double) j.getProperty ("start", 0.0);
    if (st.isEmpty())
        s.error = "Malformed response from server";
    return s;
}

void JobRunner::run()
{
    juce::File source;
    juce::String prompt;
    double bpm = 0.0;
    ClipRegion region;
    {
        const juce::ScopedLock sl (lock);
        source = pendingSource;
        prompt = pendingPrompt;
        bpm = pendingBpm;
        region = pendingRegion;
    }

    auto cfg = getSettings();
    cfg.python = AppSettings::resolvePython (&cfg.pythonSource);
    BackendClient client (cfg.serverUrl());
    auto fail = [this] (const juce::String& msg)
    {
        JobStatus s;
        s.state = JobStatus::State::error;
        s.error = msg;
        setStatus (s);
    };

    // Starts the server if needed and waits through model loading, showing
    // "Server starting: ..." in the plugin meanwhile.
    auto ready = ServerControl::waitUntilReady (
        cfg,
        [this] (const juce::String& stage)
        {
            JobStatus s;
            s.state = JobStatus::State::connecting;
            s.stage = stage;
            setStatus (s);
        },
        [this] { return threadShouldExit(); },
        true);

    if (threadShouldExit())
    {
        JobStatus s;
        s.state = JobStatus::State::cancelled;
        s.stage = "Cancelled";
        return setStatus (s);
    }
    if (! ready.ok)
        return fail (ready.message);

    auto body = std::make_unique<juce::DynamicObject>();
    body->setProperty ("source_path", source.getFullPathName());
    body->setProperty ("prompt", prompt);
    if (bpm > 0.0)
        body->setProperty ("bpm", bpm);
    if (! region.isWhole())
    {
        body->setProperty ("start", region.start);
        body->setProperty ("end", region.end);
    }
    auto submitted = client.post ("/jobs", juce::var (body.release()));
    if (! submitted.ok())
        return fail (submitted.error);

    auto current = fromJson (submitted.json);
    setStatus (current);

    while (! threadShouldExit())
    {
        wait (250);
        if (threadShouldExit())
            break;

        auto r = client.get ("/jobs/" + current.jobId);
        if (! r.ok())
            return fail (r.error);

        current = fromJson (r.json);
        setStatus (current);
        if (! current.isBusy())
            return;
    }

    // Cancelled by the user (or the plugin is being destroyed).
    client.del ("/jobs/" + current.jobId);
    current.state = JobStatus::State::cancelled;
    current.stage = "Cancelled";
    setStatus (current);
}
