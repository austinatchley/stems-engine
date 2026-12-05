#include "ServerControl.h"

namespace ServerControl
{

Health checkHealth (const AppSettings& s, int timeoutMs)
{
    Health h;
    auto r = BackendClient (s.serverUrl()).get ("/health", timeoutMs);
    if (r.status == 0)
        return h;
    h.reachable = true;
    h.json   = r.json;
    h.status = r.json.getProperty ("status", "").toString();
    h.stage  = r.json.getProperty ("stage", "").toString();
    if (r.json.getProperty ("error", {}).isString())
        h.error = r.json.getProperty ("error", {}).toString();
    return h;
}

juce::String notRunningMessage (const AppSettings& s)
{
    if (! s.canLaunch())
        return "StemPrompt's Python backend isn't installed for this user. Install it "
               "(see the setup guide), then run once: stemprompt-server --register";
    return "StemPrompt server isn't running at " + s.serverUrl()
         + ". Start it in Settings, or turn on auto-start.";
}

Result launch (const AppSettings& s)
{
    if (! s.canLaunch())
        return { false, notRunningMessage (s) };

    // Opening the window, dropping a clip and pressing Separate can each
    // launch. One launch at a time per FL process, and re-check after waiting:
    // the launch before this one has probably started the server already.
    static juce::CriticalSection launchLock;
    const juce::ScopedLock sl (launchLock);
    if (checkHealth (s, 1000).reachable)
        return { true, "already running" };

    juce::StringArray cmd { s.python.getFullPathName(), "-m", "stemprompt.server", "--detach",
                            "--port", juce::String (s.port),
                            "--quality", s.quality,
                            "--log-file", AppSettings::logFile().getFullPathName(),
                            // Stop by itself: ~2 min after FL closes (no heartbeats),
                            // or after 10 min with no separation. Relaunched on demand.
                            "--exit-without-client", "120",
                            "--idle-exit", "600" };
    if (s.threads > 0)
        cmd.addArray ({ "--threads", juce::String (s.threads) });

    juce::ChildProcess proc;
    if (! proc.start (cmd, juce::ChildProcess::wantStdOut | juce::ChildProcess::wantStdErr))
        return { false, "Couldn't run " + s.python.getFullPathName() };

    // The launcher returns once the server is listening (~2-10 s; it imports
    // FastAPI, binds, and loads the model afterwards in the background).
    if (! proc.waitForProcessToFinish (90'000))
    {
        proc.kill();
        return { false, "Server launch timed out. See " + AppSettings::logFile().getFullPathName() };
    }

    const auto output = proc.readAllProcessOutput().trim();
    const auto code = proc.getExitCode();
    if (code != 0)
    {
        // The most common cause: the selected Python doesn't have stemprompt installed.
        if (output.contains ("No module named"))
            return { false, "The selected Python doesn't have StemPrompt installed. Pick the "
                            "python.exe inside your stems-engine venv (see the setup docs).\n"
                            + output };
        return { false, "Server failed to start (exit " + juce::String (code) + "):\n" + output };
    }
    return { true, output };
}

Result shutdown (const AppSettings& s)
{
    auto r = BackendClient (s.serverUrl()).post ("/shutdown", juce::var (new juce::DynamicObject()), 2000);
    if (r.status == 0)
        return { true, "Server is not running." };
    if (! r.ok())
        return { false, r.error };

    for (int i = 0; i < 40; ++i)  // wait for the port to close (up to ~10 s)
    {
        juce::Thread::sleep (250);
        if (! checkHealth (s, 500).reachable)
            return { true, "Server stopped." };
    }
    return { false, "Server is still running after shutdown request." };
}

Result waitUntilReady (const AppSettings& s,
                       std::function<void (const juce::String&)> onStage,
                       std::function<bool()> shouldStop,
                       bool allowLaunch)
{
    auto stage = [&] (const juce::String& msg) { if (onStage) onStage (msg); };
    bool launched = false;

    while (! (shouldStop && shouldStop()))
    {
        const auto h = checkHealth (s);

        if (h.ready())
            return { true, {} };

        if (! h.reachable)
        {
            if (launched || ! allowLaunch || ! s.autoStart || ! s.canLaunch())
                return { false, launched ? "Server stopped during startup. See "
                                               + AppSettings::logFile().getFullPathName()
                                         : notRunningMessage (s) };
            stage ("Starting server");
            launched = true;
            if (auto r = launch (s); ! r.ok)
                return r;
            continue;
        }

        if (h.status == "error")
            return { false, "Server failed to start: " + h.error };

        stage ("Server starting: " + (h.stage.isNotEmpty() ? h.stage : juce::String ("loading")));
        for (int i = 0; i < 4 && ! (shouldStop && shouldStop()); ++i)
            juce::Thread::sleep (125);
    }
    return { false, "Cancelled" };
}

} // namespace ServerControl
