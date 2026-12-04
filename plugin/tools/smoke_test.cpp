// Headless check of the plugin's JobRunner + ServerControl against a real server.
//
//   stemprompt_smoke <audio file> "<prompt>" [port] [python]
//
// With [python], auto-start is on: if no server is listening on [port], the
// runner launches `<python> -m stemprompt.server --detach` exactly like the
// plugin does, waits for the model to load, then runs the job.
// server yourself with --dev-fake-separators.
#include <juce_events/juce_events.h>
#include "../Source/JobRunner.h"

int main (int argc, char** argv)
{
    if (argc < 3)
    {
        std::cerr << "usage: stemprompt_smoke <audio file> \"<prompt>\" [port] [python]\n";
        return 2;
    }
    juce::ScopedJuceInitialiser_GUI init;  // message manager for ChangeBroadcaster

    AppSettings cfg;
    cfg.port = argc > 3 ? juce::String (argv[3]).getIntValue() : 47800;
    cfg.python = argc > 4 ? juce::File (juce::String::fromUTF8 (argv[4])) : juce::File();
    cfg.autoStart = cfg.python.existsAsFile();

    JobRunner runner;
    runner.setSettings (cfg);
    runner.start (juce::File (juce::String::fromUTF8 (argv[1])), juce::String::fromUTF8 (argv[2]));

    JobStatus s;
    juce::String lastLine;
    for (int i = 0; i < 4 * 600; ++i)  // up to 10 minutes
    {
        juce::Thread::sleep (250);  // status is polled; change messages are not needed here
        s = runner.getStatus();
        const auto line = "  [" + juce::String (juce::roundToInt (s.progress * 100.0)) + "%] " + s.stage;
        if (line != lastLine)
            std::cout << line << "\n";
        lastLine = line;
        if (! s.isBusy())
            break;
    }

    if (s.state != JobStatus::State::done)
    {
        std::cerr << "FAILED: " << s.error << "\n";
        return 1;
    }
    std::cout << "plan:   " << s.planSummary << "\nresult: " << s.resultFile.getFullPathName() << "\n";
    return 0;
}
