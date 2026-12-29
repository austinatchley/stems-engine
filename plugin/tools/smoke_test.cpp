// Headless check of the plugin's JobRunner + ServerControl against a real server.
//
//   stemprompt_smoke <audio file> "<prompt>" [port] [--autostart] [--region <start> <end>]
//
// With --autostart, if no server is listening on [port], the runner launches
// the backend exactly like the plugin does: it finds Python through the
// backend's registration (server.json from `stemprompt-server --register`),
// runs `<python> -m stemprompt.server --detach`, waits for the model to load,
// then runs the job.
// server yourself with --dev-fake-separators.
#include <juce_events/juce_events.h>
#include "../Source/JobRunner.h"

int main (int argc, char** argv)
{
    if (argc < 3)
    {
        std::cerr << "usage: stemprompt_smoke <audio file> \"<prompt>\" [port] [--autostart]"
                     " [--region <start> <end>]\n";
        return 2;
    }
    juce::ScopedJuceInitialiser_GUI init;  // message manager for ChangeBroadcaster

    AppSettings cfg;
    cfg.port = argc > 3 ? juce::String (argv[3]).getIntValue() : 47800;
    cfg.autoStart = false;
    ClipRegion region;
    for (int i = 4; i < argc; ++i)
    {
        const juce::String arg (argv[i]);
        if (arg == "--autostart")
            cfg.autoStart = true;
        else if (arg == "--region" && i + 2 < argc)
            region = { juce::String (argv[i + 1]).getDoubleValue(),
                       juce::String (argv[i + 2]).getDoubleValue() };
    }

    JobRunner runner;
    runner.setSettings (cfg);
    runner.start (juce::File (juce::String::fromUTF8 (argv[1])), juce::String::fromUTF8 (argv[2]),
                  0.0, region);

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
