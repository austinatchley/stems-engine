// Headless check of the plugin's JobRunner/BackendClient against a running server.
// Usage: stemprompt_smoke <audio file> "<prompt>" [server url]
#include <juce_events/juce_events.h>
#include "../Source/JobRunner.h"

int main (int argc, char** argv)
{
    if (argc < 3)
    {
        std::cerr << "usage: stemprompt_smoke <audio file> \"<prompt>\" [server url]\n";
        return 2;
    }
    juce::ScopedJuceInitialiser_GUI init;  // message manager for ChangeBroadcaster
    JobRunner runner;
    if (argc > 3)
        runner.setServerUrl (argv[3]);

    runner.start (juce::File (juce::String::fromUTF8 (argv[1])), juce::String::fromUTF8 (argv[2]));

    JobStatus s;
    for (int i = 0; i < 2400; ++i)  // up to 10 minutes
    {
        juce::Thread::sleep (250);  // status is polled; change messages are not needed here
        s = runner.getStatus();
        std::cout << "  [" << juce::String (s.progress * 100.0, 0) << "%] " << s.stage << "\n";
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
