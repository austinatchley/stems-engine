#pragma once

#include <juce_gui_extra/juce_gui_extra.h>
#include "PluginProcessor.h"

// Overlay inside the editor: quality, threads, port, auto-start, and server
// start/stop. Changes are saved machine-wide (all projects). Which Python runs
// the server is not a setting: the backend registers itself (see AppSettings),
// and this panel only shows what was found.
class SettingsPanel : public juce::Component
{
public:
    explicit SettingsPanel (StemPromptProcessor&);

    std::function<void()> onClose;

    void refreshFromSettings();
    void paint (juce::Graphics&) override;
    void resized() override;

private:
    AppSettings collect() const;
    void applyAndClose();
    void setStatus (const juce::String& text, bool isError = false);
    void runServerAction (bool restart);
    void stopServer();

    StemPromptProcessor& processor;

    juce::Label heading { {}, "Settings" };
    juce::Label backendLabel { {}, "Backend" };
    juce::Label backendInfo;

    juce::Label qualityLabel { {}, "Quality" };
    juce::ComboBox qualityBox;
    juce::Label threadsLabel { {}, "CPU threads" };
    juce::ComboBox threadsBox;
    juce::Label portLabel { {}, "Port" };
    juce::TextEditor portBox;
    juce::ToggleButton autoStartToggle { "Start the server automatically" };

    juce::TextButton startButton { "Start / restart server" }, stopButton { "Stop server" },
                     logButton { "Open log" }, doneButton { "Done" };
    juce::Label statusLabel;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (SettingsPanel)
};
