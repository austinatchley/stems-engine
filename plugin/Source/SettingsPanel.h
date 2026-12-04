#pragma once

#include <juce_gui_extra/juce_gui_extra.h>
#include "PluginProcessor.h"

// Overlay inside the editor: Python path, quality, threads, port, auto-start,
// and server start/stop. Changes are saved machine-wide (all projects).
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
    std::unique_ptr<juce::FileChooser> chooser;

    juce::Label heading { {}, "Settings" };
    juce::Label pythonLabel { {}, "Python" };
    juce::TextEditor pythonBox;
    juce::TextButton browseButton { "Browse..." }, detectButton { "Detect" };
    juce::Label pythonHint;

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
