#pragma once

#include <juce_audio_utils/juce_audio_utils.h>
#include "PluginProcessor.h"
#include "ClipView.h"
#include "SettingsPanel.h"
#include "ServerControl.h"

class StemPromptEditor : public juce::AudioProcessorEditor,
                         private juce::ChangeListener,
                         private juce::Timer
{
public:
    explicit StemPromptEditor (StemPromptProcessor&);
    ~StemPromptEditor() override;

    void paint (juce::Graphics&) override;
    void resized() override;

private:
    void changeListenerCallback (juce::ChangeBroadcaster*) override;
    void timerCallback() override;

    void startOrCancel();
    void refreshFromStatus();
    void checkServer (bool launchIfNeeded = false);
    void showServerInfo (const ServerControl::Health&);
    void schedulePlanPreview();
    void requestPlanPreview (int generation);
    void showSettings (bool show);

    StemPromptProcessor& processor;

    juce::AudioFormatManager formatManager;
    juce::AudioThumbnailCache thumbCache { 4 };

    juce::Label title { {}, "StemPrompt" };
    juce::TextButton settingsButton { "Settings" };
    ClipView sourceView { ClipView::Mode::source, formatManager, thumbCache };
    juce::TextEditor promptBox;
    juce::TextButton runButton { "Separate" };
    juce::Label interpretation;
    double progressValue = 0.0;
    juce::ProgressBar progressBar { progressValue };
    juce::Label statusLabel;
    ClipView resultView { ClipView::Mode::result, formatManager, thumbCache };
    juce::TextButton playButton { "Play" };
    juce::TextButton revealButton { "Show in folder" };
    juce::Label serverLabel;
    SettingsPanel settingsPanel { processor };

    bool serverReady = false;
    bool healthInFlight = false;
    int ticks = 0;
    int planGeneration = 0;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StemPromptEditor)
};
