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
    void updateRunButton();
    void showPreviewStatus();
    void regionChanged (ClipRegion);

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
    int regionGeneration = 0;        // debounces pre-separation while selecting
    bool planBlocked = false;        // /plan said the server can't run this prompt
    bool planCheckPending = false;   // prompt changed while a job ran; /plan not asked yet
    juce::uint32 lastBlocks = 0;     // preview: processBlock count at the last tick
    int stalledTicks = 0;            // preview: ticks without a processBlock call
    bool previewStatusShown = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StemPromptEditor)
};
