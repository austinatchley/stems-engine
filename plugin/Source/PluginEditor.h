#pragma once

#include <juce_audio_utils/juce_audio_utils.h>
#include "PluginProcessor.h"
#include "ClipView.h"

class StemPromptEditor : public juce::AudioProcessorEditor,
                         private juce::ChangeListener
{
public:
    explicit StemPromptEditor (StemPromptProcessor&);
    ~StemPromptEditor() override;

    void paint (juce::Graphics&) override;
    void resized() override;

private:
    void changeListenerCallback (juce::ChangeBroadcaster*) override;
    void startOrCancel();
    void refreshFromStatus();
    void prepareInBackground (const juce::File&);
    void checkServer();
    void showServerInfo (const BackendClient::Response&);

    StemPromptProcessor& processor;

    juce::AudioFormatManager formatManager;
    juce::AudioThumbnailCache thumbCache { 4 };

    juce::Label title { {}, "StemPrompt" };
    ClipView sourceView { ClipView::Mode::source, formatManager, thumbCache };
    juce::TextEditor promptBox;
    juce::TextButton runButton { "Separate" };
    juce::Label interpretation;
    double progressValue = 0.0;
    juce::ProgressBar progressBar { progressValue };
    juce::Label statusLabel;
    ClipView resultView { ClipView::Mode::result, formatManager, thumbCache };
    juce::TextButton revealButton { "Show in folder" };
    juce::Label serverLabel;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StemPromptEditor)
};
