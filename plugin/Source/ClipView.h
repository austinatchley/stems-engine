#pragma once

#include <juce_audio_utils/juce_audio_utils.h>

// Shows an audio file as a waveform tile.
//   - Source mode: accepts files dragged in from FL's Browser / Edison / Explorer.
//   - Result mode: can be dragged out onto FL's Playlist or Channel Rack.
class ClipView : public juce::Component,
                 public juce::FileDragAndDropTarget,
                 private juce::ChangeListener
{
public:
    enum class Mode { source, result };

    ClipView (Mode, juce::AudioFormatManager&, juce::AudioThumbnailCache&);
    ~ClipView() override;

    void setFile (const juce::File&);
    const juce::File& getFile() const noexcept { return file; }

    void setPlaceholder (const juce::String& text) { placeholder = text; repaint(); }

    std::function<void (const juce::File&)> onFileDropped;

    // Component
    void paint (juce::Graphics&) override;
    void mouseDrag (const juce::MouseEvent&) override;
    void mouseUp (const juce::MouseEvent&) override;

    // FileDragAndDropTarget
    bool isInterestedInFileDrag (const juce::StringArray& files) override;
    void fileDragEnter (const juce::StringArray&, int, int) override;
    void fileDragExit (const juce::StringArray&) override;
    void filesDropped (const juce::StringArray& files, int, int) override;

    static bool isSupportedAudioFile (const juce::File&);

private:
    void changeListenerCallback (juce::ChangeBroadcaster*) override;

    Mode mode;
    juce::AudioFormatManager& formats;
    juce::AudioThumbnail thumbnail;
    juce::File file;
    juce::String placeholder;
    bool dragHover = false;
    bool dragOutStarted = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ClipView)
};
