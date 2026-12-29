#pragma once

#include <juce_audio_utils/juce_audio_utils.h>
#include "ClipRegion.h"

// Shows an audio file as a waveform tile.
//   - Source mode: accepts files dragged in from FL's Browser / Edison / Explorer.
//     Drag on the waveform to select the part to process: drag its edges to
//     resize it, its middle to slide it, hold Shift for fine moves, and
//     double-click to go back to the whole clip.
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

    // Source mode: the selected part. Reset by setFile.
    void setRegion (ClipRegion);
    ClipRegion getRegion() const noexcept { return region; }
    std::function<void (ClipRegion)> onRegionChanged;  // when a drag ends

    // "1:02.35"
    static juce::String formatTime (double seconds);

    void setPlaceholder (const juce::String& text) { placeholder = text; repaint(); }

    std::function<void (const juce::File&)> onFileDropped;

    // Component
    void paint (juce::Graphics&) override;
    void mouseDown (const juce::MouseEvent&) override;
    void mouseDrag (const juce::MouseEvent&) override;
    void mouseUp (const juce::MouseEvent&) override;
    void mouseMove (const juce::MouseEvent&) override;
    void mouseDoubleClick (const juce::MouseEvent&) override;

    // FileDragAndDropTarget
    bool isInterestedInFileDrag (const juce::StringArray& files) override;
    void fileDragEnter (const juce::StringArray&, int, int) override;
    void fileDragExit (const juce::StringArray&) override;
    void filesDropped (const juce::StringArray& files, int, int) override;

    static bool isSupportedAudioFile (const juce::File&);

private:
    void changeListenerCallback (juce::ChangeBroadcaster*) override;

    bool canSelect() const;
    juce::Rectangle<int> waveArea() const;
    double secondsPerPixel() const;
    double xToTime (float x) const;
    float timeToX (double t) const;
    void paintRegion (juce::Graphics&);

    Mode mode;
    juce::AudioFormatManager& formats;
    juce::AudioThumbnail thumbnail;
    juce::File file;
    juce::String placeholder;
    bool dragHover = false;
    bool dragOutStarted = false;

    ClipRegion region, regionBeforeDrag;
    RegionDrag regionDrag;
    bool canDrag = false;    // the mouse went down while a selection was allowed
    bool selecting = false;
    float lastDragX = 0.0f;
    double dragTime = 0.0;  // where the drag is, in seconds; Shift slows it down

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ClipView)
};
