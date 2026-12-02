#include "ClipView.h"

namespace
{
    const juce::Colour bg       { 0xff1e2227 };
    const juce::Colour outline  { 0xff3a414a };
    const juce::Colour accent   { 0xffff9f1c };
    const juce::Colour wave     { 0xff7fc8f8 };
    const juce::Colour textDim  { 0xff8a939e };
}

ClipView::ClipView (Mode m, juce::AudioFormatManager& fm, juce::AudioThumbnailCache& cache)
    : mode (m), formats (fm), thumbnail (512, fm, cache)
{
    thumbnail.addChangeListener (this);
    placeholder = mode == Mode::source ? "Drag an audio clip here"
                                       : "Result appears here";
}

ClipView::~ClipView()
{
    thumbnail.removeChangeListener (this);
}

bool ClipView::isSupportedAudioFile (const juce::File& f)
{
    return f.existsAsFile()
        && f.hasFileExtension ("wav;aif;aiff;flac;ogg;mp3");
}

void ClipView::setFile (const juce::File& f)
{
    file = f;
    if (isSupportedAudioFile (f))
        thumbnail.setSource (new juce::FileInputSource (f));
    else
        thumbnail.clear();
    repaint();
}

void ClipView::changeListenerCallback (juce::ChangeBroadcaster*)
{
    repaint();  // thumbnail finished (partially) loading
}

void ClipView::paint (juce::Graphics& g)
{
    auto r = getLocalBounds().toFloat().reduced (1.0f);
    g.setColour (bg);
    g.fillRoundedRectangle (r, 6.0f);
    g.setColour (dragHover ? accent : outline);
    g.drawRoundedRectangle (r, 6.0f, dragHover ? 2.0f : 1.0f);

    auto area = getLocalBounds().reduced (10, 8);
    auto label = area.removeFromBottom (16);

    if (thumbnail.getTotalLength() > 0.0)
    {
        g.setColour (wave);
        thumbnail.drawChannels (g, area, 0.0, thumbnail.getTotalLength(), 1.0f);

        g.setColour (juce::Colours::white);
        g.setFont (juce::FontOptions (13.0f));
        g.drawFittedText (file.getFileName(), label, juce::Justification::centredLeft, 1);

        g.setColour (textDim);
        auto hint = mode == Mode::result ? "drag to Playlist  ->"
                                         : juce::String (thumbnail.getTotalLength(), 2) + " s";
        g.drawText (hint, label, juce::Justification::centredRight);
    }
    else
    {
        g.setColour (textDim);
        g.setFont (juce::FontOptions (14.0f));
        g.drawFittedText (placeholder, getLocalBounds(), juce::Justification::centred, 2);
    }
}

void ClipView::mouseDrag (const juce::MouseEvent& e)
{
    if (mode != Mode::result || dragOutStarted || ! file.existsAsFile())
        return;
    if (e.getDistanceFromDragStart() < 6)
        return;

    dragOutStarted = true;
    // Hands the file path to the host's native drag & drop. FL Studio accepts
    // this on the Playlist, Channel Rack, and mixer/sampler slots.
    juce::DragAndDropContainer::performExternalDragDropOfFiles (
        { file.getFullPathName() }, false, this, [this] { dragOutStarted = false; });
}

void ClipView::mouseUp (const juce::MouseEvent&)
{
    dragOutStarted = false;
}

bool ClipView::isInterestedInFileDrag (const juce::StringArray& files)
{
    return mode == Mode::source && files.size() == 1
        && isSupportedAudioFile (juce::File (files[0]));
}

void ClipView::fileDragEnter (const juce::StringArray&, int, int)
{
    dragHover = true;
    repaint();
}

void ClipView::fileDragExit (const juce::StringArray&)
{
    dragHover = false;
    repaint();
}

void ClipView::filesDropped (const juce::StringArray& files, int, int)
{
    dragHover = false;
    juce::File f (files[0]);
    setFile (f);
    if (onFileDropped)
        onFileDropped (f);
}
