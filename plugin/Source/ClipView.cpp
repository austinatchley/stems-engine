#include "ClipView.h"

namespace
{
    const juce::Colour bg       { 0xff1e2227 };
    const juce::Colour outline  { 0xff3a414a };
    const juce::Colour accent   { 0xffff9f1c };
    const juce::Colour wave     { 0xff7fc8f8 };
    const juce::Colour textDim  { 0xff8a939e };

    constexpr float edgePixels = 6.0f;  // how close to an edge counts as on it
    constexpr double fineDrag = 0.1;    // Shift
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
    region = {};
    selecting = canDrag = false;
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

    auto area = waveArea();
    auto label = getLocalBounds().reduced (10, 8).removeFromBottom (16);

    if (thumbnail.getTotalLength() > 0.0)
    {
        g.setColour (wave);
        thumbnail.drawChannels (g, area, 0.0, thumbnail.getTotalLength(), 1.0f);
        if (canSelect() && ! region.isWhole())
            paintRegion (g);

        g.setColour (juce::Colours::white);
        g.setFont (juce::FontOptions (13.0f));
        const auto hint = mode == Mode::result ? juce::String ("drag to Playlist  ->")
                        : region.isWhole()
                            ? formatTime (thumbnail.getTotalLength()) + "  |  drag to select a part"
                            : formatTime (region.start) + " - " + formatTime (region.end)
                                  + "  (" + juce::String (region.length(), 2) + " s)";
        const auto hintArea = label.removeFromRight (label.getWidth() / 2);
        g.drawFittedText (file.getFileName(), label, juce::Justification::centredLeft, 1);
        g.setColour (region.isWhole() ? textDim : accent);
        g.drawFittedText (hint, hintArea, juce::Justification::centredRight, 1);
    }
    else
    {
        g.setColour (textDim);
        g.setFont (juce::FontOptions (14.0f));
        g.drawFittedText (placeholder, getLocalBounds(), juce::Justification::centred, 2);
    }
}

// ------------------------------------------------------------------ selecting a part

juce::String ClipView::formatTime (double seconds)
{
    const auto hundredths = (juce::int64) std::llround (juce::jmax (0.0, seconds) * 100.0);
    return juce::String (hundredths / 6000) + ":"
         + juce::String (hundredths / 100 % 60).paddedLeft ('0', 2) + "."
         + juce::String (hundredths % 100).paddedLeft ('0', 2);
}

void ClipView::setRegion (ClipRegion r)
{
    region = r;
    repaint();
}

bool ClipView::canSelect() const
{
    return mode == Mode::source && thumbnail.getTotalLength() > 0.0;
}

juce::Rectangle<int> ClipView::waveArea() const
{
    return getLocalBounds().reduced (10, 8).withTrimmedBottom (16);
}

double ClipView::secondsPerPixel() const
{
    return thumbnail.getTotalLength() / juce::jmax (1, waveArea().getWidth());
}

double ClipView::xToTime (float x) const
{
    return (x - (float) waveArea().getX()) * secondsPerPixel();
}

float ClipView::timeToX (double t) const
{
    return (float) waveArea().getX() + (float) (t / secondsPerPixel());
}

void ClipView::paintRegion (juce::Graphics& g)
{
    const auto area = waveArea().toFloat();
    const float x1 = juce::jlimit (area.getX(), area.getRight(), timeToX (region.start));
    const float x2 = juce::jlimit (area.getX(), area.getRight(), timeToX (region.end));

    g.setColour (bg.withAlpha (0.75f));  // dim what won't be processed
    g.fillRect (area.withRight (x1));
    g.fillRect (area.withLeft (x2));

    g.setColour (accent.withAlpha (0.12f));
    g.fillRect (area.withLeft (x1).withRight (x2));
    g.setColour (accent);
    for (const float x : { x1, x2 })
    {
        g.fillRect (x - 1.0f, area.getY(), 2.0f, area.getHeight());
        g.fillRoundedRectangle (x - 3.0f, area.getCentreY() - 9.0f, 6.0f, 18.0f, 2.0f);
    }
}

void ClipView::mouseDown (const juce::MouseEvent& e)
{
    canDrag = canSelect() && isEnabled();  // JUCE sends clicks to disabled components too
    if (! canDrag || ! e.mods.isLeftButtonDown())
        return;
    regionBeforeDrag = region;
    dragTime = xToTime (e.position.x);
    lastDragX = e.position.x;
    regionDrag = RegionDrag (region, thumbnail.getTotalLength(), dragTime,
                             edgePixels * secondsPerPixel());
}

void ClipView::mouseMove (const juce::MouseEvent& e)
{
    using Part = RegionDrag::Part;
    if (! canSelect() || ! isEnabled())
        return setMouseCursor (juce::MouseCursor::NormalCursor);
    const auto part = RegionDrag::hitTest (region, thumbnail.getTotalLength(),
                                           xToTime (e.position.x), edgePixels * secondsPerPixel());
    setMouseCursor (part == Part::body    ? juce::MouseCursor::DraggingHandCursor
                  : part == Part::outside ? juce::MouseCursor::IBeamCursor
                                          : juce::MouseCursor::LeftRightResizeCursor);
}

void ClipView::mouseDoubleClick (const juce::MouseEvent&)
{
    if (! canSelect() || ! isEnabled() || region.isWhole())
        return;
    setRegion ({});
    if (onRegionChanged)
        onRegionChanged (region);
}

void ClipView::mouseDrag (const juce::MouseEvent& e)
{
    if (canDrag && canSelect() && e.mods.isLeftButtonDown())
    {
        // A plain click must not change the selection.
        if (! selecting && std::abs (e.getDistanceFromDragStartX()) < 3)
            return;
        selecting = true;
        dragTime += (e.position.x - lastDragX) * secondsPerPixel()
                      * (e.mods.isShiftDown() ? fineDrag : 1.0);
        lastDragX = e.position.x;
        setRegion (regionDrag.moveTo (dragTime));
        return;
    }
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
    if (selecting)
    {
        selecting = false;
        if (region != regionBeforeDrag && onRegionChanged)
            onRegionChanged (region);
    }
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
