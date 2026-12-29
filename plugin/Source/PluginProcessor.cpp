#include "PluginProcessor.h"
#include "PluginEditor.h"
#include "ServerControl.h"

namespace ids
{
    static const juce::Identifier source { "sourcePath" };
    static const juce::Identifier regionStart { "regionStart" };
    static const juce::Identifier regionEnd { "regionEnd" };
    static const juce::Identifier prompt { "prompt" };
    static const juce::Identifier result { "resultPath" };
}

StemPromptProcessor::StemPromptProcessor()
    : AudioProcessor (BusesProperties()
                          .withInput ("Input", juce::AudioChannelSet::stereo(), true)
                          .withOutput ("Output", juce::AudioChannelSet::stereo(), true))
{
    settings = AppSettings::load();
    jobRunner.setSettings (settings);
    previewFormats.registerBasicFormats();
    previewThread.startThread();
    startTimer (30'000);
}

StemPromptProcessor::~StemPromptProcessor()
{
    stopTimer();
    shuttingDown = true;          // background jobs poll this and return
    ++prepareGeneration;
    stopPreview();
    previewThread.stopThread (2000);
}

// --------------------------------------------------------------------------- state

juce::File StemPromptProcessor::getSourceFile() const
{
    return juce::File (state.getProperty (ids::source).toString());
}

void StemPromptProcessor::setSourceFile (const juce::File& f)
{
    state.setProperty (ids::source, f.getFullPathName(), nullptr);
    setSourceRegion ({});
}

ClipRegion StemPromptProcessor::getSourceRegion() const
{
    return { (double) state.getProperty (ids::regionStart, 0.0),
             (double) state.getProperty (ids::regionEnd, 0.0) };
}

void StemPromptProcessor::setSourceRegion (ClipRegion r)
{
    if (r.isWhole())
        r = {};
    state.setProperty (ids::regionStart, r.start, nullptr);
    state.setProperty (ids::regionEnd, r.end, nullptr);
}

juce::String StemPromptProcessor::getPrompt() const
{
    return state.getProperty (ids::prompt).toString();
}

void StemPromptProcessor::setPrompt (const juce::String& p)
{
    state.setProperty (ids::prompt, p, nullptr);
}

juce::File StemPromptProcessor::getResultFile() const
{
    return juce::File (state.getProperty (ids::result).toString());
}

void StemPromptProcessor::setResultFile (const juce::File& f)
{
    state.setProperty (ids::result, f.getFullPathName(), nullptr);
}

AppSettings StemPromptProcessor::getSettings() const
{
    AppSettings s;
    {
        const juce::ScopedLock sl (settingsLock);
        s = settings;
    }
    // Re-resolved each time (a small file read), so installing or
    // re-registering the backend is picked up without reloading the plugin.
    s.python = AppSettings::resolvePython (&s.pythonSource);
    return s;
}

void StemPromptProcessor::applySettings (const AppSettings& s)
{
    {
        const juce::ScopedLock sl (settingsLock);
        settings = s;
    }
    s.save();
    jobRunner.setSettings (getSettings());
}

void StemPromptProcessor::timerCallback()
{
    if (heartbeatInFlight.exchange (true))
        return;
    const auto url = getSettings().serverUrl();
    runInBackground ([this, url]
    {
        // Fails fast (connection refused) when no server is running.
        BackendClient (url).post ("/heartbeat", juce::var (new juce::DynamicObject()), 1500);
        heartbeatInFlight = false;
    });
}

// --------------------------------------------------------------------------- prepare

void StemPromptProcessor::deletePreviousPrepare (const juce::String& serverUrl)
{
    juce::String previous;
    {
        const juce::ScopedLock sl (prepareLock);
        previous = std::exchange (lastPrepareId, {});
    }
    if (previous.isNotEmpty())
        BackendClient (serverUrl).del ("/jobs/" + previous);  // no-op if it already finished
}

void StemPromptProcessor::cancelPrepare()
{
    ++prepareGeneration;
    const auto url = getSettings().serverUrl();
    runInBackground ([this, url] { deletePreviousPrepare (url); });
}

void StemPromptProcessor::prepareSource (const juce::File& f, ClipRegion region)
{
    const int generation = ++prepareGeneration;
    const auto cfg = getSettings();
    const auto path = f.getFullPathName();

    runInBackground ([this, generation, cfg, path, region]
    {
        auto superseded = [this, generation]
        {
            return shuttingDown.load() || prepareGeneration.load() != generation;
        };

        // If the server is still starting (or needs starting), wait for it so
        // the clip is separating as soon as the model is loaded.
        if (! ServerControl::waitUntilReady (cfg, nullptr, superseded, true).ok || superseded())
            return;

        BackendClient client (cfg.serverUrl());
        deletePreviousPrepare (cfg.serverUrl());

        auto body = std::make_unique<juce::DynamicObject>();
        body->setProperty ("source_path", path);
        if (! region.isWhole())
        {
            body->setProperty ("start", region.start);
            body->setProperty ("end", region.end);
        }
        auto r = client.post ("/prepare", juce::var (body.release()), 3000);
        if (r.ok())
        {
            const auto id = r.json.getProperty ("id", "").toString();
            {
                const juce::ScopedLock sl (prepareLock);
                if (prepareGeneration.load() == generation)
                {
                    lastPrepareId = id;
                    return;
                }
            }
            if (! shuttingDown.load())
                client.del ("/jobs/" + id);  // superseded while it was being submitted
        }
    });
}

// --------------------------------------------------------------------------- preview

bool StemPromptProcessor::startPreview (const juce::File& f)
{
    stopPreview();
    std::unique_ptr<juce::AudioFormatReader> reader (previewFormats.createReaderFor (f));
    if (reader == nullptr)
        return false;

    const auto fileRate = reader->sampleRate;
    previewChannels = (int) reader->numChannels;
    auto source = std::make_unique<juce::AudioFormatReaderSource> (reader.release(), true);
    // Read-ahead on a background thread: no disk access on the audio thread.
    // Passing the file's rate makes the transport resample to the host rate.
    transport.setSource (source.get(), 32768, &previewThread, fileRate, 2);
    previewSource = std::move (source);
    transport.setPosition (0.0);
    transport.start();
    return true;
}

void StemPromptProcessor::stopPreview()
{
    transport.stop();
    transport.setSource (nullptr);
    previewSource.reset();
}

// --------------------------------------------------------------------------- audio

void StemPromptProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    previewBuffer.setSize (2, juce::jmax (samplesPerBlock, 512));
    transport.prepareToPlay (samplesPerBlock, sampleRate);
}

void StemPromptProcessor::releaseResources()
{
    transport.releaseResources();
}

bool StemPromptProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    const auto& out = layouts.getMainOutputChannelSet();
    return (out == juce::AudioChannelSet::mono() || out == juce::AudioChannelSet::stereo())
        && out == layouts.getMainInputChannelSet();
}

void StemPromptProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;
    blocksProcessed.fetch_add (1, std::memory_order_relaxed);
    if (auto* ph = getPlayHead())
        if (auto pos = ph->getPosition())
            if (auto bpm = pos->getBpm())
                hostBpm.store (*bpm, std::memory_order_relaxed);
    // Pass-through: input buffers are already the output buffers.
    for (auto ch = getTotalNumInputChannels(); ch < getTotalNumOutputChannels(); ++ch)
        buffer.clear (ch, 0, buffer.getNumSamples());

    if (! transport.isPlaying())
        return;

    // Mix the preview on top of whatever passes through (silence when FL is stopped).
    const int outChannels = buffer.getNumChannels();
    const bool monoFile = previewChannels.load() == 1;
    for (int start = 0; start < buffer.getNumSamples();)
    {
        const int n = juce::jmin (buffer.getNumSamples() - start, previewBuffer.getNumSamples());
        juce::AudioSourceChannelInfo info (&previewBuffer, 0, n);
        transport.getNextAudioBlock (info);
        if (monoFile)
            previewBuffer.copyFrom (1, 0, previewBuffer, 0, 0, n);

        if (outChannels == 1)
        {
            buffer.addFrom (0, start, previewBuffer, 0, 0, n, 0.5f);
            buffer.addFrom (0, start, previewBuffer, 1, 0, n, 0.5f);
        }
        else
        {
            for (int ch = 0; ch < juce::jmin (outChannels, 2); ++ch)
                buffer.addFrom (ch, start, previewBuffer, ch, 0, n);
        }
        start += n;
    }
}

juce::AudioProcessorEditor* StemPromptProcessor::createEditor()
{
    return new StemPromptEditor (*this);
}

void StemPromptProcessor::getStateInformation (juce::MemoryBlock& dest)
{
    if (auto xml = state.createXml())
        copyXmlToBinary (*xml, dest);
}

void StemPromptProcessor::setStateInformation (const void* data, int size)
{
    if (auto xml = getXmlFromBinary (data, size))
    {
        auto tree = juce::ValueTree::fromXml (*xml);
        if (tree.hasType (state.getType()))
            state.copyPropertiesFrom (tree, nullptr);
    }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new StemPromptProcessor();
}
