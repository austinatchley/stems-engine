#include "PluginEditor.h"

namespace
{
    const juce::Colour windowBg { 0xff14171a };
    const juce::Colour textDim  { 0xff8a939e };
    const juce::Colour errorCol { 0xffff6b6b };
    const juce::Colour accent   { 0xffff9f1c };
}

StemPromptEditor::StemPromptEditor (StemPromptProcessor& p)
    : AudioProcessorEditor (p), processor (p)
{
    formatManager.registerBasicFormats();

    title.setFont (juce::FontOptions (18.0f, juce::Font::bold));
    title.setColour (juce::Label::textColourId, accent);
    addAndMakeVisible (title);

    sourceView.onFileDropped = [this] (const juce::File& f)
    {
        processor.setSourceFile (f);
        statusLabel.setText ({}, juce::dontSendNotification);
        prepareInBackground (f);
    };
    sourceView.setFile (processor.getSourceFile());
    addAndMakeVisible (sourceView);

    promptBox.setTextToShowWhenEmpty ("e.g. drums without the kick, everything except vocals",
                                      textDim);
    promptBox.setText (processor.getPrompt(), false);
    promptBox.setFont (juce::FontOptions (15.0f));
    promptBox.onTextChange = [this] { processor.setPrompt (promptBox.getText()); };
    promptBox.onReturnKey  = [this] { if (! processor.getJobRunner().getStatus().isBusy()) startOrCancel(); };
    addAndMakeVisible (promptBox);

    runButton.onClick = [this] { startOrCancel(); };
    addAndMakeVisible (runButton);

    interpretation.setColour (juce::Label::textColourId, textDim);
    interpretation.setFont (juce::FontOptions (13.0f));
    addAndMakeVisible (interpretation);

    addAndMakeVisible (progressBar);

    statusLabel.setFont (juce::FontOptions (13.0f));
    addAndMakeVisible (statusLabel);

    resultView.setFile (processor.getResultFile());
    addAndMakeVisible (resultView);

    revealButton.onClick = [this]
    {
        auto f = resultView.getFile();
        if (f.existsAsFile())
            f.revealToUser();
    };
    addAndMakeVisible (revealButton);

    serverLabel.setFont (juce::FontOptions (12.0f));
    serverLabel.setColour (juce::Label::textColourId, textDim);
    addAndMakeVisible (serverLabel);
    checkServer();

    processor.getJobRunner().addChangeListener (this);
    refreshFromStatus();

    setResizable (true, true);
    setResizeLimits (420, 360, 1200, 900);
    setSize (560, 420);
}

StemPromptEditor::~StemPromptEditor()
{
    processor.getJobRunner().removeChangeListener (this);
}

// Fire-and-forget: ask the server to start Demucs on the clip right away, so
// by the time the prompt is typed the stems are (usually) already cached.
void StemPromptEditor::prepareInBackground (const juce::File& f)
{
    if (! ClipView::isSupportedAudioFile (f))
        return;
    const auto url = processor.getJobRunner().getServerUrl();
    const auto path = f.getFullPathName();
    processor.runInBackground ([url, path]
    {
        auto body = std::make_unique<juce::DynamicObject>();
        body->setProperty ("source_path", path);
        BackendClient (url).post ("/prepare", juce::var (body.release()), 1500);
    });
    checkServer();
}

void StemPromptEditor::checkServer()
{
    juce::Component::SafePointer<StemPromptEditor> safe (this);
    const auto url = processor.getJobRunner().getServerUrl();
    processor.runInBackground ([safe, url]
    {
        auto r = BackendClient (url).get ("/health", 1500);
        juce::MessageManager::callAsync ([safe, r]
        {
            if (safe != nullptr)
                safe->showServerInfo (r);
        });
    });
}

void StemPromptEditor::showServerInfo (const BackendClient::Response& r)
{
    if (! r.ok())
    {
        serverLabel.setColour (juce::Label::textColourId, errorCol);
        serverLabel.setText ("Server offline: run stemprompt-server", juce::dontSendNotification);
        return;
    }
    const auto& j = r.json;
    const auto device = j.getProperty ("device", "?").toString();
    const auto model = j.getProperty ("profile", {}).getProperty ("model", "").toString();
    const auto backend = j.getProperty ("backend", device).toString();
    juce::String text;
    if (device.startsWith ("cuda") || device == "mps")
    {
        text << (backend == "rocm" ? "GPU (ROCm): " : "GPU: ")
             << j.getProperty ("gpu", device).toString();
        if (j.hasProperty ("vram_gb"))
            text << " (" << j.getProperty ("vram_gb", 0).toString() << " GB)";
        serverLabel.setColour (juce::Label::textColourId, textDim);
    }
    else
    {
        text << "CPU mode";
        if (const auto threads = (int) j.getProperty ("cpu_threads", 0); threads > 0)
            text << " (" << threads << " threads)";
        // The server sets gpu_hint when a GPU is present but unusable.
        const bool gpuIdle = j.getProperty ("gpu_hint", {}).isString();
        if (gpuIdle)
            text << ": GPU not set up, see docs";
        serverLabel.setColour (juce::Label::textColourId, gpuIdle ? accent : textDim);
    }
    if (model.isNotEmpty())
        text << "  |  " << model;
    serverLabel.setText (text, juce::dontSendNotification);
}

void StemPromptEditor::startOrCancel()
{
    auto& runner = processor.getJobRunner();
    if (runner.getStatus().isBusy())
    {
        runner.cancel();
        return;
    }

    const auto source = sourceView.getFile();
    const auto prompt = promptBox.getText().trim();
    if (! ClipView::isSupportedAudioFile (source))
    {
        statusLabel.setColour (juce::Label::textColourId, errorCol);
        statusLabel.setText ("Drop an audio clip first.", juce::dontSendNotification);
        return;
    }
    if (prompt.isEmpty())
    {
        statusLabel.setColour (juce::Label::textColourId, errorCol);
        statusLabel.setText ("Describe what to keep.", juce::dontSendNotification);
        promptBox.grabKeyboardFocus();
        return;
    }
    runner.start (source, prompt);
}

void StemPromptEditor::changeListenerCallback (juce::ChangeBroadcaster*)
{
    refreshFromStatus();
}

void StemPromptEditor::refreshFromStatus()
{
    using State = JobStatus::State;
    const auto s = processor.getJobRunner().getStatus();

    runButton.setButtonText (s.isBusy() ? "Cancel" : "Separate");
    sourceView.setEnabled (! s.isBusy());

    // -1 makes the JUCE progress bar show an indeterminate spinner.
    progressValue = (s.state == State::connecting || s.state == State::queued) ? -1.0
                  : s.state == State::idle ? 0.0
                                           : s.progress;

    if (s.planSummary.isNotEmpty())
        interpretation.setText ("Interpreted as: " + s.planSummary, juce::dontSendNotification);

    statusLabel.setColour (juce::Label::textColourId,
                           s.state == State::error ? errorCol : juce::Colours::white);
    switch (s.state)
    {
        case State::idle:       statusLabel.setText ({}, juce::dontSendNotification); break;
        case State::error:      statusLabel.setText (s.error, juce::dontSendNotification); checkServer(); break;
        case State::done:       statusLabel.setText ("Done. Drag the result into FL.", juce::dontSendNotification); break;
        default:                statusLabel.setText (s.stage, juce::dontSendNotification); break;
    }

    if (s.state == State::done && s.resultFile.existsAsFile()
        && s.resultFile != resultView.getFile())
    {
        resultView.setFile (s.resultFile);
        processor.setResultFile (s.resultFile);
    }
    revealButton.setEnabled (resultView.getFile().existsAsFile());
}

void StemPromptEditor::paint (juce::Graphics& g)
{
    g.fillAll (windowBg);
}

void StemPromptEditor::resized()
{
    auto r = getLocalBounds().reduced (14);

    title.setBounds (r.removeFromTop (26));
    r.removeFromTop (6);

    const int clipH = juce::jmax (80, (r.getHeight() - 150) / 2);
    sourceView.setBounds (r.removeFromTop (clipH));
    r.removeFromTop (10);

    auto row = r.removeFromTop (32);
    runButton.setBounds (row.removeFromRight (100));
    row.removeFromRight (8);
    promptBox.setBounds (row);

    r.removeFromTop (4);
    interpretation.setBounds (r.removeFromTop (20));
    progressBar.setBounds (r.removeFromTop (16));
    statusLabel.setBounds (r.removeFromTop (22));
    r.removeFromTop (6);

    auto bottom = r.removeFromBottom (28);
    revealButton.setBounds (bottom.removeFromRight (130));
    bottom.removeFromRight (8);
    serverLabel.setBounds (bottom);
    r.removeFromBottom (6);
    resultView.setBounds (r);
}
