#include "PluginEditor.h"

namespace
{
    const juce::Colour windowBg { 0xff14171a };
    const juce::Colour textDim  { 0xff8a939e };
    const juce::Colour errorCol { 0xffff6b6b };
    const juce::Colour accent   { 0xffff9f1c };

    constexpr int timerHz = 4;
}

StemPromptEditor::StemPromptEditor (StemPromptProcessor& p)
    : AudioProcessorEditor (p), processor (p)
{
    formatManager.registerBasicFormats();

    title.setFont (juce::FontOptions (18.0f, juce::Font::bold));
    title.setColour (juce::Label::textColourId, accent);
    addAndMakeVisible (title);

    settingsButton.onClick = [this] { showSettings (! settingsPanel.isVisible()); };
    addAndMakeVisible (settingsButton);

    sourceView.onFileDropped = [this] (const juce::File& f)
    {
        ++regionGeneration;
        processor.setSourceFile (f);
        processor.prepareSource (f);  // server starts separating while you type
        statusLabel.setText ({}, juce::dontSendNotification);
        schedulePlanPreview();  // the result length in the interpretation depends on the clip
    };
    sourceView.setFile (processor.getSourceFile());
    sourceView.setRegion (processor.getSourceRegion());
    sourceView.onRegionChanged = [this] (ClipRegion r) { regionChanged (r); };
    addAndMakeVisible (sourceView);

    promptBox.setTextToShowWhenEmpty ("e.g. drums without the kick, everything except vocals",
                                      textDim);
    promptBox.setText (processor.getPrompt(), false);
    promptBox.setFont (juce::FontOptions (15.0f));
    promptBox.onTextChange = [this]
    {
        processor.setPrompt (promptBox.getText());
        planBlocked = false;  // re-checked by the debounced /plan below
        updateRunButton();
        schedulePlanPreview();
    };
    promptBox.onReturnKey = [this]
    {
        if (! processor.getJobRunner().getStatus().isBusy())
            startOrCancel();
    };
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

    playButton.onClick = [this]
    {
        if (processor.isPreviewing())
            processor.stopPreview();
        else if (! processor.startPreview (resultView.getFile()))
            statusLabel.setText ("Can't play that file.", juce::dontSendNotification);
        timerCallback();
    };
    addAndMakeVisible (playButton);

    revealButton.onClick = [this]
    {
        auto f = resultView.getFile();
        if (f.existsAsFile())
            f.revealToUser();
    };
    addAndMakeVisible (revealButton);

    serverLabel.setFont (juce::FontOptions (12.0f));
    serverLabel.setColour (juce::Label::textColourId, textDim);
    serverLabel.setText ("Checking server...", juce::dontSendNotification);
    addAndMakeVisible (serverLabel);

    settingsPanel.onClose = [this] { showSettings (false); };
    addChildComponent (settingsPanel);

    processor.getJobRunner().addChangeListener (this);
    refreshFromStatus();

    // Opening the plugin starts the server (if configured), so the model is
    // loading while you pick a clip.
    checkServer (true);

    startTimerHz (timerHz);
    setResizable (true, true);
    setResizeLimits (480, 430, 1200, 900);
    setSize (580, 490);
}

StemPromptEditor::~StemPromptEditor()
{
    processor.getJobRunner().removeChangeListener (this);
}

void StemPromptEditor::showSettings (bool show)
{
    if (show)
        settingsPanel.refreshFromSettings();
    settingsPanel.setVisible (show);
    settingsButton.setButtonText (show ? "Close" : "Settings");
    if (show)
        settingsPanel.toFront (true);
    else
        checkServer();
}

// ----------------------------------------------------------------- server status

void StemPromptEditor::timerCallback()
{
    const bool playing = processor.isPreviewing();
    playButton.setButtonText (playing ? "Stop" : "Play");
    playButton.setEnabled (playing || resultView.getFile().existsAsFile());
    showPreviewStatus();

    // Poll quickly while the server is starting, slowly once it's ready.
    ++ticks;
    if (ticks % (serverReady ? timerHz * 10 : timerHz) == 0)
        checkServer();
}

void StemPromptEditor::checkServer (bool launchIfNeeded)
{
    if (healthInFlight)
        return;
    healthInFlight = true;

    juce::Component::SafePointer<StemPromptEditor> safe (this);
    const auto cfg = processor.getSettings();
    processor.runInBackground ([safe, cfg, launchIfNeeded]
    {
        auto h = ServerControl::checkHealth (cfg);
        if (! h.reachable && launchIfNeeded && cfg.autoStart && cfg.canLaunch())
        {
            juce::MessageManager::callAsync ([safe]
            {
                if (safe != nullptr)
                    safe->serverLabel.setText ("Starting server...", juce::dontSendNotification);
            });
            ServerControl::launch (cfg);
            h = ServerControl::checkHealth (cfg);
        }
        juce::MessageManager::callAsync ([safe, h]
        {
            if (safe == nullptr)
                return;
            safe->healthInFlight = false;
            safe->showServerInfo (h);
        });
    });
}

void StemPromptEditor::showServerInfo (const ServerControl::Health& h)
{
    const bool wasReady = serverReady;
    serverReady = h.ready();

    if (! h.reachable)
    {
        const auto cfg = processor.getSettings();
        if (cfg.canLaunch() && cfg.autoStart)
        {
            // Normal: the server stops itself when idle and starts on demand.
            serverLabel.setColour (juce::Label::textColourId, textDim);
            serverLabel.setText ("Server asleep: it starts when you drop a clip or press Separate",
                                 juce::dontSendNotification);
            return;
        }
        serverLabel.setColour (juce::Label::textColourId, errorCol);
        serverLabel.setText (cfg.canLaunch() ? "Server not running: start it in Settings"
                                             : "Backend not installed: see Settings",
                             juce::dontSendNotification);
        return;
    }
    if (h.status == "loading")
    {
        serverLabel.setColour (juce::Label::textColourId, accent);
        serverLabel.setText ("Server starting: " + h.stage, juce::dontSendNotification);
        return;
    }
    if (h.status == "error")
    {
        serverLabel.setColour (juce::Label::textColourId, errorCol);
        serverLabel.setText ("Server failed to start: see Settings > Open log",
                             juce::dontSendNotification);
        serverLabel.setTooltip (h.error);
        return;
    }

    const auto& j = h.json;
    const auto device = j.getProperty ("device", "?").toString();
    const auto backend = j.getProperty ("backend", device).toString();
    const auto model = j.getProperty ("profile", {}).getProperty ("model", "").toString();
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
        const bool gpuIdle = j.getProperty ("gpu_hint", {}).isString();
        if (gpuIdle)
            text << ": GPU not set up, see docs";
        serverLabel.setColour (juce::Label::textColourId, gpuIdle ? accent : textDim);
    }
    if (model.isNotEmpty())
        text << "  |  " << model;
    serverLabel.setText (text, juce::dontSendNotification);

    if (! wasReady && promptBox.getText().trim().isNotEmpty())
        schedulePlanPreview();  // the server just came up: interpret what's typed
}

void StemPromptEditor::showPreviewStatus()
{
    if (! processor.isPreviewing())
    {
        stalledTicks = 0;
        if (previewStatusShown)
        {
            previewStatusShown = false;
            refreshFromStatus();  // put the job status back
        }
        return;
    }

    const auto blocks = processor.getBlocksProcessed();
    stalledTicks = blocks == lastBlocks ? stalledTicks + 1 : 0;
    lastBlocks = blocks;
    previewStatusShown = true;

    if (stalledTicks >= 2)  // ~0.5 s with no audio callback
    {
        statusLabel.setColour (juce::Label::textColourId, accent);
        statusLabel.setText ("Preview is on but silent: FL isn't processing this plugin. "
                             "Turn off Smart Disable for it, or start FL's playback.",
                             juce::dontSendNotification);
        return;
    }
    auto mmss = [] (double s)
    {
        const int t = juce::roundToInt (s);
        return juce::String (t / 60) + ":" + juce::String (t % 60).paddedLeft ('0', 2);
    };
    statusLabel.setColour (juce::Label::textColourId, juce::Colours::white);
    statusLabel.setText ("Previewing " + mmss (processor.getPreviewPosition()) + " / "
                             + mmss (processor.getPreviewLength())
                             + " through this mixer insert",
                         juce::dontSendNotification);
}

// ----------------------------------------------------------------- selecting a part

void StemPromptEditor::regionChanged (ClipRegion region)
{
    processor.setSourceRegion (region);
    schedulePlanPreview();  // the result length depends on the selection

    // Stop separating the old selection now, and start on the new one once the
    // user has settled on it.
    processor.cancelPrepare();
    const int generation = ++regionGeneration;
    juce::Component::SafePointer<StemPromptEditor> safe (this);
    juce::Timer::callAfterDelay (700, [safe, generation]
    {
        if (safe != nullptr && safe->regionGeneration == generation)
            safe->processor.prepareSource (safe->sourceView.getFile(),
                                           safe->sourceView.getRegion());
    });
}

// ----------------------------------------------------------------- live prompt preview

void StemPromptEditor::schedulePlanPreview()
{
    const int generation = ++planGeneration;
    juce::Component::SafePointer<StemPromptEditor> safe (this);
    juce::Timer::callAfterDelay (350, [safe, generation]  // debounce typing
    {
        if (safe != nullptr && safe->planGeneration == generation)
            safe->requestPlanPreview (generation);
    });
}

void StemPromptEditor::requestPlanPreview (int generation)
{
    const auto prompt = promptBox.getText().trim();
    if (prompt.isEmpty())
    {
        interpretation.setText ({}, juce::dontSendNotification);
        return;
    }
    if (! serverReady)
        return;  // showServerInfo re-asks when the server comes up
    if (processor.getJobRunner().getStatus().isBusy())
    {
        planCheckPending = true;  // re-asked when the job ends (refreshFromStatus)
        return;
    }
    planCheckPending = false;

    juce::Component::SafePointer<StemPromptEditor> safe (this);
    const auto url = processor.getSettings().serverUrl();
    const auto bpm = processor.getHostBpm();
    const auto source = processor.getSourceFile();
    const auto region = processor.getSourceRegion();
    processor.runInBackground ([safe, url, prompt, generation, bpm, source, region]
    {
        auto body = std::make_unique<juce::DynamicObject>();
        body->setProperty ("prompt", prompt);
        if (bpm > 0.0)
            body->setProperty ("bpm", bpm);  // for "at 150 bpm"
        if (source.existsAsFile())
            body->setProperty ("source_path", source.getFullPathName());  // result length
        if (! region.isWhole())
        {
            body->setProperty ("start", region.start);
            body->setProperty ("end", region.end);
        }
        auto r = BackendClient (url).post ("/plan", juce::var (body.release()), 1500);
        juce::MessageManager::callAsync ([safe, r, generation]
        {
            if (safe == nullptr || safe->planGeneration != generation)
                return;  // user kept typing
            auto& label = safe->interpretation;
            if (r.ok())
            {
                // Older servers don't send "runnable": treat them as runnable.
                const bool runnable = (bool) r.json.getProperty ("runnable", true);
                safe->planBlocked = ! runnable;
                if (runnable)
                {
                    label.setColour (juce::Label::textColourId, textDim);
                    label.setText ("Will " + r.json.getProperty ("summary", "").toString(),
                                   juce::dontSendNotification);
                }
                else
                {
                    label.setColour (juce::Label::textColourId, errorCol);
                    label.setText (r.json.getProperty ("problem", "").toString(),
                                   juce::dontSendNotification);
                }
            }
            else if (r.status == 400)
            {
                safe->planBlocked = true;  // e.g. a prompt that selects nothing
                label.setColour (juce::Label::textColourId, errorCol);
                label.setText (r.error, juce::dontSendNotification);
            }
            safe->updateRunButton();
        });
    });
}

// ----------------------------------------------------------------- jobs

void StemPromptEditor::startOrCancel()
{
    auto& runner = processor.getJobRunner();
    if (runner.getStatus().isBusy())
    {
        runner.cancel();
        return;
    }
    if (planBlocked)
        return;  // the interpretation line already says why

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
    processor.stopPreview();
    ++regionGeneration;  // the job itself separates: no need to pre-separate
    runner.start (source, prompt, processor.getHostBpm(), sourceView.getRegion());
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
    updateRunButton();
    if (! s.isBusy() && planCheckPending)
    {
        // The prompt was edited during the job, when /plan isn't asked. Until
        // the answer arrives, Separate stays on and the server still validates.
        planCheckPending = false;
        schedulePlanPreview();
    }
    sourceView.setEnabled (! s.isBusy());

    // -1 makes the JUCE progress bar show an indeterminate spinner. A failed or
    // cancelled job resets it, so it never sits at a half-finished value.
    progressValue = (s.state == State::connecting || s.state == State::queued) ? -1.0
                  : (s.state == State::idle || s.state == State::error
                     || s.state == State::cancelled) ? 0.0
                                                     : s.progress;

    if (s.planSummary.isNotEmpty())
    {
        interpretation.setColour (juce::Label::textColourId, textDim);
        interpretation.setText ("Interpreted as: " + s.planSummary, juce::dontSendNotification);
    }

    statusLabel.setColour (juce::Label::textColourId,
                           s.state == State::error ? errorCol : juce::Colours::white);
    switch (s.state)
    {
        case State::idle:  statusLabel.setText ({}, juce::dontSendNotification); break;
        case State::error: statusLabel.setText (s.error, juce::dontSendNotification); checkServer(); break;
        case State::done:
            statusLabel.setText ("Done. Press Play, or drag the result into FL."
                                     + (s.sourceStart > 0.0
                                            ? " It starts at " + ClipView::formatTime (s.sourceStart)
                                                  + " in the clip."
                                            : juce::String()),
                                 juce::dontSendNotification);
            break;
        default:           statusLabel.setText (s.stage, juce::dontSendNotification); break;
    }

    if (s.state == State::done && s.resultFile.existsAsFile()
        && s.resultFile != resultView.getFile())
    {
        resultView.setFile (s.resultFile);
        processor.setResultFile (s.resultFile);
    }
    revealButton.setEnabled (resultView.getFile().existsAsFile());
}

void StemPromptEditor::updateRunButton()
{
    // Cancel must always work; Separate is off while the prompt can't run.
    runButton.setEnabled (processor.getJobRunner().getStatus().isBusy() || ! planBlocked);
}

// ----------------------------------------------------------------- layout

void StemPromptEditor::paint (juce::Graphics& g)
{
    g.fillAll (windowBg);
}

void StemPromptEditor::resized()
{
    settingsPanel.setBounds (getLocalBounds().withTrimmedTop (44));

    auto r = getLocalBounds().reduced (14);

    auto top = r.removeFromTop (26);
    settingsButton.setBounds (top.removeFromRight (90));
    title.setBounds (top);
    r.removeFromTop (6);

    const int clipH = juce::jmax (80, (r.getHeight() - 160) / 2);
    sourceView.setBounds (r.removeFromTop (clipH));
    r.removeFromTop (10);

    auto row = r.removeFromTop (32);
    runButton.setBounds (row.removeFromRight (100));
    row.removeFromRight (8);
    promptBox.setBounds (row);

    r.removeFromTop (4);
    interpretation.setBounds (r.removeFromTop (34));  // two lines
    progressBar.setBounds (r.removeFromTop (16));
    statusLabel.setBounds (r.removeFromTop (34));     // two lines
    r.removeFromTop (6);

    auto footer = r.removeFromBottom (18);
    serverLabel.setBounds (footer);
    r.removeFromBottom (6);

    auto buttons = r.removeFromBottom (28);
    playButton.setBounds (buttons.removeFromLeft (80));
    revealButton.setBounds (buttons.removeFromRight (130));
    r.removeFromBottom (6);
    resultView.setBounds (r);
}
