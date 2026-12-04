#include "SettingsPanel.h"
#include "ServerControl.h"

namespace
{
    const juce::Colour panelBg  { 0xff181c20 };
    const juce::Colour textDim  { 0xff8a939e };
    const juce::Colour errorCol { 0xffff6b6b };
    const juce::Colour accent   { 0xffff9f1c };

    const juce::StringArray qualityIds   { "auto", "fast", "balanced", "best" };
    const juce::StringArray qualityNames { "Auto (by hardware)", "Fast", "Balanced", "Best" };
}

SettingsPanel::SettingsPanel (StemPromptProcessor& p) : processor (p)
{
    heading.setFont (juce::FontOptions (17.0f, juce::Font::bold));
    heading.setColour (juce::Label::textColourId, accent);
    addAndMakeVisible (heading);

    for (auto* l : { &pythonLabel, &qualityLabel, &threadsLabel, &portLabel })
        addAndMakeVisible (l);

    pythonBox.setTextToShowWhenEmpty ("path to python.exe in your stems-engine venv", textDim);
    addAndMakeVisible (pythonBox);

    browseButton.onClick = [this]
    {
        const auto start = juce::File (pythonBox.getText()).existsAsFile()
                               ? juce::File (pythonBox.getText()).getParentDirectory()
                               : juce::File::getSpecialLocation (juce::File::userHomeDirectory);
       #if JUCE_WINDOWS
        const juce::String pattern = "python.exe";
       #else
        const juce::String pattern = "*";
       #endif
        chooser = std::make_unique<juce::FileChooser> ("Choose the venv's Python", start, pattern);
        chooser->launchAsync (juce::FileBrowserComponent::openMode
                                  | juce::FileBrowserComponent::canSelectFiles,
                              [this] (const juce::FileChooser& fc)
                              {
                                  if (fc.getResult().existsAsFile())
                                      pythonBox.setText (fc.getResult().getFullPathName());
                              });
    };
    addAndMakeVisible (browseButton);

    detectButton.onClick = [this]
    {
        if (auto f = AppSettings::detectPython(); f.existsAsFile())
        {
            pythonBox.setText (f.getFullPathName());
            setStatus ("Found " + f.getFullPathName());
        }
        else
        {
            setStatus ("No venv found in the usual places (e.g. ~/stems-engine/backend/.venv-rocm). "
                       "Use Browse.", true);
        }
    };
    addAndMakeVisible (detectButton);

   #if JUCE_WINDOWS
    pythonHint.setText ("e.g. C:\\Users\\you\\stems-engine\\backend\\.venv-rocm\\Scripts\\python.exe",
                        juce::dontSendNotification);
   #else
    pythonHint.setText ("e.g. ~/stems-engine/backend/.venv/bin/python", juce::dontSendNotification);
   #endif
    pythonHint.setFont (juce::FontOptions (12.0f));
    pythonHint.setColour (juce::Label::textColourId, textDim);
    addAndMakeVisible (pythonHint);

    for (int i = 0; i < qualityNames.size(); ++i)
        qualityBox.addItem (qualityNames[i], i + 1);
    addAndMakeVisible (qualityBox);

    threadsBox.addItem ("Auto", 1);
    for (int n = 1; n <= juce::SystemStats::getNumCpus(); ++n)
        threadsBox.addItem (juce::String (n), n + 1);
    addAndMakeVisible (threadsBox);

    portBox.setInputRestrictions (5, "0123456789");
    addAndMakeVisible (portBox);
    addAndMakeVisible (autoStartToggle);

    startButton.onClick = [this] { runServerAction (true); };
    stopButton.onClick  = [this] { stopServer(); };
    logButton.onClick   = []
    {
        auto f = AppSettings::logFile();
        if (f.existsAsFile())
            f.startAsProcess();
        else
            f.getParentDirectory().revealToUser();
    };
    doneButton.onClick  = [this] { applyAndClose(); };
    for (auto* b : { &startButton, &stopButton, &logButton, &doneButton })
        addAndMakeVisible (b);

    statusLabel.setFont (juce::FontOptions (13.0f));
    statusLabel.setJustificationType (juce::Justification::topLeft);
    addAndMakeVisible (statusLabel);

    refreshFromSettings();
}

void SettingsPanel::refreshFromSettings()
{
    const auto s = processor.getSettings();
    pythonBox.setText (s.python.getFullPathName(), false);
    qualityBox.setSelectedItemIndex (juce::jmax (0, qualityIds.indexOf (s.quality)), juce::dontSendNotification);
    threadsBox.setSelectedId (s.threads > 0 ? s.threads + 1 : 1, juce::dontSendNotification);
    portBox.setText (juce::String (s.port), false);
    autoStartToggle.setToggleState (s.autoStart, juce::dontSendNotification);
    setStatus (s.canLaunch()
                   ? juce::String()
                   : "First-time setup: choose the Python inside the venv you created for "
                     "stems-engine (Detect finds the usual locations), then click "
                     "\"Start / restart server\". Setup guide: docs/AMD_ROCM_WINDOWS.md in the repo.");
}

AppSettings SettingsPanel::collect() const
{
    AppSettings s;
    s.python    = juce::File (pythonBox.getText().trim().unquoted());
    s.quality   = qualityIds[juce::jmax (0, qualityBox.getSelectedItemIndex())];
    s.threads   = threadsBox.getSelectedId() > 1 ? threadsBox.getSelectedId() - 1 : 0;
    s.port      = juce::jlimit (1024, 65535, portBox.getText().getIntValue() > 0 ? portBox.getText().getIntValue() : 47800);
    s.autoStart = autoStartToggle.getToggleState();
    return s;
}

void SettingsPanel::applyAndClose()
{
    const auto before = processor.getSettings();
    const auto after = collect();
    processor.applySettings (after);

    const bool needsRestart = after.quality != before.quality || after.threads != before.threads
                           || after.python != before.python;
    if (needsRestart && after.port == before.port)
    {
        // Only matters if a server is running with the old options.
        // If a server is running with the old options, stay open and say so;
        // otherwise there's nothing to restart and the panel just closes.
        juce::Component::SafePointer<SettingsPanel> safe (this);
        processor.runInBackground ([safe, after]
        {
            const bool running = ServerControl::checkHealth (after).reachable;
            juce::MessageManager::callAsync ([safe, running]
            {
                if (safe == nullptr)
                    return;
                if (running)
                    safe->setStatus ("Saved. Click \"Start / restart server\" to apply the new "
                                     "Python/quality/threads, or Done again to keep the running server.");
                else if (safe->onClose)
                    safe->onClose();
            });
        });
        return;
    }
    if (onClose)
        onClose();
}

void SettingsPanel::setStatus (const juce::String& text, bool isError)
{
    statusLabel.setColour (juce::Label::textColourId, isError ? errorCol : juce::Colours::white);
    statusLabel.setText (text, juce::dontSendNotification);
}

void SettingsPanel::runServerAction (bool restart)
{
    const auto cfg = collect();
    processor.applySettings (cfg);
    setStatus (restart ? "Restarting server..." : "Starting server...");
    startButton.setEnabled (false);

    juce::Component::SafePointer<SettingsPanel> safe (this);
    auto post = [safe] (juce::String msg, bool err, bool done)
    {
        juce::MessageManager::callAsync ([safe, msg, err, done]
        {
            if (safe == nullptr)
                return;
            safe->setStatus (msg, err);
            if (done)
                safe->startButton.setEnabled (true);
        });
    };

    auto* proc = &processor;
    processor.runInBackground ([cfg, restart, post, proc]
    {
        if (restart && ServerControl::checkHealth (cfg).reachable)
        {
            post ("Stopping the running server...", false, false);
            if (auto r = ServerControl::shutdown (cfg); ! r.ok)
                return post (r.message, true, true);
        }
        post ("Starting server...", false, false);
        auto ready = ServerControl::waitUntilReady (
            cfg, [post] (const juce::String& stage) { post (stage, false, false); },
            [proc] { return proc->isShuttingDown(); }, true);

        if (! ready.ok)
            return post (ready.message, true, true);

        const auto h = ServerControl::checkHealth (cfg);
        juce::String msg = "Server ready";
        if (h.json.hasProperty ("gpu"))
            msg << " on " << h.json.getProperty ("gpu", "").toString();
        else
            msg << " on CPU";
        msg << " (" << h.json.getProperty ("profile", {}).getProperty ("model", "").toString() << ").";
        post (msg, false, true);
    });
}

void SettingsPanel::stopServer()
{
    const auto cfg = collect();
    setStatus ("Stopping server...");
    juce::Component::SafePointer<SettingsPanel> safe (this);
    processor.runInBackground ([safe, cfg]
    {
        auto r = ServerControl::shutdown (cfg);
        juce::MessageManager::callAsync ([safe, r]
        {
            if (safe != nullptr)
                safe->setStatus (r.message, ! r.ok);
        });
    });
}

void SettingsPanel::paint (juce::Graphics& g)
{
    g.fillAll (panelBg);
}

void SettingsPanel::resized()
{
    auto r = getLocalBounds().reduced (16);
    heading.setBounds (r.removeFromTop (26));
    r.removeFromTop (8);

    auto row = [&r] (int h) { auto x = r.removeFromTop (h); r.removeFromTop (6); return x; };
    const int labelW = 90;

    auto py = row (28);
    pythonLabel.setBounds (py.removeFromLeft (labelW));
    detectButton.setBounds (py.removeFromRight (70));
    py.removeFromRight (6);
    browseButton.setBounds (py.removeFromRight (80));
    py.removeFromRight (6);
    pythonBox.setBounds (py);
    pythonHint.setBounds (row (16).withTrimmedLeft (labelW));

    auto q = row (26);
    qualityLabel.setBounds (q.removeFromLeft (labelW));
    qualityBox.setBounds (q.removeFromLeft (180));

    auto t = row (26);
    threadsLabel.setBounds (t.removeFromLeft (labelW));
    threadsBox.setBounds (t.removeFromLeft (100));
    t.removeFromLeft (20);
    portLabel.setBounds (t.removeFromLeft (40));
    portBox.setBounds (t.removeFromLeft (70));

    autoStartToggle.setBounds (row (24).withTrimmedLeft (labelW));
    r.removeFromTop (4);

    auto b = row (28);
    startButton.setBounds (b.removeFromLeft (170));
    b.removeFromLeft (6);
    stopButton.setBounds (b.removeFromLeft (100));
    b.removeFromLeft (6);
    logButton.setBounds (b.removeFromLeft (90));

    auto bottom = r.removeFromBottom (28);
    doneButton.setBounds (bottom.removeFromRight (90));
    r.removeFromBottom (6);
    statusLabel.setBounds (r);
}
