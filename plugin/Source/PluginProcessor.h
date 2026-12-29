#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_utils/juce_audio_utils.h>
#include "JobRunner.h"
#include "AppSettings.h"

// Input audio passes through untouched: StemPrompt is a utility that lives in a
// mixer slot. Separation happens offline in the Python server. The processor
// owns the job, machine-wide settings, the per-project state FL saves with the
// project, and a preview player that mixes a result into the slot's output.
class StemPromptProcessor : public juce::AudioProcessor,
                            private juce::Timer
{
public:
    StemPromptProcessor();
    ~StemPromptProcessor() override;

    // ---- per-project state (saved in the .flp)
    juce::File getSourceFile() const;
    void setSourceFile (const juce::File&);  // also selects the whole clip
    ClipRegion getSourceRegion() const;
    void setSourceRegion (ClipRegion);
    juce::String getPrompt() const;
    void setPrompt (const juce::String&);
    juce::File getResultFile() const;
    void setResultFile (const juce::File&);

    // ---- machine-wide settings
    AppSettings getSettings() const;
    void applySettings (const AppSettings&);  // saves and updates the job runner

    JobRunner& getJobRunner() noexcept { return jobRunner; }

    // Tell the server to start separating a newly dropped clip (or a newly
    // selected part of it) right away. Cancels the previous pre-separation.
    void prepareSource (const juce::File&, ClipRegion = {});
    // Cancel the pre-separation, so a new selection doesn't wait for the old one.
    void cancelPrepare();

    // Short-lived HTTP side tasks (prepare-on-drop, health checks). Owned here,
    // not detached, so the host can't unload the plugin while one is running.
    void runInBackground (std::function<void()> fn) { backgroundPool.addJob (std::move (fn)); }
    bool isShuttingDown() const noexcept { return shuttingDown.load(); }

    // ---- preview playback (message thread)
    bool startPreview (const juce::File&);
    void stopPreview();
    bool isPreviewing() const { return transport.isPlaying(); }
    double getPreviewPosition() const { return transport.getCurrentPosition(); }
    double getPreviewLength() const { return transport.getLengthInSeconds(); }
    // Increments on every processBlock. If it stops moving while a preview is
    // playing, the host isn't processing the plugin (FL's Smart Disable).
    juce::uint32 getBlocksProcessed() const noexcept { return blocksProcessed.load(); }
    // The host's tempo from the last processed block; 0 until the host reports one.
    // Sent with prompts so "at 150 bpm" knows the clip's tempo.
    double getHostBpm() const noexcept { return hostBpm.load(); }

    // ---- AudioProcessor
    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported (const BusesLayout&) const override;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return JucePlugin_Name; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock&) override;
    void setStateInformation (const void*, int) override;

private:
    // Tells a running server this plugin is still loaded, so it doesn't stop
    // itself (backend lifetime.py). Never starts a server.
    void timerCallback() override;
    std::atomic<bool> heartbeatInFlight { false };

    juce::ValueTree state { "StemPrompt" };
    JobRunner jobRunner;

    mutable juce::CriticalSection settingsLock;
    AppSettings settings;

    void deletePreviousPrepare (const juce::String& serverUrl);
    juce::CriticalSection prepareLock;
    juce::String lastPrepareId;
    std::atomic<int> prepareGeneration { 0 };

    // Preview player
    juce::AudioFormatManager previewFormats;
    juce::TimeSliceThread previewThread { "StemPrompt preview" };
    juce::AudioTransportSource transport;
    std::unique_ptr<juce::AudioFormatReaderSource> previewSource;
    juce::AudioBuffer<float> previewBuffer;
    std::atomic<int> previewChannels { 0 };
    std::atomic<juce::uint32> blocksProcessed { 0 };
    std::atomic<double> hostBpm { 0.0 };

    std::atomic<bool> shuttingDown { false };
    juce::ThreadPool backgroundPool { 2 };  // last member: destroyed first, waits for its jobs

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StemPromptProcessor)
};
