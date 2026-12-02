#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include "JobRunner.h"

// Audio is passed through untouched: StemPrompt is a utility that lives in a
// mixer slot. All the work happens offline in the Python server; the processor
// just owns the job and the state FL saves with the project.
class StemPromptProcessor : public juce::AudioProcessor
{
public:
    StemPromptProcessor();
    ~StemPromptProcessor() override = default;

    // Persistent UI state (saved in the .flp)
    juce::File getSourceFile() const;
    void setSourceFile (const juce::File&);
    juce::String getPrompt() const;
    void setPrompt (const juce::String&);
    juce::File getResultFile() const;
    void setResultFile (const juce::File&);

    JobRunner& getJobRunner() noexcept { return jobRunner; }

    // Short-lived HTTP side tasks (prepare-on-drop, health checks). Owned here,
    // not detached, so the host can't unload the plugin while one is running.
    void runInBackground (std::function<void()> fn) { backgroundPool.addJob (std::move (fn)); }

    // AudioProcessor
    void prepareToPlay (double, int) override {}
    void releaseResources() override {}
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
    juce::ValueTree state { "StemPrompt" };
    JobRunner jobRunner;
    juce::ThreadPool backgroundPool { 1 };  // destroyed first: waits for its jobs

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StemPromptProcessor)
};
