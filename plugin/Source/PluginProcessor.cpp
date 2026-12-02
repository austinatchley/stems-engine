#include "PluginProcessor.h"
#include "PluginEditor.h"

namespace ids
{
    static const juce::Identifier source { "sourcePath" };
    static const juce::Identifier prompt { "prompt" };
    static const juce::Identifier result { "resultPath" };
    static const juce::Identifier server { "serverUrl" };
}

StemPromptProcessor::StemPromptProcessor()
    : AudioProcessor (BusesProperties()
                          .withInput ("Input", juce::AudioChannelSet::stereo(), true)
                          .withOutput ("Output", juce::AudioChannelSet::stereo(), true))
{
}

juce::File StemPromptProcessor::getSourceFile() const
{
    return juce::File (state.getProperty (ids::source).toString());
}

void StemPromptProcessor::setSourceFile (const juce::File& f)
{
    state.setProperty (ids::source, f.getFullPathName(), nullptr);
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

bool StemPromptProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    const auto& out = layouts.getMainOutputChannelSet();
    return (out == juce::AudioChannelSet::mono() || out == juce::AudioChannelSet::stereo())
        && out == layouts.getMainInputChannelSet();
}

void StemPromptProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;
    // Pass-through: input buffers are already the output buffers.
    for (auto ch = getTotalNumInputChannels(); ch < getTotalNumOutputChannels(); ++ch)
        buffer.clear (ch, 0, buffer.getNumSamples());
}

juce::AudioProcessorEditor* StemPromptProcessor::createEditor()
{
    return new StemPromptEditor (*this);
}

void StemPromptProcessor::getStateInformation (juce::MemoryBlock& dest)
{
    state.setProperty (ids::server, jobRunner.getServerUrl(), nullptr);
    if (auto xml = state.createXml())
        copyXmlToBinary (*xml, dest);
}

void StemPromptProcessor::setStateInformation (const void* data, int size)
{
    if (auto xml = getXmlFromBinary (data, size))
    {
        auto tree = juce::ValueTree::fromXml (*xml);
        if (tree.hasType (state.getType()))
        {
            state.copyPropertiesFrom (tree, nullptr);
            if (state.hasProperty (ids::server))
                jobRunner.setServerUrl (state.getProperty (ids::server).toString());
        }
    }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new StemPromptProcessor();
}
