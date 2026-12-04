#include "AppSettings.h"
#include <juce_data_structures/juce_data_structures.h>

namespace
{
    juce::PropertiesFile::Options fileOptions()
    {
        juce::PropertiesFile::Options o;
        o.applicationName     = "StemPrompt";
        o.filenameSuffix      = ".settings";
       #if JUCE_LINUX || JUCE_BSD
        o.folderName          = ".config/StemPrompt";  // JUCE would otherwise use ~/StemPrompt
       #else
        o.folderName          = "StemPrompt";          // %APPDATA%\StemPrompt, ~/Library/Application Support/StemPrompt
       #endif
        o.osxLibrarySubFolder = "Application Support";
        o.commonToAllUsers    = false;
        return o;
    }
}

juce::File AppSettings::logFile()
{
    const auto home = juce::File::getSpecialLocation (juce::File::userHomeDirectory);
   #if JUCE_WINDOWS
    return juce::File::getSpecialLocation (juce::File::windowsLocalAppData)
               .getChildFile ("StemPrompt").getChildFile ("server.log");
   #elif JUCE_MAC
    return home.getChildFile ("Library/Logs/StemPrompt/server.log");
   #else
    return home.getChildFile (".cache/stemprompt/server.log");
   #endif
}

AppSettings AppSettings::load()
{
    juce::PropertiesFile pf (fileOptions());
    AppSettings s;
    s.python    = juce::File (pf.getValue ("python", {}));
    s.quality   = pf.getValue ("quality", "auto");
    s.threads   = pf.getIntValue ("threads", 0);
    s.port      = pf.getIntValue ("port", 47800);
    s.autoStart = pf.getBoolValue ("autoStart", true);

    if (s.python.getFullPathName().isEmpty() || ! s.python.existsAsFile())
        s.python = detectPython();
    return s;
}

void AppSettings::save() const
{
    juce::PropertiesFile pf (fileOptions());
    pf.setValue ("python", python.getFullPathName());
    pf.setValue ("quality", quality);
    pf.setValue ("threads", threads);
    pf.setValue ("port", port);
    pf.setValue ("autoStart", autoStart);
    pf.saveIfNeeded();
}

juce::File AppSettings::detectPython()
{
    const auto home = juce::File::getSpecialLocation (juce::File::userHomeDirectory);
   #if JUCE_WINDOWS
    const juce::String exe = "Scripts/python.exe";
   #else
    const juce::String exe = "bin/python";
   #endif

    // In preference order: GPU venv first, then CPU, then generic names.
    const juce::StringArray venvs { ".venv-rocm", ".venv-cuda", ".venv-cpu", ".venv" };
    const juce::Array<juce::File> roots {
        home.getChildFile ("stems-engine/backend"),
        home.getChildFile ("Documents/stems-engine/backend"),
        home.getChildFile ("source/repos/stems-engine/backend"),
    };

    for (const auto& root : roots)
        for (const auto& v : venvs)
            if (auto f = root.getChildFile (v).getChildFile (exe); f.existsAsFile())
                return f;

    // Community ROCm route from docs/AMD_ROCM_WINDOWS.md (step 2B)
    if (auto f = home.getChildFile ("RCOm-windows-gfx1030/.venv-nightly").getChildFile (exe);
        f.existsAsFile())
        return f;

    return {};
}
