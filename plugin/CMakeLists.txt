cmake_minimum_required(VERSION 3.22)
project(StemPrompt VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Use a local JUCE checkout with -DJUCE_DIR=/path/to/JUCE, otherwise fetch it.
if(JUCE_DIR)
    add_subdirectory(${JUCE_DIR} JUCE)
else()
    include(FetchContent)
    FetchContent_Declare(JUCE
        GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
        GIT_TAG 8.0.4
        GIT_SHALLOW ON)
    FetchContent_MakeAvailable(JUCE)
endif()

juce_add_plugin(StemPrompt
    COMPANY_NAME "StemPrompt"
    BUNDLE_ID "com.stemprompt.plugin"
    PLUGIN_MANUFACTURER_CODE Stpr
    PLUGIN_CODE Spr1
    FORMATS VST3 Standalone
    PRODUCT_NAME "StemPrompt"
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS TRUE
    COPY_PLUGIN_AFTER_BUILD FALSE
    VST3_CATEGORIES Fx Tools)

target_sources(StemPrompt PRIVATE
    Source/PluginProcessor.cpp
    Source/PluginEditor.cpp
    Source/BackendClient.cpp
    Source/JobRunner.cpp
    Source/ClipView.cpp
    Source/AppSettings.cpp
    Source/ServerControl.cpp
    Source/SettingsPanel.cpp)

target_compile_definitions(StemPrompt PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=1            # Linux only; Windows/macOS use native HTTP
    JUCE_VST3_CAN_REPLACE_VST2=0
    JUCE_DISPLAY_SPLASH_SCREEN=0)

target_link_libraries(StemPrompt
    PRIVATE
        juce::juce_audio_utils
        juce::juce_audio_formats
        juce::juce_gui_extra
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags)

# juce::URL uses libcurl on Linux (Windows/macOS use the OS HTTP stack).
if(UNIX AND NOT APPLE)
    find_package(CURL REQUIRED)
    target_link_libraries(StemPrompt PRIVATE CURL::libcurl)
endif()

# Optional headless smoke test: -DSTEMPROMPT_BUILD_SMOKE_TEST=ON
option(STEMPROMPT_BUILD_SMOKE_TEST "Build the headless backend smoke test" OFF)
if(STEMPROMPT_BUILD_SMOKE_TEST)
    juce_add_console_app(stemprompt_smoke PRODUCT_NAME "stemprompt_smoke")
    target_sources(stemprompt_smoke PRIVATE
        tools/smoke_test.cpp Source/JobRunner.cpp Source/BackendClient.cpp
        Source/AppSettings.cpp Source/ServerControl.cpp)
    target_compile_definitions(stemprompt_smoke PRIVATE JUCE_USE_CURL=1 JUCE_WEB_BROWSER=0)
    target_link_libraries(stemprompt_smoke PRIVATE juce::juce_events juce::juce_data_structures
        PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
    if(UNIX AND NOT APPLE)
        target_link_libraries(stemprompt_smoke PRIVATE CURL::libcurl)
    endif()

    # Selection maths only: no JUCE.
    add_executable(stemprompt_region_test tools/region_test.cpp)
endif()
