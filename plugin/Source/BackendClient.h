#pragma once

#include <juce_core/juce_core.h>

// Thin synchronous JSON-over-HTTP client for the local stemprompt-server.
// Blocking: call only from a background thread (see JobRunner).
class BackendClient
{
public:
    struct Response
    {
        int status = 0;          // 0 = could not connect
        juce::var json;
        juce::String error;      // human-readable, set when !ok()

        bool ok() const noexcept { return status >= 200 && status < 300; }
    };

    explicit BackendClient (juce::String baseUrl);

    Response get (const juce::String& path, int timeoutMs = 2000) const;
    Response post (const juce::String& path, const juce::var& body, int timeoutMs = 5000) const;
    Response del (const juce::String& path, int timeoutMs = 2000) const;

    const juce::String& getBaseUrl() const noexcept { return baseUrl; }

private:
    Response request (const juce::String& method, const juce::String& path,
                      const juce::var* body, int timeoutMs) const;

    juce::String baseUrl;
};
