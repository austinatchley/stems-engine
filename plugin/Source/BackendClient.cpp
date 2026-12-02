#include "BackendClient.h"

BackendClient::BackendClient (juce::String url)
    : baseUrl (url.trimCharactersAtEnd ("/"))
{
}

BackendClient::Response BackendClient::get (const juce::String& path, int timeoutMs) const
{
    return request ("GET", path, nullptr, timeoutMs);
}

BackendClient::Response BackendClient::post (const juce::String& path, const juce::var& body,
                                             int timeoutMs) const
{
    return request ("POST", path, &body, timeoutMs);
}

BackendClient::Response BackendClient::del (const juce::String& path, int timeoutMs) const
{
    return request ("DELETE", path, nullptr, timeoutMs);
}

BackendClient::Response BackendClient::request (const juce::String& method,
                                                const juce::String& path,
                                                const juce::var* body,
                                                int timeoutMs) const
{
    Response r;
    juce::URL url (baseUrl + path);

    const bool isPost = (body != nullptr);
    if (isPost)
        url = url.withPOSTData (juce::JSON::toString (*body, true));

    // InputStreamOptions is immutable (no assignment), so build it in one expression.
    const auto options = juce::URL::InputStreamOptions (isPost ? juce::URL::ParameterHandling::inPostData
                                                               : juce::URL::ParameterHandling::inAddress)
                             .withConnectionTimeoutMs (timeoutMs)
                             .withStatusCode (&r.status)
                             .withHttpRequestCmd (method)
                             .withExtraHeaders ("Content-Type: application/json\r\nAccept: application/json");

    auto stream = url.createInputStream (options);
    if (stream == nullptr)
    {
        r.error = r.status == 0 ? "Can't reach the StemPrompt server at " + baseUrl
                                     + ". Is stemprompt-server running?"
                                : "HTTP " + juce::String (r.status);
        if (r.status == 0)
            return r;
    }
    else
    {
        r.json = juce::JSON::parse (stream->readEntireStreamAsString());
    }

    if (! r.ok() && r.error.isEmpty())
    {
        // FastAPI errors look like {"detail": "..."}
        auto detail = r.json.getProperty ("detail", {});
        r.error = detail.isString() ? detail.toString()
                                    : "Server error (HTTP " + juce::String (r.status) + ")";
    }
    return r;
}
