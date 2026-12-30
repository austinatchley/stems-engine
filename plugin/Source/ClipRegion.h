#pragma once

#include <algorithm>
#include <cmath>

// The part of the source clip to process, in seconds. Empty = the whole clip.
struct ClipRegion
{
    double start = 0.0, end = 0.0;

    bool isWhole() const noexcept { return end <= start; }
    double length() const noexcept { return end - start; }
    bool operator== (const ClipRegion& o) const noexcept
    {
        return (isWhole() && o.isWhole()) || (same (start, o.start) && same (end, o.end));
    }
    bool operator!= (const ClipRegion& o) const noexcept { return ! (*this == o); }

private:
    static bool same (double a, double b) noexcept { return std::abs (a - b) < 1.0e-9; }
};

// Turns a mouse drag along the clip into a new region. Works in seconds and
// knows nothing about pixels or JUCE, so tools/region_test.cpp can test it.
class RegionDrag
{
public:
    enum class Part { startEdge, endEdge, body, outside };

    static constexpr double minLength = 0.25;  // seconds

    // What is at time t. The edges of the clip itself count as edges when the
    // whole clip is selected, so it can be trimmed directly.
    static Part hitTest (ClipRegion r, double total, double t, double edgeTolerance)
    {
        const bool whole = r.isWhole();
        if (whole)
            r = { 0.0, total };
        const double toStart = std::abs (t - r.start), toEnd = std::abs (t - r.end);
        if (std::min (toStart, toEnd) <= edgeTolerance)
            return toStart < toEnd ? Part::startEdge : Part::endEdge;
        return ! whole && t > r.start && t < r.end ? Part::body : Part::outside;
    }

    RegionDrag() = default;
    RegionDrag (ClipRegion r, double totalSeconds, double t, double edgeTolerance)
        : part (hitTest (r, totalSeconds, t, edgeTolerance)),
          original (r.isWhole() ? ClipRegion { 0.0, totalSeconds } : r),
          total (totalSeconds), anchor (std::clamp (t, 0.0, totalSeconds)) {}

    // The region with the mouse at time t (which may be past either end).
    ClipRegion moveTo (double t) const
    {
        const double shortest = std::min (minLength, total);
        auto r = original;
        switch (part)
        {
            case Part::startEdge:
                r.start = std::clamp (original.start + t - anchor, 0.0,
                                      std::max (0.0, original.end - shortest));
                break;
            case Part::endEdge:
                r.end = std::clamp (original.end + t - anchor,
                                    std::min (total, original.start + shortest), total);
                break;
            case Part::body:  // slides, keeping its length
                r.start = std::clamp (original.start + t - anchor, 0.0,
                                      std::max (0.0, total - original.length()));
                r.end = r.start + original.length();
                break;
            case Part::outside:  // draws a new region from where the drag began
                if (t >= anchor)
                {
                    r.end = std::clamp (t, std::min (total, anchor + shortest), total);
                    r.start = std::min (anchor, r.end - shortest);
                }
                else
                {
                    r.start = std::clamp (t, 0.0, std::max (0.0, anchor - shortest));
                    r.end = std::max (anchor, r.start + shortest);
                }
                break;
        }
        const bool everything = r.start <= 0.0 && r.end >= total;
        return everything ? ClipRegion {} : r;
    }

    Part getPart() const noexcept { return part; }

private:
    Part part = Part::outside;
    ClipRegion original;
    double total = 0.0, anchor = 0.0;
};
