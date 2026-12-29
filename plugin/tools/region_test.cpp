// Tests for the clip selection maths (Source/ClipRegion.h). No JUCE needed.
#include "../Source/ClipRegion.h"
#include <iostream>

static int failures = 0;

static void check (const char* what, ClipRegion got, ClipRegion want)
{
    const bool same = got.isWhole() == want.isWhole()
                   && (got.isWhole() || (std::abs (got.start - want.start) < 1e-9
                                         && std::abs (got.end - want.end) < 1e-9));
    if (! same)
    {
        ++failures;
        std::cerr << "FAILED " << what << ": got " << got.start << ".." << got.end
                  << ", want " << want.start << ".." << want.end << "\n";
    }
}

int main()
{
    using Part = RegionDrag::Part;
    const double total = 60.0, tol = 0.5;
    const ClipRegion whole, r { 10.0, 20.0 };
    auto drag = [&] (ClipRegion from, double a, double b)
    { return RegionDrag (from, total, a, tol).moveTo (b); };

    check ("new region, rightwards", drag (whole, 5, 15), { 5, 15 });
    check ("new region, leftwards", drag (whole, 15, 5), { 5, 15 });
    check ("new region replaces the old one", drag (r, 30, 40), { 30, 40 });
    check ("new region, past the end", drag (whole, 50, 99), { 50, 60 });
    check ("new region, before the start", drag (whole, 10, -9), { 0, 10 });
    check ("new region has a minimum length", drag (whole, 5, 5.01), { 5, 5.25 });
    check ("minimum length at the end of the clip", drag (whole, 59.4, 59.5), { 59.4, 59.65 });

    check ("move start", drag (r, 10, 12), { 12, 20 });
    check ("move start, grabbed slightly off", drag (r, 10.3, 12.3), { 12, 20 });
    check ("start can't cross end", drag (r, 10, 30), { 19.75, 20 });
    check ("start stops at 0", drag (r, 10, -5), { 0, 20 });
    check ("move end", drag (r, 20, 25), { 10, 25 });
    check ("end can't cross start", drag (r, 20, 1), { 10, 10.25 });
    check ("end stops at the clip's end", drag (r, 20, 99), { 10, 60 });

    check ("slide", drag (r, 15, 18), { 13, 23 });
    check ("slide stops at 0", drag (r, 15, -40), { 0, 10 });
    check ("slide stops at the end", drag (r, 15, 99), { 50, 60 });

    check ("trim the whole clip from the start", drag (whole, 0, 7), { 7, 60 });
    check ("trim the whole clip from the end", drag (whole, 60, 50), { 0, 50 });
    check ("covering everything means the whole clip", drag ({ 0, 20 }, 20, 60), whole);

    // Clips shorter than the minimum can't be split up, and must not misbehave.
    check ("tiny clip", RegionDrag (whole, 0.1, 0.05, 0.0).moveTo (0.08), whole);

    // Edges stay reachable when the region is narrower than the edge zones.
    if (RegionDrag::hitTest ({ 10, 10.3 }, total, 10.0, tol) != Part::startEdge
        || RegionDrag::hitTest ({ 10, 10.3 }, total, 10.3, tol) != Part::endEdge)
    {
        ++failures;
        std::cerr << "FAILED narrow region edges\n";
    }

    std::cout << (failures == 0 ? "region tests passed\n" : "region tests FAILED\n");
    return failures == 0 ? 0 : 1;
}
