// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

/// @file Filter.cc
///
/// @brief Group filter: tools::Filter.

#include "Harness.h"

#include <openvdb/tools/Filter.h>

#include <functional>
#include <map>

namespace bench {

void
runFilter(Context& context)
{
    using FilterT = tools::Filter<FloatGrid>;
    struct Entry
    {
        std::string name;
        int width;
        bool masked;
        std::function<void(FilterT&, const FloatGrid*)> apply;
        /// Quick rows run on a grid twice as fine
        bool finer;
    };
    const std::vector<Entry> entries = {
        {"mean 1", 1, false, [](FilterT& filter, const FloatGrid*) { filter.mean(1); }, true},
        {"mean 3", 3, false, [](FilterT& filter, const FloatGrid*) { filter.mean(3); }, true},
        {"mean 9", 9, false, [](FilterT& filter, const FloatGrid*) { filter.mean(9); }, false},
        {"gaussian 1", 1, false, [](FilterT& filter, const FloatGrid*) { filter.gaussian(1); }, false},
        {"gaussian 3", 3, false, [](FilterT& filter, const FloatGrid*) { filter.gaussian(3); }, false},
        {"gaussian 9", 9, false, [](FilterT& filter, const FloatGrid*) { filter.gaussian(9); }, false},
        {"median 1", 1, false, [](FilterT& filter, const FloatGrid*) { filter.median(1); }, false},
        {"median 9", 9, false, [](FilterT& filter, const FloatGrid*) { filter.median(9); }, false},
        {"median 12", 12, false, [](FilterT& filter, const FloatGrid*) { filter.median(12); }, false},
        {"mean 1 with mask", 1, true,
            [](FilterT& filter, const FloatGrid* mask) { filter.mean(1, 1, mask); }, true}};

    const std::string tool = "tools::Filter";
    const float fine = context.options().voxelSize;

    // The median reads thousands of voxels each, so the wide ones run on a coarser grid, the
    // widest eight times. The narrow rows that take a few milliseconds run on a finer one.
    std::map<int, FloatGrid::Ptr> spheres;
    for (const Entry& entry : entries) {
        const bool median = entry.name.rfind("median", 0) == 0;
        const float voxelSize = (median && entry.width >= 12) ? 8.0f * fine :
            (median && entry.width >= 9) ? 4.0f * fine : entry.finer ? 0.5f * fine : fine;
        const std::string name = entry.name + " " + voxelLabel(voxelSize);
        if (!context.wanted(tool, name)) continue;
        context.progress(tool, name);
        FloatGrid::Ptr& fog = spheres[int(std::lround(1.0f / voxelSize))];
        if (!fog) fog = makeFogSphere(voxelSize);
        FloatGrid::Ptr last;
        const Timing timing = context.time(
            [&]() { return fog->deepCopy(); },
            [&](FloatGrid::Ptr& grid) {
                FilterT filter(*grid);
                entry.apply(filter, entry.masked ? fog.get() : nullptr);
                last = grid;
            });
        Digest digest;
        digest.addGrid(*last);
        context.record(tool, name, timing, digest);
    }

    // The same filter on a bool grid, which has its own accumulate path
    {
        const float boolVoxelSize = 0.5f * fine;
        const std::string name = "mean 1 BoolGrid " + voxelLabel(boolVoxelSize);
        if (context.wanted(tool, name)) {
            context.progress(tool, name);
            FloatGrid::Ptr sphere = makeSphere<FloatGrid>(boolVoxelSize);
            BoolGrid::Ptr source = BoolGrid::create(false);
            source->setTransform(sphere->transform().copy());
            for (auto iter = sphere->cbeginValueOn(); iter; ++iter) {
                source->tree().setValueOn(iter.getCoord(), *iter < 0.0f);
            }
            BoolGrid::Ptr last;
            const Timing timing = context.time(
                [&]() { return source->deepCopy(); },
                [&](BoolGrid::Ptr& grid) {
                    tools::Filter<BoolGrid> filter(*grid);
                    filter.mean(1);
                    last = grid;
                });
            Digest digest;
            digest.addGrid(*last);
            context.record(tool, name, timing, digest);
        }
    }
}

} // namespace bench
