// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

#ifndef OPENVDB_IO_CODECS_TOPOLOGYCODEC_HAS_BEEN_INCLUDED
#define OPENVDB_IO_CODECS_TOPOLOGYCODEC_HAS_BEEN_INCLUDED

#include <openvdb/openvdb.h>
#include <openvdb/tree/Tree.h>
#include <openvdb/tree/LeafManager.h>
#include <openvdb/tree/NodeManager.h>
#include <openvdb/tools/NodeVisitor.h>
#include <openvdb/io/Codec.h>
#include <openvdb/Grid.h>

namespace openvdb {
OPENVDB_USE_VERSION_NAMESPACE
namespace OPENVDB_VERSION_NAME {
namespace codecs {

/// Per-read-operation state shared between readTopology() and readBuffers().
/// Stores the storage-typed background so readBuffers() can pass it directly
/// to readCompressedValues(), bypassing the stream background ptr entirely.
template<typename StorageValueT>
struct TopologyCodecData : public io::CodecData
{
    StorageValueT storageBackground{};
}; // struct TopologyCodecData

namespace internal {

template <typename TreeT>
struct WriteTopologyOp
{
    using ValueT = typename TreeT::ValueType;
    using RootT = typename TreeT::RootNodeType;
    using LeafT = typename TreeT::LeafNodeType;

    WriteTopologyOp(std::ostream& _os, bool _saveFloatAsHalf)
        : os(_os)
        , saveFloatAsHalf(_saveFloatAsHalf) { }

    void operator()(const RootT& root, size_t)
    {
        int32_t bufferCount = 1;
        os.write(reinterpret_cast<char*>(&bufferCount), sizeof(int32_t));

        background = &root.background();
        if (!saveFloatAsHalf) {
            os.write(reinterpret_cast<const char*>(background), sizeof(ValueT));
        } else {
            ValueT truncatedVal = io::truncateRealToHalf(*background);
            os.write(reinterpret_cast<const char*>(&truncatedVal), sizeof(ValueT));
        }

        const Index numTiles = root.tileCount(), numChildren = root.childCount();
        os.write(reinterpret_cast<const char*>(&numTiles), sizeof(Index));
        os.write(reinterpret_cast<const char*>(&numChildren), sizeof(Index));

        // Write tiles.
        for (auto iter = root.cbeginValueAll(); iter; ++iter) {
            const auto& ijk = iter.getCoord();
            os.write(reinterpret_cast<const char*>(ijk.asPointer()), 3 * sizeof(Int32));
            ValueT value;
            bool active = root.getTileValueUnsafe(ijk, value);
            os.write(reinterpret_cast<const char*>(&value), sizeof(ValueT));
            os.write(reinterpret_cast<const char*>(&active), sizeof(bool));
        }

        rootChildLevel = RootT::LEVEL-1;
    }

    template <typename NodeT>
    void operator()(const NodeT& node, size_t)
    {
        // Write origin for RootNode children only
        if (rootChildLevel == NodeT::LEVEL) {
            const auto& ijk = node.origin();
            os.write(reinterpret_cast<const char*>(ijk.asPointer()), 3 * sizeof(Int32));
        }

        const auto& childMask = node.getChildMask();
        const auto& valueMask = node.getValueMask();

        childMask.save(os);
        valueMask.save(os);

        {
            // Copy all of this node's values into an array.
            std::unique_ptr<ValueT[]> valuePtr(new ValueT[NodeT::NUM_VALUES]);
            ValueT* values = valuePtr.get();
            const ValueT zero = zeroVal<ValueT>();
            for (Index i = 0; i < NodeT::NUM_VALUES; ++i) {
                values[i] = (node.isChildMaskOff(i) ? node.getValueUnsafe(i) : zero);
            }
            // Compress (optionally) and write out the contents of the array.
            io::writeCompressedValues(os, values, NodeT::NUM_VALUES, valueMask, childMask, saveFloatAsHalf, background);
        }
    }

    void operator()(const LeafT& leaf, size_t)
    {
        leaf.getValueMask().save(os);
    }

    std::ostream& os;
    const bool saveFloatAsHalf;
    const ValueT* background = nullptr;
    Index rootChildLevel = std::numeric_limits<Index>::max();
}; // struct WriteTopologyOp


template <typename TreeT, typename StorageTreeT>
struct ReadTopologyOp
{
    using ValueT = typename TreeT::ValueType;
    using RootT = typename TreeT::RootNodeType;
    using LeafT = typename TreeT::LeafNodeType;
    using StorageValueT = typename StorageTreeT::ValueType;

    // A ValueMask target records active state, not cast storage values: value
    // must equal active state at every level, so the background and tile/node
    // values are forced from activity instead of being converted from storage.
    static constexpr bool isMaskTarget = std::is_same_v<typename TreeT::BuildType, ValueMask>;

    ReadTopologyOp(std::istream& _is, bool _saveFloatAsHalf, io::ReadDiagnostics& _diagnostics,
            const std::string& _gridName)
        : is(_is)
        , saveFloatAsHalf(_saveFloatAsHalf)
        , diagnostics(_diagnostics)
        , gridName(_gridName) { }

    void operator()(RootT& root)
    {
        using ChildT = typename RootT::ChildNodeType;

        int32_t bufferCount;
        is.read(reinterpret_cast<char*>(&bufferCount), sizeof(int32_t));
        if (bufferCount != 1) {
            diagnostics.addWarning(gridName, "multi-buffer trees are no longer supported");
        }

        // Delete the existing tree.
        root.clear();

        // Read a RootNode that was stored in the current format.

        is.read(reinterpret_cast<char*>(&storageBackground), sizeof(StorageValueT));
        if constexpr (isMaskTarget) {
            background = false;
        } else {
            background = static_cast<ValueT>(storageBackground);
        }

        Index numTiles = 0, numChildren = 0;
        is.read(reinterpret_cast<char*>(&numTiles), sizeof(Index));
        is.read(reinterpret_cast<char*>(&numChildren), sizeof(Index));
        if (!is) OPENVDB_THROW(IoError, "unexpected end of stream while reading root node counts");

        Int32 vec[3];
        StorageValueT value;
        bool active;

        // Read tiles.
        for (Index n = 0; n < numTiles; ++n) {
            is.read(reinterpret_cast<char*>(vec), 3 * sizeof(Int32));
            is.read(reinterpret_cast<char*>(&value), sizeof(StorageValueT));
            is.read(reinterpret_cast<char*>(&active), sizeof(bool));
            if (!is) OPENVDB_THROW(IoError, "unexpected end of stream while reading root tiles");
            Coord origin(vec);
            if constexpr (isMaskTarget) {
                root.addTile(origin, active, active);
            } else if constexpr (std::is_same_v<ValueT, StorageValueT>) {
                root.addTile(origin, value, active);
            } else {
                root.addTile(origin, static_cast<ValueT>(value), active);
            }
        }

        // Read child nodes.
        for (Index n = 0; n < numChildren; ++n) {
            is.read(reinterpret_cast<char*>(vec), 3 * sizeof(Int32));
            // A failed read stays failed, so this also catches the end of the
            // stream inside the previous child.
            if (!is) OPENVDB_THROW(IoError, "unexpected end of stream while reading root children");
            Coord origin(vec);
            ChildT* child = new ChildT(PartialCreate(), origin, background);
            (*this)(*child);
            root.addChild(child);
        }
    }

    template <typename NodeT>
    void operator()(NodeT& node)
    {
        using ChildT = typename NodeT::ChildNodeType;
        using NodeMaskT = typename NodeT::NodeMaskType;

        NodeMaskT childMask, valueMask;
        childMask.load(is);
        valueMask.load(is);
        node.setValueMaskUnsafe(valueMask);

        const bool oldVersion =
            (io::getFormatVersion(is) < OPENVDB_FILE_VERSION_NODE_MASK_COMPRESSION);
        const Index numValues = (oldVersion ? childMask.countOff() : NodeT::NUM_VALUES);
        {
            // Read in (and uncompress, if necessary) all of this node's values
            // into a contiguous array.
            std::unique_ptr<StorageValueT[]> valuePtr(new StorageValueT[numValues]);
            StorageValueT* values = valuePtr.get();
            io::readCompressedValues(is, values, numValues, valueMask, saveFloatAsHalf, &storageBackground);

            // Copy values from the array into this node's table.  For a
            // ValueMask target the decoded values array is only read to keep
            // the stream position correct; the value comes from the value
            // mask instead, so that value equals active state.
            if (oldVersion) {
                // The node's member child mask is still empty at this point
                // (PartialCreate; setChildUnsafe runs below), so iterate the
                // local childMask's off-bits to match the legacy ordering and
                // avoid over-reading the countOff-sized values array.
                Index n = 0;
                for (auto iter = childMask.beginOff(); iter; ++iter) {
                    if constexpr (isMaskTarget) {
                        node.setValueOnlyUnsafe(iter.pos(), valueMask.isOn(iter.pos()));
                    } else {
                        node.setValueOnlyUnsafe(iter.pos(), static_cast<ValueT>(values[n]));
                    }
                    ++n;
                }
                OPENVDB_ASSERT(n == numValues);
            } else {
                for (auto iter = node.beginValueAll(); iter; ++iter) {
                    if constexpr (isMaskTarget) {
                        node.setValueOnlyUnsafe(iter.pos(), valueMask.isOn(iter.pos()));
                    } else {
                        node.setValueOnlyUnsafe(iter.pos(), static_cast<ValueT>(values[iter.pos()]));
                    }
                }
            }
        }

        // Read in all child nodes and insert them into the table at their proper locations.
        // Register the child before recursing so that node's destructor frees it on a throw.
        for (auto iter = childMask.beginOn(); iter; ++iter) {
            Coord origin = node.offsetToGlobalCoord(iter.pos());
            auto* child = new ChildT(PartialCreate(), origin, background);
            node.setChildUnsafe(iter.pos(), child);
            (*this)(*child);
        }
    }

    void operator()(LeafT& leaf)
    {
        typename LeafT::NodeMaskType valueMask;
        valueMask.load(is);
        leaf.setValueMask(valueMask);
    }

    std::istream& is;
    bool saveFloatAsHalf;
    ValueT background;
    StorageValueT storageBackground;
    io::ReadDiagnostics& diagnostics;
    std::string gridName;
}; // struct ReadTopologyOp

template <typename TreeT>
struct SetTilesToBackgroundOp
{
    using RootT = typename TreeT::RootNodeType;
    using LeafT = typename TreeT::LeafNodeType;
    using ValueT = typename TreeT::ValueType;

    explicit SetTilesToBackgroundOp(const ValueT& background)
        : mBackground(background) { }

    bool operator()(RootT& root, size_t) const
    {
        for (auto it = root.beginValueAll(); it; ++it) {
            it.setValue(mBackground);
        }
        return true;
    }

    template<typename NodeT>
    bool operator()(NodeT& node, size_t) const
    {
        for (Index i = 0; i < NodeT::NUM_VALUES; ++i) {
            if (node.isChildMaskOff(i)) {
                node.setValueOnlyUnsafe(i, mBackground);
            }
        }
        return true;
    }

    bool operator()(LeafT&, size_t) const { return true; }

private:
    const ValueT mBackground;
}; // struct SetTilesToBackgroundOp

template<typename TreeT>
void setTilesToBackground(TreeT& tree)
{
    const typename TreeT::ValueType& background = tree.root().background();
    SetTilesToBackgroundOp<TreeT> op(background);
    tree::DynamicNodeManager<TreeT> nodeManager(tree);
    nodeManager.foreachTopDown(op);
}

// Free-standing function for read case (supports type conversion via StorageGridT).
// codecData receives the storage-typed background value so readBuffers() callers
// can pass it explicitly to readCompressedValues(), avoiding the stream background ptr.
template<typename GridT, typename StorageGridT = GridT>
void topologyCodecReadTopology(GridBase& gridBase, std::istream& is, const io::ReadOptions& options,
    io::ReadDiagnostics& diagnostics, TopologyCodecData<typename StorageGridT::TreeType::ValueType>& codecData)
{
    io::checkFormatVersion(is);

    GridT& grid = static_cast<GridT&>(gridBase);
    grid.tree().clearAllAccessors();

    internal::ReadTopologyOp<typename GridT::TreeType, typename StorageGridT::TreeType> readTopologyOp(is, grid.saveFloatAsHalf(), diagnostics, grid.getName());
    readTopologyOp(grid.tree().root());

    // Restore the (value-typed) background on the root.  ReadTopologyOp only reads
    // the on-disk background into a local; without this the grid would retain the
    // default background from GridT::create().  Pass updateChildNodes=false so the
    // already-populated child nodes are left untouched.
    grid.tree().root().setBackground(readTopologyOp.background, /*updateChildNodes=*/false);

    // Copy storageBackground out of the stack-local ReadTopologyOp into codecData
    // so it stays alive until readBuffers() completes.  readBuffers() passes it
    // explicitly to readCompressedValues(), so the stream background ptr is never
    // used and setGridBackgroundValuePtr() is not needed in the codec path.
    codecData.storageBackground = readTopologyOp.storageBackground;

    if (options.readMode == io::ReadMode::TopologyOnly) {
        internal::setTilesToBackground(grid.tree());
        // allocate leaf buffers in parallel and fill with the background value;
        // ReadTopologyOp uses PartialCreate which leaves buffers unallocated.
        // (skip BoolGrids/MaskGrids whose buffers are bit masks that are always
        // allocated and so provide no empty()/allocate())
        if constexpr (!std::is_same_v<typename GridT::TreeType::ValueType, bool>) {
            const auto background = grid.tree().root().background();
            tree::LeafManager<typename GridT::TreeType> leafManager(grid.tree());
            leafManager.foreach([&background](auto& leaf, size_t) {
                if (leaf.buffer().empty()) {
                    leaf.buffer().allocate();
                    leaf.buffer().fill(background);
                }
            });
        }
        return;
    }
}

// Free-standing function for write case (no StorageGridT needed)
template<typename GridT>
void topologyCodecWriteTopology(const GridBase& gridBase, std::ostream& os)
{
    const GridT& grid = static_cast<const GridT&>(gridBase);
    using TreeType = typename GridT::TreeType;

    internal::WriteTopologyOp<TreeType> writeTopologyOp(os, grid.saveFloatAsHalf());
    tools::visitNodesDepthFirst(grid.tree(), writeTopologyOp);
}

} // namespace internal

template <typename GridT, typename StorageGridT = GridT, io::CodecMode Mode = io::CodecMode::ReadWrite>
struct TopologyCodec : public io::Codec
{
    using StorageValueT = typename StorageGridT::TreeType::ValueType;
    using Ptr = std::unique_ptr<TopologyCodec<GridT, StorageGridT, Mode>>;

    ~TopologyCodec() noexcept = default;

    io::CodecData::Ptr createData() override
    {
        auto data = std::make_unique<TopologyCodecData<StorageValueT>>();
        data->grid = GridT::create();
        return data;
    }

    void readTopology(std::istream& is, io::CodecData& data, const io::ReadOptions& options,
        io::ReadDiagnostics& diagnostics) const final
    {
        // Warn when a conversion readMode was requested but this codec is a
        // non-conversion instance (GridT == StorageGridT), meaning no conversion
        // codec was registered for this grid type and we are falling back to the
        // original type.
        if constexpr (std::is_same_v<GridT, StorageGridT>) {
            if (options.readMode == io::ReadMode::Half ||
                options.readMode == io::ReadMode::Bool ||
                options.readMode == io::ReadMode::Mask)
            {
                const std::string modeStr =
                    options.readMode == io::ReadMode::Half ? "Half" :
                    options.readMode == io::ReadMode::Bool ? "Bool" : "Mask";
                diagnostics.addWarning(data.grid->getName(),
                    "ReadMode::" + modeStr + " conversion is not supported for grid type '"
                    + GridT::gridType() + "'; reading as original type");
            }
        }
        auto& topoData = static_cast<TopologyCodecData<StorageValueT>&>(data);
        internal::topologyCodecReadTopology<GridT, StorageGridT>(*data.grid, is, options, diagnostics, topoData);
    }

    void writeTopology(std::ostream& os, const GridBase& gridBase, const io::WriteOptions&) const final
    {
        // Disable implementation when read only. The body must live inside the
        // negated if constexpr branch so it is not instantiated for read-only
        // codecs; a bare `if constexpr (...) return;` still instantiates what
        // follows.
        if constexpr (Mode != io::CodecMode::ReadOnly) {
            internal::topologyCodecWriteTopology<GridT>(gridBase, os);
        }
    }
}; // struct TopologyCodec


} // namespace codecs
} // namespace OPENVDB_VERSION_NAME
} // namespace openvdb

#endif // OPENVDB_IO_CODECS_TOPOLOGYCODEC_HAS_BEEN_INCLUDED
