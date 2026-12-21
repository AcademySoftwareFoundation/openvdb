// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

#ifndef OPENVDB_UTIL_NAME_HAS_BEEN_INCLUDED
#define OPENVDB_UTIL_NAME_HAS_BEEN_INCLUDED

#include <openvdb/Platform.h>
#include <openvdb/version.h>
#include <openvdb/Exceptions.h>
#include <algorithm>
#include <cstdint>
#include <string>
#include <iostream>
#include <limits>
#include <vector>
#include <set>
#include <algorithm>

namespace openvdb {
OPENVDB_USE_VERSION_NAMESPACE
namespace OPENVDB_VERSION_NAME {

typedef std::string Name;

namespace internal {

/// Read @a size bytes into @a buffer without trusting @a size. Small reads use one
/// call. For large reads each chunk is the size already read, so the buffer doubles
/// and is never more than twice the bytes the stream has provided.
/// @a size is signed so that a negative value from a caller throws instead of
/// reading the whole stream.
template<typename BufferT>
inline void
readSizedBuffer(std::istream& is, BufferT& buffer, int64_t size, const char* what)
{
    if (size < 0 || uint64_t(size) > uint64_t(buffer.max_size())) {
        OPENVDB_THROW(IoError, "invalid size " << size << " while reading " << what);
    }
    const size_t totalBytes = size_t(size);
    constexpr size_t minimumChunk = size_t(64) << 10;
    buffer.clear();
    size_t bytesRead = 0;
    while (bytesRead < totalBytes) {
        const size_t chunk =
            std::min(totalBytes - bytesRead, std::max(minimumChunk, bytesRead));
        buffer.resize(bytesRead + chunk);
        is.read(reinterpret_cast<char*>(&buffer[bytesRead]), std::streamsize(chunk));
        if (!is) {
            OPENVDB_THROW(IoError, "unexpected end of stream while reading "
                << what << " (" << size << " bytes expected)");
        }
        bytesRead += chunk;
    }
    // Growing in chunks can leave up to twice the needed capacity. Small reads
    // are sized in one step, and shrinking them would reallocate every short string.
    if (totalBytes > minimumChunk) buffer.shrink_to_fit();
}

/// A string length of this value is reserved to mark a 64-bit length in a later format.
constexpr uint32_t reservedStringSize = std::numeric_limits<uint32_t>::max();

} // namespace internal


inline Name
readString(std::istream& is)
{
    uint32_t size = 0;
    is.read(reinterpret_cast<char*>(&size), sizeof(uint32_t));
    if (!is) OPENVDB_THROW(IoError, "unexpected end of stream while reading a string length");
    if (size == internal::reservedStringSize) {
        OPENVDB_THROW(IoError, "64-bit string lengths are not supported");
    }
    Name buffer;
    internal::readSizedBuffer(is, buffer, size, "string");
    return buffer;
}


inline void
writeString(std::ostream& os, const Name& name)
{
    if (name.size() >= size_t(internal::reservedStringSize)) {
        OPENVDB_THROW(IoError, "string of " << name.size()
            << " bytes is too long to write");
    }
    uint32_t size = uint32_t(name.size());
    os.write(reinterpret_cast<char*>(&size), sizeof(uint32_t));
    os.write(&name[0], size);
}

namespace string {

template <typename ContainerT>
inline void split(ContainerT& out, const std::string& in, const char delim)
{
    out.clear();
    if (in.empty()) return;
    std::string::size_type pos = 0u, old = 0u;
    while ((pos = in.find(delim, pos)) != std::string::npos) {
        out.insert(out.end(), in.substr(old, (pos-old)));
        old = ++pos;
    }
    // last element
    out.insert(out.end(), in.substr(old, in.length()-old));
}

template <typename ContainerT>
inline void split(ContainerT& out, const std::string& in, const std::set<char>& delims)
{
    out.clear();
    if (in.empty()) return;
    std::string::size_type pos = 0u, old = 0u;
    const std::string seq(delims.begin(), delims.end());
    while ((pos = in.find_first_of(seq, pos)) != std::string::npos) {
        out.insert(out.end(), in.substr(old, (pos-old)));
        old = ++pos;
    }
    // last element
    out.insert(out.end(), in.substr(old, in.length()-old));
}

inline bool starts_with(const std::string& in, const std::string& start)
{
    if (start.length() > in.length()) return false;
    return std::equal(start.begin(), start.end(), in.begin());
}

inline bool ends_with(const std::string& in, const std::string& end)
{
    if (end.length() > in.length()) return false;
    return std::equal(end.rbegin(), end.rend(), in.rbegin());
}

inline void trim(std::string& s)
{
    // ltrim
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), [](int ch) {
        return !std::isspace(ch);
    }));

    // rtrim
    s.erase(std::find_if(s.rbegin(), s.rend(), [](int ch) {
        return !std::isspace(ch);
    }).base(), s.end());
}

inline void to_lower(std::string& s)
{
    std::transform(s.begin(), s.end(), s.begin(),
        [](auto c){ return std::tolower(c); });
}

} // util

} // namespace OPENVDB_VERSION_NAME
} // namespace openvdb

#endif // OPENVDB_UTIL_NAME_HAS_BEEN_INCLUDED
