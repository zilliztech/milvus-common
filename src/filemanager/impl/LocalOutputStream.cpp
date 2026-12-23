#include "filemanager/impl/LocalOutputStream.h"

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <limits>
#include <vector>

#include "common/EasyAssert.h"

namespace milvus {

LocalOutputStream::LocalOutputStream(const std::string& filename) : filename_(filename) {
    stream_.open(filename_, std::ios::binary | std::ios::out);
    if (!stream_.is_open()) {
        throw SegcoreError(FileOpenFailed, "Failed to open output file: " + filename_);
    }
}

LocalOutputStream::~LocalOutputStream() {
    stream_.close();
}

size_t
LocalOutputStream::Tell() const {
    const auto position = stream_.tellp();
    if (position < 0) {
        throw SegcoreError(FileWriteFailed, "Failed to tell output position: " + filename_);
    }
    return static_cast<size_t>(position);
}

size_t
LocalOutputStream::Write(const void* ptr, size_t size) {
    if (size > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
        throw SegcoreError(Unsupported, "Output write exceeds streamsize: " + filename_);
    }
    if (!stream_.is_open() || !stream_) {
        throw SegcoreError(FileWriteFailed, "Output stream is closed or failed: " + filename_);
    }
    stream_.write(static_cast<const char*>(ptr), static_cast<std::streamsize>(size));
    if (!stream_) {
        throw SegcoreError(FileWriteFailed, "Failed to write output file: " + filename_);
    }
    return size;
}

void
LocalOutputStream::Close() {
    if (stream_.is_open()) {
        stream_.close();
    }
    if (!stream_) {
        throw SegcoreError(FileWriteFailed, "Failed to close output file: " + filename_);
    }
}

size_t
LocalOutputStream::Write(int fd, size_t size) {
    if (size > 0 && (!stream_.is_open() || !stream_)) {
        throw SegcoreError(FileWriteFailed, "Output stream is closed or failed: " + filename_);
    }
    size_t buffer_size = std::min(size, static_cast<size_t>(4096));
    std::vector<char> buffer(buffer_size);

    size_t remain_size = size;
    size_t total_write_size = 0;

    while (remain_size > 0) {
        size_t write_size = std::min(remain_size, buffer_size);
        const auto read_size = ::read(fd, buffer.data(), write_size);
        if (read_size < 0 && errno == EINTR) {
            continue;
        }
        if (read_size <= 0) {
            throw SegcoreError(FileReadFailed, "Read from fd " + std::to_string(fd) +
                                                   (read_size == 0 ? " reached EOF during copy" : " failed"));
        }
        const auto count = static_cast<size_t>(read_size);
        stream_.write(buffer.data(), static_cast<std::streamsize>(count));
        if (!stream_) {
            throw SegcoreError(FileWriteFailed, "Failed to write output file: " + filename_);
        }
        total_write_size += count;
        remain_size -= count;
    }

    return total_write_size;
}

}  // namespace milvus
