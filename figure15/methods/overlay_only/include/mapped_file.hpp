#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace overlay_only {

// Immutable graph storage. The index loader visits every record before timing;
// search uses exactly the same node/edge bytes as the ordinary HNSW loader.
class MappedFile {
public:
    char* data = nullptr;
    std::size_t size = 0;

    explicit MappedFile(const std::string& path) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open graph mapping: " + path);
        struct stat st{};
        if (::fstat(fd, &st) || st.st_size <= 0) {
            ::close(fd);
            throw std::runtime_error("Cannot stat graph mapping: " + path);
        }
        size = static_cast<std::size_t>(st.st_size);
        void* address = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (address == MAP_FAILED) throw std::runtime_error("Cannot map graph: " + path);
        data = static_cast<char*>(address);
    }

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    ~MappedFile() { if (data) ::munmap(data, size); }
};

}  // namespace overlay_only
