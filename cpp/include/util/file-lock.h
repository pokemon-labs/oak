#pragma once

#include <cerrno>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace FileLock {

struct FdGuard {
  int fd{-1};

  explicit FdGuard(int fd = -1) noexcept : fd{fd} {}
  FdGuard(const FdGuard &) = delete;
  FdGuard &operator=(const FdGuard &) = delete;
  FdGuard(FdGuard &&other) noexcept : fd{other.fd} { other.fd = -1; }
  FdGuard &operator=(FdGuard &&other) noexcept {
    if (this != &other) {
      reset();
      fd = other.fd;
      other.fd = -1;
    }
    return *this;
  }
  void reset() noexcept {
    if (fd >= 0) {
      flock(fd, LOCK_UN);
      close(fd);
      fd = -1;
    }
  }
  ~FdGuard() { reset(); }
};

inline auto try_open_file(const std::filesystem::path &path, size_t tries = 3) {
  for (size_t i = 0; i < tries; ++i) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd == -1) {
      std::this_thread::sleep_for(std::chrono::seconds(1));
      continue;
    }
    int rc = 0;
    do {
      rc = flock(fd, LOCK_SH);
    } while (rc == -1 && errno == EINTR);
    if (rc == -1) {
      close(fd);
      throw std::runtime_error{"Agent: could not lock file: " + path.string()};
    }
    FdGuard guard{fd};
    std::string fd_path = "/proc/self/fd/" + std::to_string(fd);
    std::ifstream file{fd_path, std::ios::in | std::ios::binary};
    if (file) {
      // guard is first so file is destroyed (closed) before guard unlocks fd
      return std::make_pair(std::move(guard), std::move(file));
    }
    guard.reset();
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
  throw std::runtime_error{"Agent: could not open file at: " + path.string()};
}

} // namespace FileLock