#include "strata/core/conversation_file.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/progress.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <unordered_map>
#include <optional>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#endif
#endif

// Format v1 stores integers and floats as this machine holds them in memory; it is defined as little-endian with
// IEEE-754 floats, so a build where that is not the memory layout is refused rather than writing another format.
static_assert(std::endian::native == std::endian::little, "session files (format v1) are little-endian only");
static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559,
              "session files (format v1) need IEEE-754 floats");

namespace strata::core {
namespace {
constexpr char kMagic[8] = {'S', 'T', 'R', 'S', 'E', 'S', 'S', '\x01'};
constexpr char kEnd[8] = {'S', 'T', 'R', 'S', 'E', 'N', 'D', '\x01'};
constexpr uint32_t kVersion = 1;
constexpr size_t kHeader = 64, kTrailer = 16;

// Progress for a transfer: one report after every block that was handed to (or read from) the OS, whatever its size
// - the last, partial block included - so a small file reports too, and each report follows real movement.
class Ticker {
public:
    explicit Ticker(const SessionProgress& fn) : fn_(fn) {}
    void operator()(uint64_t done, uint64_t total) { if (fn_) fn_(done, total); }
private:
    SessionProgress fn_;
};

SessionError errno_kind(int e) {
    switch (e) {
        case ENOSPC:
#ifdef EDQUOT
        case EDQUOT:
#endif
        case EFBIG: return SessionError::storage;
        case ENOMEM: return SessionError::memory;
        default: return SessionError::io;
    }
}

constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full, P3 = 0x165667B19E3779F9ull,
                   P4 = 0x85EBCA77C2B2AE63ull, P5 = 0x27D4EB2F165667C5ull;
uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
uint64_t round1(uint64_t acc, uint64_t w) { return rotl(acc + w * P2, 31) * P1; }
uint64_t load64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// ---- file I/O in aligned 16 MiB blocks.  Linux: O_DIRECT when the filesystem takes it (no page cache, so a
// 1.2 GB session neither evicts other files nor is charged to the engine's memory cgroup), buffered I/O otherwise
// (tmpfs, a filesystem that refuses an aligned direct transfer, or STRATA_SESSION_BUFFERED=1).  Windows and other
// systems: ordinary buffered I/O, same blocks.
constexpr size_t kAlign = 4096, kBlock = 16u << 20;
#ifdef _WIN32
struct AlignedFree { void operator()(uint8_t* p) const { _aligned_free(p); } };
using Aligned = std::unique_ptr<uint8_t, AlignedFree>;
Aligned aligned_block() { return Aligned(static_cast<uint8_t*>(_aligned_malloc(kBlock, kAlign))); }
#else
struct AlignedFree { void operator()(uint8_t* p) const { std::free(p); } };
using Aligned = std::unique_ptr<uint8_t, AlignedFree>;
Aligned aligned_block() { return Aligned(static_cast<uint8_t*>(std::aligned_alloc(kAlign, kBlock))); }
#endif

uint64_t random64() {
    std::random_device rd;
    uint64_t r = (uint64_t(rd()) << 32) ^ rd();
    r ^= (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() * P1;
#ifdef _WIN32
    r ^= (uint64_t) _getpid() * P2;
#else
    r ^= (uint64_t) ::getpid() * P2;
#endif
    return r;
}

// The temporary name beside the destination: hidden (a leading dot, which the server never accepts as a session
// name), unique, and short enough for any filesystem whatever the destination's length.
std::string temp_name(const std::string& leaf) {
    size_t keep = std::min<size_t>(leaf.size(), 64);
    while (keep > 0 && keep < leaf.size() && (uint8_t(leaf[keep]) & 0xC0) == 0x80) --keep;   // whole UTF-8 chars
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) random64());
    return "." + leaf.substr(0, keep) + "." + hex + ".tmp";
}

// a test's injected failure at `step`: its errno value (0 = none)
int injected(const std::function<int(const char*)>* fault, const char* step) {
    return fault && *fault ? (*fault)(step) : 0;
}

bool split_path(const std::string& path, std::string& dir, std::string& leaf, std::string& error) {
    const size_t cut = path.find_last_of(
#ifdef _WIN32
        "/\\"
#else
        "/"
#endif
    );
    dir = cut == std::string::npos ? std::string() : path.substr(0, cut == 0 ? 1 : cut);
    leaf = cut == std::string::npos ? path : path.substr(cut + 1);
    if (leaf.empty() || leaf == "." || leaf == "..") { error = "session file: " + path + " names no file"; return false; }
    return true;
}

#ifdef _WIN32
// paths reach the engine as UTF-8 (the server writes its commands as UTF-8); invalid UTF-8 is refused, not replaced
bool wide(const std::string& s, std::wstring& w) {
    w.clear();
    if (s.empty()) return true;
    if (s.size() > (size_t) INT_MAX) return false;
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return false;
    w.assign((size_t) n, L'\0');
    return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), w.data(), n) == n;
}

SessionError win_kind(DWORD code) {
    switch (code) {
        case ERROR_DISK_FULL: case ERROR_HANDLE_DISK_FULL: case ERROR_FILE_TOO_LARGE: return SessionError::storage;
        case ERROR_NOT_ENOUGH_MEMORY: case ERROR_OUTOFMEMORY: return SessionError::memory;
        default: return SessionError::io;
    }
}

std::string last_error(DWORD code = GetLastError()) {
    char msg[256] = {};
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, msg,
                                   sizeof msg, nullptr);
    std::string s(msg, n);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '.')) s.pop_back();
    return s.empty() ? "error " + std::to_string(code) : s;
}

class RawFile {
public:
    ~RawFile() { close(); }
    // a new file that did not exist (CREATE_NEW: never an existing file or link)
    bool create_new(const std::wstring& path) {
        h_ = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        return true;
    }
    // a session to restore: the name itself is opened, never what a link or reparse point there points to; it must be
    // an ordinary disk file with one name
    bool open_session(const std::string& path, uint64_t& size) {
        std::wstring w;
        if (!wide(path, w)) { refused_ = true; error_ = "the path is not valid UTF-8"; return false; }
        h_ = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(h_, &info)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) { refused_ = true; error_ = "a link or reparse point, not a file"; return false; }
        if ((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || GetFileType(h_) != FILE_TYPE_DISK) {
            refused_ = true;
            error_ = "not a regular file";
            return false;
        }
        if (info.nNumberOfLinks != 1) { refused_ = true; error_ = "the file has more than one name (hard link)"; return false; }
        size = (uint64_t(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
        return true;
    }
    // a model input: links followed (model folders are often linked)
    bool open_model(const std::string& path, uint64_t& size) {
        std::wstring w;
        if (!wide(path, w)) { refused_ = true; error_ = "the path is not valid UTF-8"; return false; }
        h_ = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                         nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            const DWORD code = GetLastError();
            missing_ = code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND;
            kind_ = win_kind(code); error_ = last_error(code);
            return false;
        }
        LARGE_INTEGER s{};
        if (!GetFileSizeEx(h_, &s)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        size = (uint64_t) s.QuadPart;
        return true;
    }
    bool is_open() const { return h_ != INVALID_HANDLE_VALUE; }
    bool direct() const { return false; }
    bool write_all(const uint8_t* p, size_t n) {
        while (n) {
            DWORD w = 0;
            const DWORD want = (DWORD) std::min<size_t>(n, size_t(1) << 30);
            if (!WriteFile(h_, p, want, &w, nullptr) || w == 0) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
            p += w; n -= w;
        }
        return true;
    }
    // bytes read, 0 at the end of the file, -1 on error
    long long read_some(uint8_t* p, size_t n) {
        DWORD r = 0;
        if (!ReadFile(h_, p, (DWORD) std::min<size_t>(n, size_t(1) << 30), &r, nullptr)) {
            { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
            return -1;
        }
        return (long long) r;
    }
    bool read_at(uint64_t offset, uint8_t* p, size_t n) {
        LARGE_INTEGER at{};
        at.QuadPart = (LONGLONG) offset;
        if (!SetFilePointerEx(h_, at, nullptr, FILE_BEGIN)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        while (n) {
            const long long r = read_some(p, n);
            if (r <= 0) { if (r == 0) error_ = "file ends early"; return false; }
            p += r; n -= (size_t) r;
        }
        return true;
    }
    bool truncate(uint64_t n) {
        LARGE_INTEGER at{};
        at.QuadPart = (LONGLONG) n;
        if (SetFilePointerEx(h_, at, nullptr, FILE_BEGIN) && SetEndOfFile(h_)) return true;
        { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        return false;
    }
    bool sync() {
        if (FlushFileBuffers(h_)) return true;
        { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        return false;
    }
    bool close() {
        if (h_ == INVALID_HANDLE_VALUE) return true;
        const bool ok = CloseHandle(h_) != 0;
        if (!ok) { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        h_ = INVALID_HANDLE_VALUE;
        return ok;
    }
    const std::string& error() const { return error_; }
    bool missing() const { return missing_; }
    SessionError kind() const { return kind_; }
    // a validation refusal (a link, not a regular file, ...): bad input, not an I/O failure
    bool refused() const { return refused_; }
private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
    SessionError kind_ = SessionError::io;
    bool refused_ = false;
    bool missing_ = false;
    std::string error_;
};

// Where the file is published.  MoveFileExW replaces an existing destination (std::rename does not on Windows); the
// replacement is a rename on one volume, but Windows promises no transaction on every filesystem.  A directory cannot
// be flushed on Windows: the file's data was flushed (FlushFileBuffers) before the move, and the move is write-through.
class Publisher {
public:
    bool open(const std::string& path, std::string& error) {
        std::string dir, leaf;
        if (!split_path(path, dir, leaf, error)) return false;
        std::wstring wdir, wleaf;
        if (!wide(dir, wdir) || !wide(leaf, wleaf)) { error = "session file: the path is not valid UTF-8"; return false; }
        prefix_ = wdir.empty() ? std::wstring() : (wdir.back() == L'\\' || wdir.back() == L'/' ? wdir : wdir + L"\\");
        final_ = prefix_ + wleaf;
        leaf_ = leaf;
        return true;
    }
    bool create_temp(RawFile& f, std::string& error) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            std::wstring name;
            wide(temp_name(leaf_), name);
            temp_ = prefix_ + name;
            if (f.create_new(temp_)) { own_ = true; return true; }
            if (GetLastError() != ERROR_FILE_EXISTS && GetLastError() != ERROR_ALREADY_EXISTS) break;
        }
        error = f.error();
        return false;
    }
    bool publish(std::string& error, bool, SessionStatus& st, const std::function<int(const char*)>* fault) {
        if (const int e = injected(fault, "rename")) { error = std::strerror(e); st.error = errno_kind(e); return false; }
        if (MoveFileExW(temp_.c_str(), final_.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            own_ = false;
            st.published = true;
            // Windows has no folder flush; a test can still make this step fail after the move
            if (const int e = injected(fault, "dir_flush")) {
                error = std::string("flushing the directory: ") + std::strerror(e);
                st.error = errno_kind(e);
                return false;
            }
            return true;
        }
        const DWORD c = GetLastError();
        st.error = win_kind(c);
        error = last_error(c);
        return false;
    }
    SessionError kind() const { return SessionError::io; }
    ~Publisher() { if (own_) DeleteFileW(temp_.c_str()); }   // only the temporary file this call created
private:
    std::wstring prefix_, final_, temp_;
    std::string leaf_;
    bool own_ = false;
};

bool free_space(const std::string& path, uint64_t& out) {
    std::wstring w;
    if (!wide(session_free_space_dir(path, true), w)) return false;
    ULARGE_INTEGER avail{};
    if (!GetDiskFreeSpaceExW(w.empty() ? nullptr : w.c_str(), &avail, nullptr, nullptr)) return false;
    out = avail.QuadPart;
    return true;
}
#else
#ifndef O_DIRECT
#define O_DIRECT 0            // not offered by this system: buffered I/O
#endif

bool buffered_forced() {
    const char* e = std::getenv("STRATA_SESSION_BUFFERED");
    return e != nullptr && e[0] == '1';
}

static_assert(sizeof(off_t) >= 8, "session files need 64-bit file offsets (large-file support)");

class RawFile {
public:
    ~RawFile() { close(); }
    // a new file that did not exist (O_CREAT|O_EXCL: never an existing file or link), readable by its owner only
    bool create_new(int dirfd, const std::string& name) {
        fd_ = ::openat(dirfd, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd_ < 0) { kind_ = errno_kind(errno); error_ = std::strerror(errno); return false; }
        try_direct();
        return true;
    }
    // a session to restore: the name itself is opened, never what a symbolic link there points to; it must be a
    // regular file with one name (no hard link to a file elsewhere).  Checked on the opened descriptor.
    bool open_session(const std::string& path, uint64_t& size) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);   // NONBLOCK: a FIFO cannot hang
        if (fd_ < 0) {
            refused_ = errno == ELOOP;
            kind_ = errno_kind(errno);
            error_ = errno == ELOOP ? std::string("a symbolic link, not a file") : std::string(std::strerror(errno));
            return false;
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) { error_ = std::strerror(errno); return false; }
        if (!S_ISREG(st.st_mode)) { refused_ = true; error_ = "not a regular file"; return false; }
        if (st.st_nlink != 1) { refused_ = true; error_ = "the file has more than one name (hard link)"; return false; }
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl >= 0) ::fcntl(fd_, F_SETFL, fl & ~O_NONBLOCK);
        size = (uint64_t) st.st_size;
        try_direct();
        return true;
    }
    // a model input: links followed (model folders are often linked)
    bool open_model(const std::string& path, uint64_t& size) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) { missing_ = errno == ENOENT; kind_ = errno_kind(errno); error_ = std::strerror(errno); return false; }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) { error_ = std::strerror(errno); return false; }
        if (!S_ISREG(st.st_mode)) { error_ = "not a regular file"; return false; }
        size = (uint64_t) st.st_size;
        return true;
    }
    bool is_open() const { return fd_ >= 0; }
    bool direct() const { return direct_; }
    bool write_all(const uint8_t* p, size_t n) {
        while (n) {
            const ssize_t w = ::write(fd_, p, n);
            if (w < 0 && errno == EINTR) continue;
            // a filesystem that took O_DIRECT at open but refuses this transfer: nothing was written, go buffered
            if (w < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            if (w <= 0) { kind_ = w < 0 ? errno_kind(errno) : SessionError::io; error_ = w < 0 ? std::strerror(errno) : "short write"; return false; }
            p += w; n -= (size_t) w;
        }
        return true;
    }
    // bytes read, 0 at the end of the file, -1 on error
    long long read_some(uint8_t* p, size_t n) {
        for (;;) {
            const ssize_t r = ::read(fd_, p, n);
            if (r < 0 && errno == EINTR) continue;
            if (r < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            if (r < 0) { kind_ = errno_kind(errno); error_ = std::strerror(errno); }
            return (long long) r;
        }
    }
    bool read_at(uint64_t offset, uint8_t* p, size_t n) {
        while (n) {
            const ssize_t r = ::pread(fd_, p, n, (off_t) offset);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { kind_ = r < 0 ? errno_kind(errno) : SessionError::io; error_ = r < 0 ? std::strerror(errno) : "file ends early"; return false; }
            p += r; n -= (size_t) r; offset += (uint64_t) r;
        }
        return true;
    }
    bool truncate(uint64_t n) {
        if (::ftruncate(fd_, (off_t) n) == 0) return true;
        kind_ = errno_kind(errno);
        error_ = std::strerror(errno);
        return false;
    }
    bool sync() {
        if (::fsync(fd_) == 0) return true;
        kind_ = errno_kind(errno);
        error_ = std::strerror(errno);
        return false;
    }
    bool close() {
        if (fd_ < 0) return true;
        const bool ok = ::close(fd_) == 0;
        if (!ok) { kind_ = errno_kind(errno); error_ = std::strerror(errno); }
        fd_ = -1;
        return ok;
    }
    const std::string& error() const { return error_; }
    bool missing() const { return missing_; }
    SessionError kind() const { return kind_; }
    // a validation refusal (a link, not a regular file, ...): bad input, not an I/O failure
    bool refused() const { return refused_; }
private:
    // O_DIRECT is switched on the open descriptor: a filesystem that refuses it (EINVAL, e.g. tmpfs) keeps buffered
    // I/O, and the file is never opened twice
    void try_direct() {
        if (O_DIRECT == 0 || buffered_forced()) return;
        const int fl = ::fcntl(fd_, F_GETFL);
        direct_ = fl >= 0 && ::fcntl(fd_, F_SETFL, fl | O_DIRECT) == 0;
    }
    bool leave_direct() {
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl < 0 || ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) != 0) return false;
        direct_ = false;
        return true;
    }
    int fd_ = -1;
    bool direct_ = false, missing_ = false, refused_ = false;
    SessionError kind_ = SessionError::io;
    std::string error_;
};

// The destination directory is opened once; the temporary file is created in it exclusively, renamed over the
// final name in the same directory (a symbolic link at the final name is replaced, never written through), and the
// directory is flushed after the rename so the new name survives a power loss.
class Publisher {
public:
    bool open(const std::string& path, std::string& error) {
        std::string dir;
        if (!split_path(path, dir, leaf_, error)) return false;
        dirfd_ = ::open(dir.empty() ? "." : dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dirfd_ < 0) {
            kind_ = errno_kind(errno);
            error = "session file: cannot open the directory of " + path + ": " + std::strerror(errno);
            return false;
        }
        return true;
    }
    bool create_temp(RawFile& f, std::string& error) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            temp_ = temp_name(leaf_);
            if (f.create_new(dirfd_, temp_)) { own_ = true; return true; }
            if (errno != EEXIST) break;
        }
        error = f.error();
        return false;
    }
    bool publish(std::string& error, bool durable, SessionStatus& st, const std::function<int(const char*)>* fault) {
        int e = injected(fault, "rename");
        if (e || ::renameat(dirfd_, temp_.c_str(), dirfd_, leaf_.c_str()) != 0) {
            if (!e) e = errno;
            error = std::strerror(e);
            st.error = errno_kind(e);
            return false;
        }
        own_ = false;
        st.published = true;   // the new file is at its name now: a failure below cannot bring the old one back
        if (!durable) return true;
        e = injected(fault, "dir_flush");
        if (!e && ::fsync(dirfd_) != 0) e = errno;
        if (e == EINVAL) { st.dir_flush_unsupported = true; return true; }   // this filesystem cannot flush a folder
        if (e) {
            error = std::string("flushing the directory: ") + std::strerror(e);
            st.error = errno_kind(e);
            return false;
        }
        return true;
    }
    SessionError kind() const { return kind_; }
    ~Publisher() {
        if (own_) ::unlinkat(dirfd_, temp_.c_str(), 0);   // only the temporary file this call created
        if (dirfd_ >= 0) ::close(dirfd_);
    }
private:
    int dirfd_ = -1;
    std::string leaf_, temp_;
    bool own_ = false;
    SessionError kind_ = SessionError::io;
};

bool free_space(const std::string& path, uint64_t& out) {
    struct statvfs s {};
    if (::statvfs(session_free_space_dir(path, false).c_str(), &s) != 0) return false;
    out = (uint64_t) s.f_bavail * (uint64_t) s.f_frsize;
    return true;
}
#endif

class FileSink {
public:
    explicit FileSink(RawFile& f) : buf_(aligned_block()), f_(f) {}
    bool ok() const { return buf_ != nullptr; }
    std::string error() const {
        if (!buf_) return "out of memory for the write buffer";
        return fault_ ? fault_msg_ : f_.error();
    }
    SessionError kind() const { return buf_ ? (fault_ ? fault_kind_ : f_.kind()) : SessionError::memory; }
    // room in the block for in-place production (avoids a staging copy)
    uint8_t* span(size_t& room) { room = kBlock - used_; return buf_.get() + used_; }
    bool commit(size_t n) { used_ += n; total_ += n; return used_ < kBlock || drain(); }
    bool write(const void* p, size_t n) {
        const uint8_t* s = static_cast<const uint8_t*>(p);
        while (n) {
            size_t room = 0;
            uint8_t* d = span(room);
            const size_t c = std::min(room, n);
            std::memcpy(d, s, c);
            if (!commit(c)) return false;
            s += c; n -= c;
        }
        return true;
    }
    // last block padded to the alignment for direct I/O, then the file cut back to its exact size and flushed
    bool finish(bool durable) {
        if (!f_.is_open()) return false;
        if (fault_) { f_.close(); return false; }
        const size_t padded = f_.direct() ? (used_ + kAlign - 1) / kAlign * kAlign : used_;
        std::memset(buf_.get() + used_, 0, padded - used_);
        bool ok = f_.write_all(buf_.get(), padded);
        if (ok && used_ && progress) (*progress)(total_, expected);   // the last, partial block
        ok = ok && (padded == used_ || f_.truncate(total_));
        if (ok && durable && phase) phase("flush", total_);
        if (ok && durable && flush_fault) { fail_with(flush_fault); ok = false; }
        ok = ok && (!durable || f_.sync());
        ok = f_.close() && ok;
        return ok;
    }
    std::optional<Ticker> progress;
    SessionPhase phase;
    uint64_t expected = 0;
    int write_fault = 0, flush_fault = 0;   // tests: errno values injected at the first block write / the file flush
private:
    void fail_with(int e) { fault_ = true; fault_kind_ = errno_kind(e); fault_msg_ = std::strerror(e); }
    bool drain() {
        if (write_fault) { fail_with(write_fault); return false; }
        if (!f_.write_all(buf_.get(), used_)) return false;
        used_ = 0;
        if (progress) (*progress)(total_, expected);
        return true;
    }
    Aligned buf_;
    RawFile& f_;
    bool fault_ = false;
    SessionError fault_kind_ = SessionError::io;
    std::string fault_msg_;
    size_t used_ = 0;
    uint64_t total_ = 0;
};

class FileSource {
public:
    explicit FileSource(RawFile& f) : buf_(aligned_block()), f_(f) {}
    bool ok() const { return buf_ != nullptr; }
    std::string error() const { return buf_ ? f_.error() : std::string("out of memory for the read buffer"); }
    SessionError kind() const { return buf_ ? f_.kind() : SessionError::memory; }
    bool read(void* p, size_t n) {
        uint8_t* d = static_cast<uint8_t*>(p);
        while (n) {
            if (at_ == have_ && !fill()) return false;
            const size_t c = std::min(n, have_ - at_);
            std::memcpy(d, buf_.get() + at_, c);
            at_ += c; d += c; n -= c;
        }
        return true;
    }
    std::optional<Ticker> progress;
    uint64_t expected = 0;
private:
    bool fill() {
        at_ = have_ = 0;
        while (have_ < kBlock) {
            const long long r = f_.read_some(buf_.get() + have_, kBlock - have_);
            if (r < 0) return false;
            if (r == 0) break;
            have_ += (size_t) r;
            if (f_.direct() && have_ % kAlign) break;   // short aligned read: end of file
        }
        const uint64_t before = total_;
        total_ += have_;
        if (progress && total_ > before) (*progress)(total_, expected);
        return have_ > 0;
    }
    Aligned buf_;
    RawFile& f_;
    size_t at_ = 0, have_ = 0;
    uint64_t total_ = 0;
};

// ---- serialization: the same walk counts (f == nullptr) and writes
struct Out {
    FileSink* f = nullptr;
    SessionHasher* hash = nullptr;
    uint64_t n = 0;
    bool ok = true, overflow = false;
    void count(uint64_t c) {
        if (c > UINT64_MAX - n) { overflow = true; ok = false; return; }
        n += c;
    }
    void raw(const void* p, size_t c) {
        count(c);
        if (!f || !ok || !c) return;
        if (hash) hash->update(p, c);
        ok = f->write(p, c);
    }
    void u64(uint64_t v) { raw(&v, 8); }
    void i64(int64_t v) { raw(&v, 8); }
    template<class T> void vec(const std::vector<T>& v) { u64(v.size()); raw(v.data(), v.size() * sizeof(T)); }
    void buffer(const ConversationBuffer& b) {
        u64(b.size());
        b.visit(0, b.size(), [&](const uint8_t* p, size_t c, size_t) { raw(p, c); return ok; });
    }
    // a K/V part pulled from its owner straight into the file block (sizing pass: counted, never read)
    void source(const SessionKvSource& s, size_t part) {
        const size_t size = s.sizes[part];
        u64(size);
        if (!f) { count(size); return; }
        for (size_t at = 0; at < size && ok;) {
            size_t room = 0;
            uint8_t* d = f->span(room);
            const size_t c = std::min(room, size - at);
            if (!s.read || !s.read(part, at, d, c)) {
                ok = false;
                read_failed = true;
                if (s.error) read_error = s.error();
                return;
            }
            if (hash) hash->update(d, c);
            count(c);
            ok = ok && f->commit(c);
            at += c;
        }
    }
    bool read_failed = false;
    std::string read_error;
};

void put_kv_header(Out& o, int format, int64_t cells, int64_t heads, int64_t head_dim, int64_t page_size,
                   int64_t pooled_rows, int64_t idx_dim) {
    for (int64_t v : {int64_t(format), cells, heads, head_dim, page_size, pooled_rows, idx_dim}) o.i64(v);
}

void put_checkpoint(Out& o, const ConversationCheckpoint& c) {
#ifdef STRATA_Q4_OPT
    o.vec(c.ids_view());
    o.u64(c.imgs_view().size());
    for (const auto& k : c.imgs_view()) { o.i64(k.start); o.u64(k.hash); }
    o.vec(c.gdn_view()); o.vec(c.ple_view()); o.vec(c.tails_view()); o.vec(c.dead_view()); o.vec(c.block_pos_view());
#else
    o.vec(c.ids);
    o.u64(c.imgs.size());
    for (const auto& k : c.imgs) { o.i64(k.start); o.u64(k.hash); }
    o.vec(c.gdn); o.vec(c.ple); o.vec(c.tails); o.vec(c.dead); o.vec(c.block_pos);
#endif
    o.u64(c.used);
}

void put_payload(Out& o, const SavedConversation& s, const std::vector<SessionKvSource>* sources = nullptr) {
    for (int64_t g : s.geometry) o.i64(g);
    o.i64(s.layer_lo); o.i64(s.layer_hi); o.u64(s.cvec ? 1 : 0);
    put_checkpoint(o, s.live);
    o.u64(s.checkpoints.size());
    for (const auto& c : s.checkpoints) put_checkpoint(o, c);
#ifdef STRATA_WITH_LOOP
    constexpr uint64_t kLoopKeyMagic = 0x4c4f4f504b455931ull;   // "LOOPKEY1"
#endif
    if (sources) {
        o.u64(sources->size());
        for (const auto& k : *sources) {
            put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
            for (size_t part = 0; part < 5; ++part) o.source(k, part);
        }
#ifdef STRATA_WITH_LOOP
        if (s.loop_key != 0) { o.u64(kLoopKeyMagic); o.u64(s.loop_key); }
#endif
        return;
    }
    o.u64(s.kv.size());
    for (const auto& k : s.kv) {
        put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
        o.buffer(k.k); o.buffer(k.v); o.buffer(k.k_scale); o.buffer(k.v_scale); o.buffer(k.pooled);
    }
#ifdef STRATA_WITH_LOOP
    if (s.loop_key != 0) { o.u64(kLoopKeyMagic); o.u64(s.loop_key); }
#endif
}

// ---- parsing: every count is checked against the bytes left and the caller's limits before anything is allocated
struct In {
    FileSource* f;
    SessionHasher hash;
    uint64_t left;
    std::string& error;
    const SessionReadLimits& limits;
    SessionError kind = SessionError::invalid;
    size_t kv_layer = 0;
    bool fail(const std::string& m) { if (error.empty()) error = "session file: " + m; return false; }
    bool raw(void* p, size_t c) {
        if (c > left) return fail("payload ends early");
        if (c && !f->read(p, c)) { kind = f->kind(); return fail("read error: " + f->error()); }
        hash.update(p, c);
        left -= c;
        return true;
    }
    bool u64(uint64_t& v) { return raw(&v, 8); }
    bool i64(int64_t& v) { return raw(&v, 8); }
    // `elem`: the fewest file bytes one element takes; `limit`: the most elements the caller accepts
    bool count(uint64_t& n, size_t elem, uint64_t limit = UINT64_MAX) {
        if (!u64(n)) return false;
        if (elem && n > left / elem) return fail("element count exceeds the payload");
        if (n > limit) return fail("element count " + std::to_string(n) + " exceeds this engine's limit " +
                                   std::to_string(limit));
        if (n > (uint64_t) std::numeric_limits<size_t>::max() / (elem ? elem : 1)) return fail("element count too large");
        return true;
    }
    template<class T> bool vec(std::vector<T>& v, uint64_t limit = UINT64_MAX) {
        uint64_t n = 0;
        if (!count(n, sizeof(T), limit)) return false;
        v.resize((size_t) n);
        return raw(v.data(), (size_t) n * sizeof(T));
    }
    bool buffer(ConversationBuffer& b, size_t part) {
        uint64_t n = 0;
        const uint64_t limit = kv_layer < limits.max_kv_bytes.size() ? limits.max_kv_bytes[kv_layer][part] : UINT64_MAX;
        if (!count(n, 1, limit)) return false;
        b = {};
        b.resize((size_t) n);
        return b.visit(0, b.size(), [&](uint8_t* p, size_t c, size_t) { return raw(p, c); });
    }
};

bool get_checkpoint(In& in, ConversationCheckpoint& c) {
    if (!in.vec(c.ids, in.limits.max_tokens)) return false;
    uint64_t n = 0;
    if (!in.count(n, 16, in.limits.max_tokens)) return false;
    c.imgs.resize((size_t) n);
    for (auto& k : c.imgs) if (!in.i64(k.start) || !in.u64(k.hash)) return false;
    const auto& m = in.limits.max_state_bytes;   // byte arrays: element and byte counts are the same
    return in.vec(c.gdn, m[0]) && in.vec(c.ple, m[1]) && in.vec(c.tails, m[2]) && in.vec(c.dead, m[3]) &&
           in.vec(c.block_pos, m[4]) && in.u64(c.used);
}

bool get_payload(In& in, SavedConversation& s) {
    for (auto& g : s.geometry) if (!in.i64(g)) return false;
    // checked before any state array is read: a file of another geometry allocates nothing
    if (in.limits.geometry && *in.limits.geometry != s.geometry)
        return in.fail("saved with another model geometry than this runtime's");
    uint64_t cvec = 0;
    if (!in.i64(s.layer_lo) || !in.i64(s.layer_hi) || !in.u64(cvec)) return false;
    if (in.limits.layer_range &&
        (in.limits.layer_range->first != s.layer_lo || in.limits.layer_range->second != s.layer_hi))
        return in.fail("saved with another layer range than this runtime's");
    if (cvec > 1) return in.fail("invalid cvec flag");
    s.cvec = cvec == 1;
    if (!get_checkpoint(in, s.live)) return false;
    uint64_t n = 0;
    // a checkpoint is at least 8 counts + used = 72 bytes; a K/V layer at least 7 + 5 = 96
    if (!in.count(n, 72, in.limits.max_checkpoints)) return false;
    s.checkpoints.resize((size_t) n);
    for (auto& c : s.checkpoints) if (!get_checkpoint(in, c)) return false;
    if (!in.count(n, 96, in.limits.max_kv_layers)) return false;
    s.kv.resize((size_t) n);
    for (auto& k : s.kv) {
        in.kv_layer = (size_t) (&k - s.kv.data());
        int64_t format = 0;
        if (!in.i64(format) || !in.i64(k.cells) || !in.i64(k.heads) || !in.i64(k.head_dim) ||
            !in.i64(k.page_size) || !in.i64(k.pooled_rows) || !in.i64(k.idx_dim)) return false;
        if (format < INT32_MIN || format > INT32_MAX) return in.fail("invalid K/V format");
        k.format = (int) format;
        if (!in.buffer(k.k, 0) || !in.buffer(k.v, 1) || !in.buffer(k.k_scale, 2) || !in.buffer(k.v_scale, 3) ||
            !in.buffer(k.pooled, 4)) return false;
    }
#ifdef STRATA_WITH_LOOP
    s.loop_key = 0;
    if (in.left == 16) {
        uint64_t magic = 0, lk = 0;
        if (!in.u64(magic) || !in.u64(lk)) return false;
        if (magic != 0x4c4f4f504b455931ull) return in.fail("invalid trailing payload bytes");
        s.loop_key = lk;
    }
#endif
    return true;
}

bool has_stage_parts(const SavedConversation& s) {
    if (!s.live.stage_parts.empty()) return true;
    for (const auto& c : s.checkpoints) if (!c.stage_parts.empty()) return true;
    return false;
}

// header v1, little-endian: magic[8] version:u32 header_size:u32 model:u64 config:u64 payload:u64 reserved:u64[2]
// header_hash:u64 (session_hash64 of bytes 0..55, seed 0)
void header_bytes(uint8_t* h, const SessionFileIdentity& id, uint64_t payload) {
    std::memset(h, 0, kHeader);
    std::memcpy(h, kMagic, 8);
    const uint32_t version = kVersion, size = kHeader;
    std::memcpy(h + 8, &version, 4);
    std::memcpy(h + 12, &size, 4);
    std::memcpy(h + 16, &id.model, 8);
    std::memcpy(h + 24, &id.config, 8);
    std::memcpy(h + 32, &payload, 8);
    const uint64_t hh = session_hash64(h, 56, 0);
    std::memcpy(h + 56, &hh, 8);
}
} // namespace

SessionHasher::SessionHasher(uint64_t seed)
    : lane_{seed + P1 + P2, seed + P2, seed, seed - P1}, pending_{} {}

void SessionHasher::block(const uint8_t* p) {
    for (int i = 0; i < 4; ++i) lane_[i] = round1(lane_[i], load64(p + 8 * i));
}

void SessionHasher::update(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total_ += n;
    if (npending_) {
        const size_t take = std::min(n, sizeof pending_ - npending_);
        std::memcpy(pending_ + npending_, p, take);
        npending_ += take; p += take; n -= take;
        if (npending_ < sizeof pending_) return;
        block(pending_);
        npending_ = 0;
    }
    for (; n >= 32; p += 32, n -= 32) block(p);
    if (n) std::memcpy(pending_, p, n);
    npending_ = n;
}

uint64_t SessionHasher::digest() const {
    uint64_t h = rotl(lane_[0], 1) + rotl(lane_[1], 7) + rotl(lane_[2], 12) + rotl(lane_[3], 18);
    for (uint64_t l : lane_) { h ^= round1(0, l); h = h * P1 + P4; }
    h += total_;
    size_t i = 0;
    for (; i + 8 <= npending_; i += 8) { h ^= round1(0, load64(pending_ + i)); h = rotl(h, 27) * P1 + P4; }
    for (; i < npending_; ++i) { h ^= pending_[i] * P5; h = rotl(h, 11) * P1; }
    h ^= h >> 33; h *= P2; h ^= h >> 29; h *= P3; h ^= h >> 32;
    return h;
}

uint64_t session_hash64(const void* data, size_t n, uint64_t seed) {
    SessionHasher h(seed);
    h.update(data, n);
    return h.digest();
}

void SessionIdentityBuilder::field(const std::string& tag, uint8_t type, const void* data, uint64_t n) {
    const uint64_t tn = tag.size();
    hash_.update(&tn, 8);
    hash_.update(tag.data(), tag.size());
    hash_.update(&type, 1);
    hash_.update(&n, 8);
    if (n) hash_.update(data, (size_t) n);
}
void SessionIdentityBuilder::str(const std::string& tag, const std::string& v) { field(tag, 's', v.data(), v.size()); }
void SessionIdentityBuilder::i64(const std::string& tag, int64_t v) { field(tag, 'i', &v, 8); }
void SessionIdentityBuilder::u64(const std::string& tag, uint64_t v) { field(tag, 'u', &v, 8); }
void SessionIdentityBuilder::f64(const std::string& tag, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, 8);
    field(tag, 'f', &bits, 8);
}
void SessionIdentityBuilder::bytes(const std::string& tag, const void* data, size_t n) { field(tag, 'b', data, n); }

uint64_t session_config_fingerprint(const SessionConfig& c) {
    SessionIdentityBuilder b(0x434f4e4649473031ull);   // "CONFIG01"
    b.str("engine", c.engine_version);
    b.str("backend", c.backend);
    b.str("kv", c.kv);
    b.i64("max_context", c.max_context);
    b.i64("kv_resident", c.kv_resident);
    b.i64("mtp_window", c.mtp_window);
    b.i64("kv_rot", c.kv_rot ? 1 : 0);
    b.i64("rope.type", c.rope.type);
    b.f64("rope.freq_base", c.rope.freq_base);
    b.f64("rope.factor", c.rope.factor);
    b.f64("rope.freq_scale", c.rope.freq_scale);
    b.f64("rope.orig_ctx", c.rope.orig_ctx);
    b.f64("rope.ext_factor", c.rope.ext_factor);
    b.f64("rope.attn_factor", c.rope.attn_factor);
    b.f64("rope.beta_fast", c.rope.beta_fast);
    b.f64("rope.beta_slow", c.rope.beta_slow);
    b.u64("cvec", c.cvec);
    b.u64("switches", c.switches.size());
    for (const auto& [name, value] : c.switches) b.i64("switch." + name, value);
    return b.digest();
}

const char* session_error_name(SessionError e) {
    switch (e) {
        case SessionError::none: return "none";
        case SessionError::invalid: return "invalid";
        case SessionError::storage: return "storage";
        case SessionError::memory: return "memory";
        case SessionError::io: return "io";
    }
    return "io";
}

std::string session_free_space_dir(const std::string& path, bool windows_rules) {
    if (!windows_rules) {
        const size_t cut = path.find_last_of('/');
        if (cut == std::string::npos) return ".";
        return path.substr(0, cut == 0 ? 1 : cut);
    }
    std::string p = path;
    for (char& c : p) if (c == '/') c = '\\';
    const size_t cut = p.find_last_of('\\');
    if (cut == std::string::npos) {
        // "C:chat.bin" (drive-relative): the drive root answers for the same volume
        if (p.size() >= 2 && p[1] == ':') return p.substr(0, 2) + "\\";
        return std::string();   // the current folder
    }
    return p.substr(0, cut + 1);   // with its trailing backslash: "\\server\share\dir\", "C:\"
}

std::vector<SessionModelFile> session_model_inputs(const SessionInputs& in) {
    std::vector<SessionModelFile> f;
    for (size_t i = 0; i < in.native_shards.size(); ++i) f.push_back({"native shard " + std::to_string(i), in.native_shards[i]});
    for (size_t i = 0; i < in.native_dense.size(); ++i) f.push_back({"native dense " + std::to_string(i), in.native_dense[i]});
    for (size_t i = 0; i < in.native_head.size(); ++i) f.push_back({"native head " + std::to_string(i), in.native_head[i]});
    if (!in.embedding.empty()) f.push_back({"embedding", in.embedding});
    if (!in.ple.empty()) f.push_back({"ple", in.ple});
    // the drafter's files come from session_mtp_pack_files below, resolved like the loaders resolve them;
    // nothing is listed here (a directory without dense.bin is an rt directory, not a missing pack file)
    if (!in.pack.empty()) f.push_back({"pack native_experts.txt", in.pack + "/native_experts.txt", true});
    for (const auto& [role, path] : in.experts) f.push_back({role, path});
    return f;
}

std::vector<SessionModelFile> session_mtp_pack_files(const std::string& mtp, const std::string& draft_vocab,
                                                     const std::string& mtp_gguf) {
    std::vector<SessionModelFile> f;
    if (mtp.empty()) return f;   // no drafter loaded (--draft-fallback none clears --mtp): nothing to hash
    std::error_code ec;
    if (!draft_vocab.empty()) f.push_back({"mtp draft_vocab", draft_vocab});   // --mtp-draft-vocab FILE, always the given file
    if (std::filesystem::is_regular_file(mtp, ec)) {   // --mtp names the drafter's GGUF itself: that is the whole drafter.
        f.insert(f.begin(), {"mtp gguf", mtp});
        // its draft-head subset sits in the rt folder beside it (window.cpp reads <gguf dir>/rt/draft_vocab.bin)
        if (draft_vocab.empty()) {
            const std::string beside = (std::filesystem::path(mtp).parent_path() / "rt" / "draft_vocab.bin").string();
            if (std::filesystem::is_regular_file(beside, ec)) f.push_back({"mtp draft_vocab.bin", beside});
        }
        return f;
    }
    // a directory.  The CUDA/HIP loader (mtp.cpp) reads dense.txt + dense.bin + experts.bin from it; when those are
    // absent it is an rt directory (tools/mtp_rt.py, draft_vocab.bin only) and the Metal engine (window.cpp) opens the
    // GGUF beside it instead - STRATA_METAL_MTP_GGUF, else <parent>/mtp-q2_0.gguf.  Hash what is opened, nothing else.
    const bool pack_dir = std::filesystem::is_regular_file(mtp + "/dense.bin", ec) ||
                          std::filesystem::is_regular_file(mtp + "/experts.bin", ec);
    if (pack_dir) {
        f.push_back({"mtp dense.txt", mtp + "/dense.txt"});
        if (std::filesystem::is_regular_file(mtp + "/dense.bin", ec)) f.push_back({"mtp dense.bin", mtp + "/dense.bin"});
        if (std::filesystem::is_regular_file(mtp + "/experts.bin", ec)) f.push_back({"mtp experts.bin", mtp + "/experts.bin"});
        // the pack folder's own subset, when it has one
        if (draft_vocab.empty() && std::filesystem::is_regular_file(mtp + "/draft_vocab.bin", ec))
            f.push_back({"mtp draft_vocab.bin", mtp + "/draft_vocab.bin"});
        return f;
    }
    if (mtp_gguf.empty() && !std::filesystem::is_regular_file(mtp + "/draft_vocab.bin", ec))
        return f;   // neither a pack folder nor an rt folder: nothing is opened, and a name that resolves to no
                    // drafter must not kill the fingerprint either
    std::string gguf = mtp_gguf;
    if (gguf.empty()) {   // the same path window.cpp resolves: strip trailing slashes, cut at the last '/'
        std::string d = mtp;
        while (!d.empty() && d.back() == '/') d.pop_back();
        const size_t s = d.rfind('/');
#if defined(_WIN32)
        const size_t w = d.rfind('\\');
        gguf = (w == std::string::npos ? std::string(".") : d.substr(0, w)) + "\\mtp-q2_0.gguf";
        if (s != std::string::npos && (w == std::string::npos || s > w))
            gguf = d.substr(0, s) + "/mtp-q2_0.gguf";
#else
        gguf = (s == std::string::npos ? std::string(".") : d.substr(0, s)) + "/mtp-q2_0.gguf";
#endif
    }
    f.push_back({"mtp gguf", gguf});
    // an rt directory: window.cpp reads the draft head's subset from <gguf dir>/rt/draft_vocab.bin beside the
    // GGUF it opened (its own default when that is absent hashes as nothing); a --mtp-draft-vocab FILE above wins.
    if (draft_vocab.empty()) {
        const std::string beside = (std::filesystem::path(gguf).parent_path() / "rt" / "draft_vocab.bin").string();
        if (std::filesystem::is_regular_file(beside, ec)) f.push_back({"mtp draft_vocab.bin", beside});
    }
    return f;
}

bool session_model_fingerprint(const std::vector<SessionModelFile>& files, uint64_t& fingerprint, std::string& error,
                               const std::function<void()>& beat) {
    SessionIdentityBuilder h(0x5354524154414d44ull);
    std::vector<uint8_t> buf(1u << 20);
    // a file in several roles is read once; its sample enters the fingerprint under every role
    std::unordered_map<std::string, std::pair<bool, uint64_t>> seen;   // path -> (present, sample digest)
    h.u64("files", files.size());
    for (const auto& file : files) {
        auto it = seen.find(file.path);
        if (it == seen.end()) {
            RawFile f;
            uint64_t size = 0;
            std::pair<bool, uint64_t> d{false, 0};
            if (!f.open_model(file.path, size)) {
                if (!(file.optional && f.missing())) {
                    error = "session fingerprint: " + file.role + " " + file.path + ": " + f.error();
                    return false;
                }
            } else {
                SessionIdentityBuilder one(0x46494c4553414d50ull);   // "FILESAMP"
                one.u64("size", size);
                const uint64_t head = std::min<uint64_t>(size, buf.size());
                if (!f.read_at(0, buf.data(), (size_t) head)) {
                    error = "session fingerprint: reading " + file.path + ": " + f.error();
                    return false;
                }
                one.bytes("head", buf.data(), (size_t) head);
                if (size > buf.size()) {
                    const uint64_t tail = std::min<uint64_t>(size - head, buf.size());
                    if (!f.read_at(size - tail, buf.data(), (size_t) tail)) {
                        error = "session fingerprint: reading " + file.path + ": " + f.error();
                        return false;
                    }
                    one.bytes("tail", buf.data(), (size_t) tail);
                }
                d = {true, one.digest()};
            }
            it = seen.emplace(file.path, d).first;
            if (beat) beat();
        }
        if (!it->second.first) {
            if (!file.optional) { error = "session fingerprint: " + file.role + " " + file.path + " is missing"; return false; }
            h.str("absent", file.role);
            continue;
        }
        h.str("role", file.role);
        h.u64("sample", it->second.second);
    }
    fingerprint = h.digest();
    return true;
}

namespace {
uint64_t sat_add(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }
uint64_t sat_mul(uint64_t a, uint64_t b) { return a && b > UINT64_MAX / a ? UINT64_MAX : a * b; }
} // namespace

uint64_t session_read_max_file_bytes(const SessionReadLimits& l) {
    const uint64_t open = UINT64_MAX;
    if (l.max_tokens == open || l.max_checkpoints == open) return l.max_file_bytes;
    auto stage_max = [&](const std::array<uint64_t, 5>& max_state_bytes, uint64_t max_kv_layers,
                         const std::vector<std::array<uint64_t, 5>>& max_kv_bytes) -> uint64_t {
        if (max_kv_layers == open) return open;
        for (uint64_t b : max_state_bytes) if (b == open) return open;
        if (max_kv_bytes.size() < max_kv_layers) return open;
        // one checkpoint: ids (8 + 4 per token), images (8 + 16 per image), five state arrays (8 + bytes), used (8)
        uint64_t cp = sat_add(16, sat_mul(l.max_tokens, 4 + 16));
        for (uint64_t b : max_state_bytes) cp = sat_add(cp, sat_add(8, b));
        cp = sat_add(cp, 8);
        uint64_t n = 18 * 8 + 3 * 8;                                   // geometry, layer range, cvec
        n = sat_add(n, cp);                                            // live
        n = sat_add(n, sat_add(8, sat_mul(l.max_checkpoints, cp)));    // checkpoints
        n = sat_add(n, 8);
        for (uint64_t i = 0; i < max_kv_layers; ++i) {
            n = sat_add(n, 7 * 8);
            for (uint64_t b : max_kv_bytes[(size_t) i]) n = sat_add(n, sat_add(8, b));
        }
        return n;
    };
    if (l.stage_limits.empty()) {
        const uint64_t st_n = stage_max(l.max_state_bytes, l.max_kv_layers, l.max_kv_bytes);
        if (st_n == open) return l.max_file_bytes;
        return std::min(sat_add(kHeader + kTrailer, st_n), l.max_file_bytes);
    }
    uint64_t total = kSessV2HeaderBytes + kSessV2FooterBytes + kSessV2MaxSections * 32;
    total = sat_add(total, sat_add(8, sat_mul(l.max_tokens, 4)));
    total = sat_add(total, kSessV2AlignBytes);
    for (const auto& sl : l.stage_limits) {
        const uint64_t st_n = stage_max(sl.max_state_bytes, sl.max_kv_layers, sl.max_kv_bytes);
        if (st_n == open) return l.max_file_bytes;
        total = sat_add(total, sat_add(st_n, kSessV2AlignBytes * 8));
    }
    total = sat_add(total, kSessV2ChunkBytes);
    return std::min(total, l.max_file_bytes);
}

uint64_t session_read_peak_bytes(uint64_t file_bytes) {
    const uint64_t segments = file_bytes / kBlock + 1;
    // the parsed image (about the payload), the read buffer, a page per buffer segment, the small vectors
    return sat_add(sat_add(sat_add(file_bytes, kBlock), sat_mul(segments, 4096)), uint64_t(1) << 20);
}

namespace {
bool write_impl(const std::string& path, const SavedConversation& image, const std::vector<SessionKvSource>* sources,
                const SessionFileIdentity& id, size_t& bytes, std::string& error, const SessionWriteOptions& opt,
                SessionStatus& st) {
    st = {};
    st.error = SessionError::invalid;   // refusals before any disk access
    if (has_stage_parts(image)) { error = "session file: layer-split state cannot be saved"; return false; }
    if (sources && !image.kv.empty()) { error = "session file: K/V given both in the image and as sources"; return false; }
    Out sizing;
    put_payload(sizing, image, sources);
    if (sizing.overflow || sizing.n > UINT64_MAX - kHeader - kTrailer ||
        sizing.n + kHeader + kTrailer > (uint64_t) std::numeric_limits<size_t>::max()) {
        error = "session file: the state is too large for this build";
        return false;
    }
    const uint64_t payload = sizing.n, total = kHeader + payload + kTrailer;
    st.error = SessionError::io;
    if (opt.min_free_bytes) {
        uint64_t avail = 0;
        if (!free_space(path, avail)) { error = "session file: cannot read the free disk space for " + path; return false; }
        if (avail < total || avail - total < opt.min_free_bytes) {
            st.error = SessionError::storage;
            error = "session file: not enough disk space (" + std::to_string(total >> 20) + " MiB plus a reserve of " +
                    std::to_string(opt.min_free_bytes >> 20) + " MiB needed, " + std::to_string(avail >> 20) +
                    " MiB free)";
            return false;
        }
    }
    Publisher pub;
    if (!pub.open(path, error)) { st.error = pub.kind(); return false; }
    RawFile raw;
    if (!pub.create_temp(raw, error)) {
        st.error = raw.kind();
        error = "session file: cannot create a temporary file beside " + path + ": " + error;
        return false;
    }
    FileSink f(raw);
    if (!f.ok()) { st.error = SessionError::memory; error = "session file: " + f.error(); return false; }
    if (opt.progress) f.progress.emplace(opt.progress);
    f.phase = opt.phase;
    f.expected = total;
    if (f.progress) (*f.progress)(0, total);   // the temporary file exists: the transfer starts
    const std::function<int(const char*)>* fault = opt.fault ? &opt.fault : nullptr;
    f.write_fault = injected(fault, "write");
    f.flush_fault = injected(fault, "file_flush");
    uint8_t h[kHeader];
    header_bytes(h, id, payload);
    bool ok = f.write(h, kHeader);
    SessionHasher hash(0);
    Out out;
    out.f = &f;
    out.hash = &hash;
    if (ok) put_payload(out, image, sources);
    ok = ok && out.ok && out.n == payload;
    if (ok) {
        const uint64_t ph = hash.digest();
        ok = f.write(&ph, 8) && f.write(kEnd, 8);
    }
    ok = f.finish(opt.durable) && ok;
    std::string why;
    if (!ok) {
        why = out.read_failed ? "K/V source read" + (out.read_error.empty() ? std::string() : ": " + out.read_error)
                              : f.error();
        st.error = out.read_failed ? SessionError::io : f.kind();
    } else {
        if (opt.phase) opt.phase("publish", total);
        if (pub.publish(why, opt.durable, st, fault)) {
            st.error = SessionError::none;
            bytes = (size_t) total;
            return true;
        }
    }
    error = "session file: writing " + path + " failed" + (why.empty() ? std::string() : ": " + why);
    if (st.published) error += " (the new file has already replaced the old one; its folder entry may not survive a power loss)";
    return false;   // Publisher removes this call's temporary file, and only that
}

bool write_guarded(const std::string& path, const SavedConversation& image, const std::vector<SessionKvSource>* sources,
                   const SessionFileIdentity& id, size_t& bytes, std::string& error, const SessionWriteOptions& opt,
                   SessionStatus* status) {
    SessionStatus st;
    bool ok = false;
    try {
        ok = write_impl(path, image, sources, id, bytes, error, opt, st);
    } catch (const std::bad_alloc&) {
        error = "session file: out of memory while writing " + path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}
} // namespace

std::vector<ConversationCheckpoint> session_checkpoints_to_save(const std::vector<ConversationCheckpoint>& chain) {
    const ConversationCheckpoint* deepest = session_deepest_checkpoint(chain);
    if (!deepest) return {};
    return {*deepest};
}

const ConversationCheckpoint* session_deepest_checkpoint(const std::vector<ConversationCheckpoint>& chain) {
    // A pinned shared prefix (pin=N) is the resume point the next queries want, so with one in the chain the file
    // keeps the deepest PINNED checkpoint, not a deeper periodic one a long private suffix made past it.  No pin:
    // the deepest, as before.
    const ConversationCheckpoint* deepest = nullptr;
    bool any_pinned = false;
    for (const auto& c : chain) any_pinned = any_pinned || c.pinned;
    for (const auto& c : chain)
        if ((!any_pinned || c.pinned) && (!deepest || c.ids.size() > deepest->ids.size())) deepest = &c;
    return deepest;
}

uint64_t session_save_peak_bytes(const ConversationCheckpoint* deepest, const SessionSaveLive& live) {
    uint64_t n = sat_add(kBlock, uint64_t(1) << 20);                          // write buffer, small vectors
    if (deepest) n = sat_add(n, sat_mul(2, deepest->bytes()));                // the list and the image's copy
    n = sat_add(n, live.state_bytes);                                         // the live running state
    n = sat_add(n, sat_mul(live.tokens, sizeof(int32_t)));                    // its token list
    n = sat_add(n, sat_mul(live.images, sizeof(ConversationImageKey)));       // its images
    n = sat_add(n, sat_mul(live.kv_layers, sizeof(SessionKvSource) + 256));   // the K/V source directory
    return n;
}

bool session_save_checkpoints(const std::vector<ConversationCheckpoint>& chain, const SessionSaveLive& live,
                              const std::function<bool(uint64_t need_bytes, std::string& why)>& admit,
                              std::vector<ConversationCheckpoint>& out, std::string& why) {
    out.clear();
    const ConversationCheckpoint* deepest = session_deepest_checkpoint(chain);
    if (admit && !admit(session_save_peak_bytes(deepest, live), why)) return false;
    if (deepest) out.push_back(*deepest);
    return true;
}

int64_t session_phase_limit_s(uint64_t bytes) {
    return std::min<int64_t>(3600, 60 + (int64_t) std::min<uint64_t>(bytes >> 22, 3600));
}

bool session_file_write(const std::string& path, const SavedConversation& meta, const std::vector<SessionKvSource>& kv,
                        const SessionFileIdentity& id, size_t& bytes, std::string& error,
                        const SessionWriteOptions& options, SessionStatus* status) {
    return write_guarded(path, meta, &kv, id, bytes, error, options, status);
}

bool session_file_write(const std::string& path, const SavedConversation& image, const SessionFileIdentity& id,
                        size_t& bytes, std::string& error, const SessionWriteOptions& options, SessionStatus* status) {
    return write_guarded(path, image, nullptr, id, bytes, error, options, status);
}

namespace {
bool read_impl(const std::string& path, const SessionFileIdentity& id, SavedConversation& image,
               size_t& bytes, std::string& error, const SessionReadLimits& limits, SessionStatus& st) {
    error.clear();
    st = {};
    st.error = SessionError::invalid;   // every refusal below, unless the step says otherwise
    RawFile raw;
    uint64_t size = 0;
    if (!raw.open_session(path, size)) {
        st.error = raw.refused() ? SessionError::invalid : raw.kind();
        error = "session file: " + path + ": " + raw.error();
        return false;
    }
    if (size < kHeader + kTrailer) { error = "session file: size " + std::to_string(size) + " is below the minimum"; return false; }
    const uint64_t max_size = session_read_max_file_bytes(limits);
    if (size > max_size || size > (uint64_t) std::numeric_limits<size_t>::max()) {
        error = "session file: size " + std::to_string(size) + " exceeds this engine's limit" +
                (max_size == UINT64_MAX ? std::string() : " of " + std::to_string(max_size));
        return false;
    }
    FileSource f(raw);
    if (!f.ok()) { st.error = SessionError::memory; error = "session file: " + f.error(); return false; }
    // installed before the first block (the header's) is read: every block reports, the first one included
    if (limits.progress) f.progress.emplace(limits.progress);
    f.expected = size;
    uint8_t h[kHeader];
    if (!f.read(h, kHeader)) { st.error = f.kind(); error = "session file: header read error: " + f.error(); return false; }
    uint32_t version = 0, hsize = 0;
    uint64_t model = 0, config = 0, payload = 0, r0 = 0, r1 = 0, hh = 0;
    std::memcpy(&version, h + 8, 4); std::memcpy(&hsize, h + 12, 4);
    std::memcpy(&model, h + 16, 8); std::memcpy(&config, h + 24, 8); std::memcpy(&payload, h + 32, 8);
    std::memcpy(&r0, h + 40, 8); std::memcpy(&r1, h + 48, 8); std::memcpy(&hh, h + 56, 8);
    if (std::memcmp(h, kMagic, 8) != 0) { error = "session file: not a Strata session file (magic)"; return false; }
    if (hh != session_hash64(h, 56, 0)) { error = "session file: header checksum mismatch"; return false; }
    if (version != kVersion) { error = "session file: unsupported version " + std::to_string(version); return false; }
    if (hsize != kHeader || r0 || r1) { error = "session file: invalid header fields"; return false; }
    if (model != id.model) { error = "session file: saved with another model (model fingerprint differs)"; return false; }
    if (config != id.config) { error = "session file: saved with another engine configuration (config fingerprint differs)"; return false; }
    if (payload > size || size - kHeader - kTrailer != payload) {
        error = "session file: size " + std::to_string(size) + " does not match the header (" +
                std::to_string(kHeader + payload + kTrailer) + ")";
        return false;
    }
    if (limits.admit) {
        std::string why;
        if (!limits.admit(session_read_peak_bytes(size), why)) {
            st.error = SessionError::memory;
            error = "session file: " + why;
            return false;
        }
    }
    SavedConversation parsed;
    In in{&f, SessionHasher(0), payload, error, limits};
    if (!get_payload(in, parsed)) { st.error = in.kind; return false; }
    if (in.left) { error = "session file: payload has " + std::to_string(in.left) + " unparsed bytes"; return false; }
    uint8_t t[kTrailer];
    if (!f.read(t, kTrailer)) { st.error = f.kind(); error = "session file: trailer read error: " + f.error(); return false; }
    uint64_t ph = 0;
    std::memcpy(&ph, t, 8);
    if (ph != in.hash.digest()) { error = "session file: payload checksum mismatch"; return false; }
    if (std::memcmp(t + 8, kEnd, 8) != 0) { error = "session file: bad end marker"; return false; }
    image = std::move(parsed);
    bytes = (size_t) size;
    st.error = SessionError::none;
    return true;
}
} // namespace

bool session_file_read(const std::string& path, const SessionFileIdentity& id, SavedConversation& image,
                       size_t& bytes, std::string& error, const SessionReadLimits& limits, SessionStatus* status) {
#ifndef _WIN32
    {
        char magic[8] = {};
        const int pfd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
        if (pfd >= 0) {
            const ssize_t r = ::pread(pfd, magic, 8, 0);
            ::close(pfd);
            if (r == 8 && std::memcmp(magic, "STRSESS\x02", 8) == 0) {
                return session_file_read_v2(path, id, image, bytes, error, limits, {}, status);
            }
        }
    }
#endif
    SessionStatus st;
    bool ok = false;
    try {
        ok = read_impl(path, id, image, bytes, error, limits, st);
    } catch (const std::bad_alloc&) {
        error = "session file: out of memory while reading " + path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}


// ============================================================================
// STRSESS\x02 Persistent Multi-Stage Container & Parallel O_DIRECT I/O
// ============================================================================

namespace {

constexpr char kMagicV2[8] = {'S', 'T', 'R', 'S', 'E', 'S', 'S', '\x02'};
constexpr char kEndV2[8]   = {'S', 'T', 'R', 'S', 'E', 'N', 'D', '\x02'};
constexpr uint32_t kVersionV2 = 2;

// Standard FIPS 180-4 SHA-256 (self-contained, host-only, no external deps).
class Sha256 {
public:
    Sha256() {
        s_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    }
    void update(const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_ += n;
        if (buf_len_ > 0) {
            const size_t take = std::min(64 - buf_len_, n);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            n -= take;
            if (buf_len_ == 64) { transform(buf_); buf_len_ = 0; }
        }
        while (n >= 64) { transform(p); p += 64; n -= 64; }
        if (n > 0) { std::memcpy(buf_, p, n); buf_len_ = n; }
    }
    std::array<uint8_t, 32> digest() const {
        Sha256 tmp = *this;
        const uint64_t bits = tmp.total_ * 8ULL;
        const uint8_t one = 0x80;
        tmp.update(&one, 1);
        const uint8_t zero = 0;
        while (tmp.buf_len_ != 56) tmp.update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xFFu);
        tmp.update(len_be, 8);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((tmp.s_[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((tmp.s_[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((tmp.s_[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(tmp.s_[i] & 0xFFu);
        }
        return out;
    }
private:
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void transform(const uint8_t* blk) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[i*4]) << 24) | (uint32_t(blk[i*4+1]) << 16) |
                   (uint32_t(blk[i*4+2]) << 8) | uint32_t(blk[i*4+3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            const uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=s_[0], b=s_[1], c=s_[2], d=s_[3], e=s_[4], f=s_[5], g=s_[6], h=s_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        s_[0]+=a; s_[1]+=b; s_[2]+=c; s_[3]+=d; s_[4]+=e; s_[5]+=f; s_[6]+=g; s_[7]+=h;
    }
    std::array<uint32_t, 8> s_{};
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
    uint64_t total_ = 0;
};

std::string hex_encode(const uint8_t* p, size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(n * 2, '0');
    for (size_t i = 0; i < n; ++i) {
        out[i * 2 + 0] = kHex[(p[i] >> 4) & 0xF];
        out[i * 2 + 1] = kHex[p[i] & 0xF];
    }
    return out;
}

bool hex_decode_32(const std::string& s, std::array<uint8_t, 32>& out) {
    std::string clean = s;
    if (clean.rfind("b_", 0) == 0 && clean.size() == 66) clean = clean.substr(2);
    else if (clean.rfind("base_", 0) == 0 && clean.size() == 69) clean = clean.substr(5);
    if (clean.size() != 64) return false;
    auto nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        const int hi = nibble(clean[i * 2]), lo = nibble(clean[i * 2 + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

std::array<uint8_t, 32> key_to_bytes32(const std::string& key) {
    std::array<uint8_t, 32> out{};
    if (key.empty()) return out;
    if (hex_decode_32(key, out)) return out;
    return session_sha256_bytes(key.data(), key.size());
}

inline bool conv_nohugepage_env() {
    static const bool v = [] {
        const char* s = std::getenv("STRATA_CONV_NOHUGEPAGE");
        return s != nullptr && s[0] == '1' && s[1] == '\0';
    }();
    return v;
}

inline bool nvme_persist_env() {
    static const bool v = [] {
        const char* s = std::getenv("STRATA_NVME_PERSIST");
        return s != nullptr && s[0] == '1' && s[1] == '\0';
    }();
    return v;
}

inline bool conv_madv_dontneed_env() {
    static const bool v = [] {
        const char* s = std::getenv("STRATA_CONV_MADV_DONTNEED");
        return s != nullptr && s[0] == '1';
    }();
    return v;
}

template <class T>
void resize_with_hugepage_hint(std::vector<T>& v, size_t n) {
    if (n == 0) {
        v.clear();
        return;
    }
    v.reserve(n);
#if defined(__linux__)
    const size_t bytes = n * sizeof(T);
    if (bytes >= (size_t(2) << 20)) {
        if (nvme_persist_env()) {
            (void) ::madvise(v.data(), bytes, MADV_HUGEPAGE);
        } else if (conv_nohugepage_env()) {
            (void) ::madvise(v.data(), bytes, MADV_NOHUGEPAGE);
        }
    }
#endif
    v.resize(n);
}

struct Aligned2MFree {
    size_t sz = 0;
    void operator()(uint8_t* p) const noexcept {
        if (!p) return;
#if defined(__linux__)
        if (sz >= (size_t(2) << 20) && conv_madv_dontneed_env()) {
            (void) ::madvise(p, sz, MADV_DONTNEED);
        }
#endif
#ifdef _WIN32
        _aligned_free(p);
#else
        std::free(p);
#endif
    }
};
using Aligned2MBuf = std::unique_ptr<uint8_t, Aligned2MFree>;

Aligned2MBuf alloc_aligned_2m(size_t n, bool zero_init = false) {
    const size_t rounded = ((n + kSessV2AlignBytes - 1) / kSessV2AlignBytes) * kSessV2AlignBytes;
    const size_t sz = std::max<size_t>(kSessV2AlignBytes, rounded);
#ifdef _WIN32
    uint8_t* p = static_cast<uint8_t*>(_aligned_malloc(sz, size_t(2) << 20));
    if (p && zero_init) std::memset(p, 0, sz);
    return Aligned2MBuf(p, Aligned2MFree{sz});
#else
    void* p = nullptr;
    if (::posix_memalign(&p, size_t(2) << 20, sz) != 0) return Aligned2MBuf(nullptr, Aligned2MFree{0});
#if defined(__linux__)
    if (sz >= (size_t(2) << 20)) {
        if (nvme_persist_env()) {
            (void) ::madvise(p, sz, MADV_HUGEPAGE);
        } else if (conv_nohugepage_env()) {
            (void) ::madvise(p, sz, MADV_NOHUGEPAGE);
        }
    }
#endif
    if (zero_init) std::memset(p, 0, sz);
    return Aligned2MBuf(static_cast<uint8_t*>(p), Aligned2MFree{sz});
#endif
}

struct ScopedFd {
    int fd = -1;
    ScopedFd() = default;
    explicit ScopedFd(int f) : fd(f) {}
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    ScopedFd(ScopedFd&& o) noexcept : fd(o.fd) { o.fd = -1; }
    ScopedFd& operator=(ScopedFd&& o) noexcept {
        if (this != &o) { reset(); fd = o.fd; o.fd = -1; }
        return *this;
    }
    void reset(int nf = -1) noexcept {
#ifndef _WIN32
        if (fd >= 0) ::close(fd);
#endif
        fd = nf;
    }
    int release() noexcept { const int r = fd; fd = -1; return r; }
    ~ScopedFd() { reset(); }
};

struct ActiveReaderGuard {
    std::atomic<int>* counter = nullptr;
    explicit ActiveReaderGuard(std::atomic<int>* c) : counter(c) {
        if (counter) counter->fetch_add(1, std::memory_order_acq_rel);
    }
    ~ActiveReaderGuard() {
        if (counter) counter->fetch_sub(1, std::memory_order_acq_rel);
    }
};

struct BufWriter {
    std::vector<uint8_t> buf;
    void raw(const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    }
    void u8(uint8_t v) { buf.push_back(v); }
    void u32(uint32_t v) { raw(&v, 4); }
    void u64(uint64_t v) { raw(&v, 8); }
    void i64(int64_t v) { raw(&v, 8); }
    void i32s(const std::vector<int32_t>& v) {
        u64(v.size());
        if (!v.empty()) raw(v.data(), v.size() * sizeof(int32_t));
    }
    void imgs(const std::vector<ConversationImageKey>& v) {
        u64(v.size());
        for (const auto& k : v) { i64(k.start); u64(k.hash); }
    }
};

struct BufReader {
    const uint8_t* p = nullptr;
    size_t n = 0;
    size_t pos = 0;
    std::string& err;
    bool fail(const std::string& msg) { err = msg; return false; }
    bool need(size_t k) {
        if (k > n - pos) return fail("session file v2: truncated metadata");
        return true;
    }
    bool raw(void* dst, size_t k) {
        if (!need(k)) return false;
        if (k) std::memcpy(dst, p + pos, k);
        pos += k;
        return true;
    }
    bool u8(uint8_t& v) { return raw(&v, 1); }
    bool u32(uint32_t& v) { return raw(&v, 4); }
    bool u64(uint64_t& v) { return raw(&v, 8); }
    bool i64(int64_t& v) { return raw(&v, 8); }
    bool i32s(std::vector<int32_t>& v, uint64_t limit) {
        uint64_t cnt = 0;
        if (!u64(cnt)) return false;
        if (cnt > limit || cnt > (n - pos) / sizeof(int32_t)) return fail("session file v2: token count exceeds limit");
        v.resize((size_t) cnt);
        return raw(v.data(), (size_t) cnt * sizeof(int32_t));
    }
    bool imgs(std::vector<ConversationImageKey>& v, uint64_t limit) {
        uint64_t cnt = 0;
        if (!u64(cnt)) return false;
        if (cnt > limit || cnt > (n - pos) / 16) return fail("session file v2: image count exceeds limit");
        v.resize((size_t) cnt);
        for (auto& k : v) if (!i64(k.start) || !u64(k.hash)) return false;
        return true;
    }
};

struct ConstSpan {
    const uint8_t* ptr = nullptr;
    size_t len = 0;
    uint64_t off = 0;
};

struct MutSpan {
    uint8_t* ptr = nullptr;
    size_t len = 0;
    uint64_t off = 0;
};

template <class SpanT>
uint64_t spans_end(const std::vector<SpanT>& sp) {
    return sp.empty() ? 0 : sp.back().off + sp.back().len;
}

void add_const_span(std::vector<ConstSpan>& spans, uint64_t& off, const void* ptr, size_t len) {
    if (len == 0) return;
    spans.push_back(ConstSpan{static_cast<const uint8_t*>(ptr), len, off});
    off += len;
}

void add_const_buf(std::vector<ConstSpan>& spans, uint64_t& off, const ConversationBuffer& b) {
    if (b.empty()) return;
    b.visit(0, b.size(), [&](const uint8_t* p, size_t c, size_t) {
        add_const_span(spans, off, p, c);
        return true;
    });
}

void add_mut_span(std::vector<MutSpan>& spans, uint64_t& off, void* ptr, size_t len) {
    if (len == 0) return;
    spans.push_back(MutSpan{static_cast<uint8_t*>(ptr), len, off});
    off += len;
}

void add_mut_buf(std::vector<MutSpan>& spans, uint64_t& off, ConversationBuffer& b) {
    if (b.empty()) return;
    b.visit(0, b.size(), [&](uint8_t* p, size_t c, size_t) {
        add_mut_span(spans, off, p, c);
        return true;
    });
}

void gather_range(const std::vector<ConstSpan>& spans, uint64_t range_off, size_t range_len, uint8_t* dst) {
    if (range_len == 0) return;
    auto it = std::upper_bound(spans.begin(), spans.end(), range_off,
        [](uint64_t off, const ConstSpan& s) { return off < s.off + s.len; });
    uint64_t cur = range_off;
    size_t done = 0;
    while (done < range_len && it != spans.end()) {
        if (it->off > cur) {
            // spans are contiguous across [0..payload_bytes), but guard against gaps
            const size_t gap = (size_t) std::min<uint64_t>(range_len - done, it->off - cur);
            std::memset(dst + done, 0, gap);
            done += gap;
            cur += gap;
            continue;
        }
        const size_t in_span = (size_t) (cur - it->off);
        const size_t take = std::min(range_len - done, it->len - in_span);
        std::memcpy(dst + done, it->ptr + in_span, take);
        done += take;
        cur += take;
        if (in_span + take == it->len) ++it;
    }
    if (done < range_len) std::memset(dst + done, 0, range_len - done);
}

void scatter_range(const std::vector<MutSpan>& spans, uint64_t range_off, size_t range_len, const uint8_t* src) {
    if (range_len == 0) return;
    auto it = std::upper_bound(spans.begin(), spans.end(), range_off,
        [](uint64_t off, const MutSpan& s) { return off < s.off + s.len; });
    uint64_t cur = range_off;
    size_t done = 0;
    while (done < range_len && it != spans.end()) {
        if (it->off > cur) {
            const size_t skip = (size_t) std::min<uint64_t>(range_len - done, it->off - cur);
            done += skip;
            cur += skip;
            continue;
        }
        const size_t in_span = (size_t) (cur - it->off);
        const size_t take = std::min(range_len - done, it->len - in_span);
        std::memcpy(it->ptr + in_span, src + done, take);
        done += take;
        cur += take;
        if (in_span + take == it->len) ++it;
    }
}

bool detect_idx_fp16(const SavedConversation& image) {
    auto check_stage = [](const SavedConversation& st) {
        for (const auto& k : st.kv) {
            if (k.pooled_rows > 0 && k.idx_dim > 0 &&
                k.pooled.size() == size_t(k.pooled_rows) * size_t(k.idx_dim) * sizeof(uint16_t)) {
                return true;
            }
        }
        return false;
    };
    if (check_stage(image)) return true;
    for (const auto& s : image.stage_images) if (check_stage(s)) return true;
    return false;
}

bool is_draft_kv_layer(const SavedConversation& st, size_t idx) {
    if (st.kv.size() <= 1 || idx + 1 != st.kv.size()) return false;
    return st.kv[0].idx_dim > 0 && st.kv[idx].idx_dim == 0;
}

struct StageMetaDesc {
    struct CpMeta {
        std::vector<int32_t> ids;
        std::vector<ConversationImageKey> imgs;
        uint64_t used = 0;
        bool pinned = false;
        uint64_t gdn_sz = 0, ple_sz = 0, tails_sz = 0, dead_sz = 0, block_pos_sz = 0, dead_fp16_elems = 0;
    };
    struct KvMeta {
        int64_t format = 0, cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
        std::array<uint64_t, 5> sizes{};
    };
    std::array<int64_t, 18> geometry{};
    int64_t layer_lo = 0, layer_hi = 0;
    bool cvec = true;
    CpMeta live;
    std::vector<CpMeta> checkpoints;
    std::vector<KvMeta> kv;
};

bool parse_stage_meta(BufReader& rd, std::vector<StageMetaDesc>& out, const SessionReadLimits& limits, std::string& error) {
    uint32_t n_stages = 0;
    if (!rd.u32(n_stages)) return false;
    if (n_stages == 0 || n_stages > 64) { error = "session file v2: invalid stage count"; return false; }
    if (!limits.stage_limits.empty() && n_stages != limits.stage_limits.size()) {
        error = "session file v2: stage count mismatch";
        return false;
    }
    out.resize(n_stages);
    auto read_cp_meta = [&](StageMetaDesc::CpMeta& m, const std::array<uint64_t, 5>& max_state) -> bool {
        uint8_t pin = 0;
        if (!rd.i32s(m.ids, limits.max_tokens) || !rd.imgs(m.imgs, limits.max_tokens) ||
            !rd.u64(m.used) || !rd.u8(pin) ||
            !rd.u64(m.gdn_sz) || !rd.u64(m.ple_sz) || !rd.u64(m.tails_sz) ||
            !rd.u64(m.dead_sz) || !rd.u64(m.block_pos_sz) || !rd.u64(m.dead_fp16_elems)) return false;
        m.pinned = pin != 0;
        if (m.gdn_sz > max_state[0] || m.ple_sz > max_state[1] ||
            m.tails_sz > max_state[2] || m.dead_sz > max_state[3] ||
            m.block_pos_sz > max_state[4]) {
            error = "session file v2: checkpoint state exceeds limit";
            return false;
        }
        if (m.dead_fp16_elems > max_state[3]) {
            error = "session file v2: dead_fp16 size exceeds limit";
            return false;
        }
        return true;
    };
    for (uint32_t s = 0; s < n_stages; ++s) {
        const bool has_sl = !limits.stage_limits.empty();
        const auto& st_geom = has_sl ? limits.stage_limits[s].geometry : limits.geometry;
        const auto& st_range = has_sl ? limits.stage_limits[s].layer_range : limits.layer_range;
        const auto& st_state = has_sl ? limits.stage_limits[s].max_state_bytes : limits.max_state_bytes;
        const uint64_t st_kv_layers = has_sl ? limits.stage_limits[s].max_kv_layers : limits.max_kv_layers;
        const auto& st_kv_bytes = has_sl ? limits.stage_limits[s].max_kv_bytes : limits.max_kv_bytes;
        const bool check_stage = has_sl || (s == 0);
        StageMetaDesc& d = out[s];
        for (auto& g : d.geometry) if (!rd.i64(g)) return false;
        if (check_stage && st_geom && *st_geom != d.geometry) {
            error = "session file v2: saved with another model geometry than this runtime's";
            return false;
        }
        uint8_t cv = 0;
        if (!rd.i64(d.layer_lo) || !rd.i64(d.layer_hi) || !rd.u8(cv)) return false;
        if (check_stage && st_range &&
            (st_range->first != d.layer_lo || st_range->second != d.layer_hi)) {
            error = "session file v2: saved with another layer range than this runtime's";
            return false;
        }
        d.cvec = cv != 0;
        if (!read_cp_meta(d.live, st_state)) return false;
        uint64_t n_ck = 0;
        if (!rd.u64(n_ck)) return false;
        if (n_ck > limits.max_checkpoints || n_ck > 65536) {
            error = "session file v2: checkpoint count exceeds limit";
            return false;
        }
        d.checkpoints.resize((size_t) n_ck);
        for (size_t i = 0; i < (size_t) n_ck; ++i) if (!read_cp_meta(d.checkpoints[i], st_state)) return false;
        uint64_t n_kv = 0;
        if (!rd.u64(n_kv)) return false;
        if (n_kv > st_kv_layers || n_kv > 4096) {
            error = "session file v2: K/V layer count exceeds limit";
            return false;
        }
        d.kv.resize((size_t) n_kv);
        for (size_t l = 0; l < (size_t) n_kv; ++l) {
            auto& km = d.kv[l];
            if (!rd.i64(km.format) || !rd.i64(km.cells) || !rd.i64(km.heads) || !rd.i64(km.head_dim) ||
                !rd.i64(km.page_size) || !rd.i64(km.pooled_rows) || !rd.i64(km.idx_dim)) return false;
            if (km.format < INT32_MIN || km.format > INT32_MAX) { error = "session file v2: invalid K/V format"; return false; }
            for (size_t part = 0; part < 5; ++part) {
                if (!rd.u64(km.sizes[part])) return false;
                if (check_stage && l < st_kv_bytes.size() && km.sizes[part] > st_kv_bytes[l][part]) {
                    error = "session file v2: K/V buffer exceeds limit";
                    return false;
                }
            }
        }
    }
    return true;
}

bool pwrite_all_fd(int fd, const uint8_t* p, size_t n, uint64_t off, std::string& err, SessionError& kind) {
#ifdef STRATA_Q4_OPT
    strata::core::progress_beat(); /* #9000 */
#endif
#ifdef _WIN32
    (void) fd; (void) p; (void) n; (void) off;
    err = "v2 POSIX O_DIRECT unsupported on Windows";
    kind = SessionError::io;
    return false;
#else
    while (n > 0) {
        const ssize_t w = ::pwrite(fd, p, n, static_cast<off_t>(off));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            const int e = w < 0 ? errno : EIO;
            err = std::strerror(e);
            kind = errno_kind(e);
            return false;
        }
        p += w;
        n -= static_cast<size_t>(w);
        off += static_cast<uint64_t>(w);
    }
    return true;
#endif
}

bool pread_all_fd(int fd, uint8_t* p, size_t n, uint64_t off, std::string& err, SessionError& kind) {
#ifdef _WIN32
    (void) fd; (void) p; (void) n; (void) off;
    err = "v2 POSIX O_DIRECT unsupported on Windows";
    kind = SessionError::io;
    return false;
#else
    while (n > 0) {
        const ssize_t r = ::pread(fd, p, n, static_cast<off_t>(off));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            const int e = r < 0 ? errno : EIO;
            err = r == 0 ? std::string("unexpected EOF") : std::string(std::strerror(e));
            kind = r == 0 ? SessionError::invalid : errno_kind(e);
            return false;
        }
        p += r;
        n -= static_cast<size_t>(r);
        off += static_cast<uint64_t>(r);
    }
    return true;
#endif
}

#ifndef _WIN32
int open_direct_rdonly(const char* path, bool& used_direct, std::string& err, SessionError& kind) {
    int base = O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC;
#ifdef O_NOATIME
    int flags = base | O_DIRECT | O_NOATIME;
    int fd = ::open(path, flags);
    if (fd < 0 && errno == EPERM) {
        flags = base | O_DIRECT;
        fd = ::open(path, flags);
    }
    if (fd < 0 && errno == EINVAL) {
        flags = base | O_NOATIME;
        fd = ::open(path, flags);
        if (fd < 0 && errno == EPERM) fd = ::open(path, base);
        used_direct = false;
        if (fd >= 0) return fd;
    }
#else
    int fd = ::open(path, base | O_DIRECT);
    if (fd < 0 && errno == EINVAL) {
        fd = ::open(path, base);
        used_direct = false;
        if (fd >= 0) return fd;
    }
#endif
    if (fd >= 0) { used_direct = (flags & O_DIRECT) != 0; return fd; }
    kind = errno == ELOOP ? SessionError::invalid : errno_kind(errno);
    err = errno == ELOOP ? std::string("a symbolic link, not a file") : std::string(std::strerror(errno));
    return -1;
}

int open_direct_temp(int dirfd, const char* name, bool& used_direct, std::string& err, SessionError& kind) {
    int base = O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC;
#ifdef O_NOATIME
    int flags = base | O_DIRECT | O_NOATIME;
    int fd = ::openat(dirfd, name, flags, 0600);
    if (fd < 0 && errno == EPERM) {
        flags = base | O_DIRECT;
        fd = ::openat(dirfd, name, flags, 0600);
    }
    if (fd < 0 && errno == EINVAL) {
        flags = base | O_NOATIME;
        fd = ::openat(dirfd, name, flags, 0600);
        if (fd < 0 && errno == EPERM) fd = ::openat(dirfd, name, base, 0600);
        used_direct = false;
        if (fd >= 0) return fd;
    }
#else
    int flags = base | O_DIRECT;
    int fd = ::openat(dirfd, name, flags, 0600);
    if (fd < 0 && errno == EINVAL) {
        fd = ::openat(dirfd, name, base, 0600);
        used_direct = false;
        if (fd >= 0) return fd;
    }
#endif
    if (fd >= 0) { used_direct = (flags & O_DIRECT) != 0; return fd; }
    kind = errno_kind(errno);
    err = std::strerror(errno);
    return -1;
}
#endif

} // namespace

uint16_t session_float_to_fp16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp  = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);
        uint32_t qnan = (mant >> 13) | 0x0200u;
        return static_cast<uint16_t>(sign | 0x7C00u | (qnan ? qnan : 1u));
    }
    const int exp_unbiased = static_cast<int>(exp) - 127;
    if (exp_unbiased > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp_unbiased < -25) return static_cast<uint16_t>(sign);
    if (exp_unbiased == -25) {
        // 0.5 * 2^-24 is exact tie to even 0 when mant == 0; > 0.5 rounds up to 0x0001
        return static_cast<uint16_t>(sign | (mant > 0 ? 1u : 0u));
    }
    if (exp_unbiased < -14) {
        const uint32_t m = 0x800000u | mant;
        const int shift = (-14 - exp_unbiased) + 13;
        const uint32_t half = uint32_t(1) << (shift - 1);
        const uint32_t rem = m & ((uint32_t(1) << shift) - 1u);
        uint32_t h_mant = m >> shift;
        if (rem > half || (rem == half && (h_mant & 1u))) ++h_mant;
        return static_cast<uint16_t>(sign | h_mant);
    }
    uint32_t h_exp = static_cast<uint32_t>(exp_unbiased + 15);
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x400u) { h_mant = 0; ++h_exp; }
    }
    if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

void session_materialize_dead_fp16(const ConversationCheckpoint& c, std::vector<uint16_t>& out) {
    out.clear();
#ifdef STRATA_Q4_OPT
    const auto& cd = c.dead_view();
    if (cd.empty() || (cd.size() % sizeof(float)) != 0) return;
    const size_t n = cd.size() / sizeof(float);
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        float f = 0.0f;
        std::memcpy(&f, cd.data() + i * sizeof(float), sizeof(float));
        out[i] = session_float_to_fp16(f);
    }
#else
    if (c.dead.empty() || (c.dead.size() % sizeof(float)) != 0) return;
    const size_t n = c.dead.size() / sizeof(float);
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        float f = 0.0f;
        std::memcpy(&f, c.dead.data() + i * sizeof(float), sizeof(float));
        out[i] = session_float_to_fp16(f);
    }
#endif
}

std::array<uint8_t, 32> session_sha256_bytes(const void* data, size_t n) {
    Sha256 h;
    if (data && n) h.update(data, n);
    return h.digest();
}

std::string session_sha256_hex(const void* data, size_t n) {
    const auto d = session_sha256_bytes(data, n);
    return hex_encode(d.data(), d.size());
}

bool session_cache_compat_ns_enabled() noexcept {
#ifdef STRATA_Q4_OPT
    const char* v = std::getenv("STRATA_CACHE_COMPAT_NS");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
#else
    return false;
#endif
}

uint64_t session_compat_config_fingerprint(const SessionConfig& c) {
    Sha256 h;
    const char domain[8] = {'C', 'O', 'M', 'P', 'A', 'T', '0', '1'};
    h.update(domain, sizeof(domain));
    auto put_u64 = [&](uint64_t v) {
        uint8_t le[8];
        for (int i = 0; i < 8; ++i) le[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
        h.update(le, sizeof(le));
    };
    auto put_f64 = [&](double d) {
        uint64_t bits = 0;
        std::memcpy(&bits, &d, sizeof(bits));
        put_u64(bits);
    };
    auto put_str = [&](const std::string& s) {
        put_u64(static_cast<uint64_t>(s.size()));
        if (!s.empty()) h.update(s.data(), s.size());
    };
    put_u64(static_cast<uint64_t>(c.snapshot_format_version));
    if (c.snapshot_format_version == 0) {
        // Legacy decoupling disabled: preserve version binding when format version is unspecified.
        put_str(c.engine_version);
    }
    put_str(c.backend);
    put_str(c.kv);
    put_u64(static_cast<uint64_t>(c.max_context));
    put_u64(static_cast<uint64_t>(c.kv_resident));
    put_u64(static_cast<uint64_t>(c.mtp_window));
    put_u64(c.kv_rot ? 1ULL : 0ULL);
    put_u64(c.qsa_idx_fp16 ? 1ULL : 0ULL);
    put_u64(static_cast<uint64_t>(c.gdn_state_dtype));
    put_u64(static_cast<uint64_t>(c.head_dim));
    put_u64(static_cast<uint64_t>(c.n_layers));
    // Canonical exact-bit RoPE geometry (immune to locale/decimal rounding).
    put_u64(static_cast<uint64_t>(c.rope.type));
    put_f64(c.rope.freq_base);
    put_f64(c.rope.factor);
    put_f64(c.rope.freq_scale);
    put_f64(c.rope.orig_ctx);
    put_f64(c.rope.ext_factor);
    put_f64(c.rope.attn_factor);
    put_f64(c.rope.beta_fast);
    put_f64(c.rope.beta_slow);
    put_u64(c.cvec);
    put_u64(static_cast<uint64_t>(c.layer_split.size()));
    for (int64_t ls : c.layer_split) put_u64(static_cast<uint64_t>(ls));
    // Canonicalize switches lexicographically so insertion order never perturbs the compat key.
    std::vector<std::pair<std::string, int64_t>> sorted_sw = c.switches;
    std::sort(sorted_sw.begin(), sorted_sw.end());
    put_u64(static_cast<uint64_t>(sorted_sw.size()));
    for (const auto& [sk, sv] : sorted_sw) {
        put_str(sk);
        put_u64(static_cast<uint64_t>(sv));
    }
    // Canonicalize multi-LoRA stack lexicographically by (lowercase_sha256_hex, scale_f32_bits).
    std::vector<std::pair<std::string, uint32_t>> sorted_lora;
    sorted_lora.reserve(c.lora_stack.size());
    for (const auto& [sha, bits] : c.lora_stack) {
        std::string lo = sha;
        for (char& ch : lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        sorted_lora.emplace_back(std::move(lo), bits);
    }
    std::sort(sorted_lora.begin(), sorted_lora.end());
    put_u64(static_cast<uint64_t>(sorted_lora.size()));
    for (const auto& [lsha, lbits] : sorted_lora) {
        put_str(lsha);
        put_u64(static_cast<uint64_t>(lbits));
    }
    const auto digest = h.digest();
    uint64_t out = 0;
    for (int i = 0; i < 8; ++i) out |= (static_cast<uint64_t>(digest[static_cast<size_t>(i)]) << (i * 8));
    return out;
}

std::string session_cache_compat_key_hex16(uint64_t model_fp, uint64_t compat_config_fp) {
    // Byte-for-byte identical to terminal/serve/nvme_reaper.py:compute_cache_compat_key_hex16:
    // SHA-256("strata-compat-v1\0" || LE64(model_fp) || LE64(compat_config_fp))[:16]
    uint8_t payload[17 + 8 + 8];
    static constexpr char kDomain[17] = "strata-compat-v1"; // includes trailing NUL byte
    std::memcpy(payload, kDomain, 17);
    for (int i = 0; i < 8; ++i) {
        payload[17 + i] = static_cast<uint8_t>((model_fp >> (i * 8)) & 0xFFu);
        payload[25 + i] = static_cast<uint8_t>((compat_config_fp >> (i * 8)) & 0xFFu);
    }
    return session_sha256_hex(payload, sizeof(payload)).substr(0, 16);
}

std::array<uint8_t, 32> session_tokens_sha256(const std::vector<int32_t>& ids) {
    return session_sha256_bytes(ids.data(), ids.size() * sizeof(int32_t));
}

std::string session_tokens_sha256_hex(const std::vector<int32_t>& ids) {
    const auto d = session_tokens_sha256(ids);
    return hex_encode(d.data(), d.size());
}

uint64_t session_nvme_max_file_bytes() {
    const char* v = std::getenv("STRATA_NVME_MAX_FILE_BYTES");
    if (v && v[0] != '\0') {
        const unsigned long long x = std::strtoull(v, nullptr, 10);
        if (x >= (1ULL << 20)) return static_cast<uint64_t>(x);
    }
    return 6ULL << 30; // 6 GiB default
}

int session_spill_io_threads() {
    const char* v = std::getenv("STRATA_SPILL_IO_THREADS");
    if (v && v[0] != '\0') {
        const int t = std::atoi(v);
        if (t >= 1) return std::min(t, 16);
    }
    return 8;
}

int session_nvme_write_threads() {
    const char* v = std::getenv("STRATA_NVME_WRITE_THREADS");
    if (v && v[0] != '\0') {
        const int t = std::atoi(v);
        if (t >= 1) return std::min(t, 16);
    }
    return 2;
}

bool session_fsync_dir(const std::string& dir_path, std::string& error) {
#ifdef _WIN32
    (void) dir_path; (void) error;
    return true;
#else
    if (dir_path.empty()) return true;
    const int fd = ::open(dir_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) {
        error = std::string("fsync dir open failed: ") + std::strerror(errno);
        return false;
    }
    const int rc = ::fsync(fd);
    const int e = errno;
    ::close(fd);
    if (rc != 0 && e != EINVAL) {
        error = std::string("fsync dir failed: ") + std::strerror(e);
        return false;
    }
    return true;
#endif
}

namespace {
inline void lower_bg_io_thread_priority() {
#if defined(_WIN32)
    (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
    const long tid = ::syscall(SYS_gettid);
    (void) ::setpriority(PRIO_PROCESS, static_cast<id_t>(tid), 10);
    constexpr int kWhoProcess = 1, kClassBestEffort = 2, kLowest = 7, kClassShift = 13;
    (void) ::syscall(SYS_ioprio_set, kWhoProcess, static_cast<int>(tid), (kClassBestEffort << kClassShift) | kLowest);
    struct sched_param sp{};
    (void) ::sched_setscheduler(0, SCHED_BATCH, &sp);
#endif
}
}  // namespace

bool session_nvme_persist_enabled() {
    const char* v = std::getenv("STRATA_NVME_PERSIST");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

bool session_file_probe_v2(const std::string& path, SessionV2HeaderInfo& info, std::string& error) {
    info = {};
#ifdef _WIN32
    (void) path;
    error = "session file v2 probe unsupported on Windows";
    return false;
#else
    bool used_direct = false;
    SessionError kind = SessionError::io;
    ScopedFd fd(open_direct_rdonly(path.c_str(), used_direct, error, kind));
    if (fd.fd < 0) return false;
    struct stat st{};
    if (::fstat(fd.fd, &st) != 0) { error = std::strerror(errno); return false; }
    if (!S_ISREG(st.st_mode) || st.st_nlink != 1) { error = "not a single-link regular file"; return false; }
    const uint64_t size = static_cast<uint64_t>(st.st_size);
    if (size < kSessV2HeaderBytes + kSessV2FooterBytes || (size % kSessV2AlignBytes) != 0) {
        error = "invalid v2 file size";
        return false;
    }
    Aligned2MBuf hdr = alloc_aligned_2m(kSessV2HeaderBytes);
    if (!hdr) { error = "out of memory"; return false; }
    if (!pread_all_fd(fd.fd, hdr.get(), kSessV2HeaderBytes, 0, error, kind)) return false;
    if (std::memcmp(hdr.get(), kMagicV2, 8) != 0) { error = "not STRSESS v2"; return false; }
    uint64_t hh = 0;
    std::memcpy(&hh, hdr.get() + 248, 8);
    std::memset(hdr.get() + 248, 0, 8);
    if (hh != session_hash64(hdr.get(), kSessV2HeaderBytes, 0)) { error = "header checksum mismatch"; return false; }
    std::memcpy(&info.version, hdr.get() + 8, 4);
    uint32_t hsize = 0;
    std::memcpy(&hsize, hdr.get() + 12, 4);
    if (info.version != kVersionV2 || hsize != kSessV2HeaderBytes) { error = "unsupported v2 header"; return false; }
    std::memcpy(&info.flags, hdr.get() + 16, 4);
    std::memcpy(&info.stage_count, hdr.get() + 20, 4);
    std::memcpy(&info.model_fp, hdr.get() + 24, 8);
    std::memcpy(&info.config_fp, hdr.get() + 32, 8);
    std::memcpy(&info.seq_len, hdr.get() + 40, 8);
    std::memcpy(&info.payload_bytes, hdr.get() + 48, 8);
    std::memcpy(&info.total_file_bytes, hdr.get() + 64, 8);
    std::memcpy(&info.created_unix_s, hdr.get() + 72, 8);
    std::memcpy(&info.chunk_bytes, hdr.get() + 80, 4);
    std::memcpy(&info.chunk_count, hdr.get() + 84, 4);
    std::memcpy(info.token_ids_sha256.data(), hdr.get() + 88, 32);
    std::memcpy(info.session_key.data(), hdr.get() + 120, 32);
    std::memcpy(info.parent_base_key.data(), hdr.get() + 152, 32);
    std::memcpy(&info.token_hash64, hdr.get() + 184, 8);
    std::memcpy(&info.prefix64_hash64, hdr.get() + 224, 8);
    return info.total_file_bytes == size;
#endif
}

bool session_file_write_v2(const std::string& path, const SavedConversation& image, const SessionFileIdentity& id,
                           size_t& bytes, std::string& error, const SessionV2WriteOptions& options,
                           SessionStatus* status) {
    SessionStatus st;
    st.error = SessionError::invalid;
    bytes = 0;
#ifdef _WIN32
    (void) path; (void) image; (void) id; (void) options;
    error = "session file v2 requires POSIX O_DIRECT";
    if (status) *status = st;
    return false;
#else
    auto is_cancelled = [&] {
        if ((options.cancel && options.cancel->load(std::memory_order_acquire)) ||
            (options.cancel2 && options.cancel2->load(std::memory_order_acquire))) {
            return true;
        }
#ifdef STRATA_Q4_OPT
        if (options.deadline_steady_ns > 0 &&
            std::chrono::steady_clock::now().time_since_epoch().count() >= options.deadline_steady_ns) {
            return true;
        }
#endif
        return false;
    };
    if (is_cancelled()) {
        error = "session file v2: cancelled before start";
        if (status) *status = st;
        return false;
    }
    if (has_stage_parts(image)) {
        error = "session file v2: unsplit stage_parts cannot be saved directly";
        if (status) *status = st;
        return false;
    }

    // Mandatory async DMA barrier + pin before reading any host slab.
    SavedConversation::IoPin io_pin(image);
    image.wait_all_pending();

    const uint32_t n_stages = 1u + static_cast<uint32_t>(image.stage_images.size());
    auto stage_at = [&](uint32_t s) -> const SavedConversation& {
        return s == 0 ? image : image.stage_images[s - 1];
    };
    auto live_gdn_for = [&](uint32_t s) -> const std::vector<uint8_t>& {
#ifdef STRATA_Q4_OPT
        if (options.stage_live_gdn_overrides != nullptr &&
            s < options.stage_live_gdn_overrides->size() &&
            !(*options.stage_live_gdn_overrides)[s].empty()) {
            return (*options.stage_live_gdn_overrides)[s];
        }
#endif
        return stage_at(s).live.gdn;
    };

    const bool has_idx_fp16 = detect_idx_fp16(image);
    bool has_mtp_draft = false, has_tail_state = false, has_gdn = false;
    for (uint32_t s = 0; s < n_stages; ++s) {
        const auto& stg = stage_at(s);
        if (!live_gdn_for(s).empty()) has_gdn = true;
        if (!stg.live.ple.empty() || !stg.live.tails.empty() || !stg.live.dead.empty() || !stg.live.block_pos.empty())
            has_tail_state = true;
        for (size_t l = 0; l < stg.kv.size(); ++l)
            if (is_draft_kv_layer(stg, l)) has_mtp_draft = true;
    }
    uint32_t flags = 0;
    if (n_stages > 1) flags |= kSessV2FlagStageImages;
    if (has_mtp_draft) flags |= kSessV2FlagMtpDraft;
    if (has_idx_fp16) flags |= kSessV2FlagIdxFp16;
    if (options.is_immutable_base) flags |= kSessV2FlagImmutableBase;
    if (has_tail_state) flags |= kSessV2FlagTailState;
    if (has_gdn) flags |= kSessV2FlagGdn;

    // Materialize fresh dead_fp16 vectors (never serialize stale cached dead_fp16).
    struct StageMatDead {
        std::vector<uint16_t> live;
        std::vector<std::vector<uint16_t>> cps;
    };
    std::vector<StageMatDead> mat_dead(n_stages);
    auto want_dead_fp16 = [&](const ConversationCheckpoint& c) -> bool {
#ifdef STRATA_Q4_OPT
        if (c.dead_view().empty() || (c.dead_view().size() % sizeof(float)) != 0) return false;
        return options.materialize_idx_fp16 && (has_idx_fp16 || !c.dead_fp16_view().empty());
#else
        if (c.dead.empty() || (c.dead.size() % sizeof(float)) != 0) return false;
        return options.materialize_idx_fp16 && (has_idx_fp16 || !c.dead_fp16.empty());
#endif
    };
    for (uint32_t s = 0; s < n_stages; ++s) {
        const auto& stg = stage_at(s);
        if (want_dead_fp16(stg.live)) {
            session_materialize_dead_fp16(stg.live, mat_dead[s].live);
            flags |= kSessV2FlagIdxFp16;
        }
        mat_dead[s].cps.resize(stg.checkpoints.size());
        for (size_t ci = 0; ci < stg.checkpoints.size(); ++ci) {
            if (want_dead_fp16(stg.checkpoints[ci])) {
                session_materialize_dead_fp16(stg.checkpoints[ci], mat_dead[s].cps[ci]);
                flags |= kSessV2FlagIdxFp16;
            }
        }
    }

    // Build metadata sections (TokenIds + StageMeta) in contiguous host memory.
    BufWriter tok_w;
    tok_w.i32s(image.live.ids);
    const std::array<uint8_t, 32> tok_sha = session_tokens_sha256(image.live.ids);
    const uint64_t tok_tail_h = session_hash64(image.live.ids.data(), image.live.ids.size() * sizeof(int32_t), 0);
    const uint64_t prefix64_h = session_hash64(
        image.live.ids.data(), std::min<size_t>(64, image.live.ids.size()) * sizeof(int32_t), 0);

    BufWriter meta_w;
    meta_w.u32(n_stages);
    auto write_cp_meta = [&](const ConversationCheckpoint& c, size_t dead_fp16_elems, size_t gdn_bytes) {
#ifdef STRATA_Q4_OPT
        meta_w.i32s(c.ids_view());
        meta_w.imgs(c.imgs_view());
        meta_w.u64(c.used);
        meta_w.u8(c.pinned ? 1 : 0);
        meta_w.u64(gdn_bytes);
        meta_w.u64(c.ple_view().size());
        meta_w.u64(c.tails_view().size());
        meta_w.u64(c.dead_view().size());
        meta_w.u64(c.block_pos_view().size());
#else
        meta_w.i32s(c.ids);
        meta_w.imgs(c.imgs);
        meta_w.u64(c.used);
        meta_w.u8(c.pinned ? 1 : 0);
        meta_w.u64(gdn_bytes);
        meta_w.u64(c.ple.size());
        meta_w.u64(c.tails.size());
        meta_w.u64(c.dead.size());
        meta_w.u64(c.block_pos.size());
#endif
        meta_w.u64(dead_fp16_elems);
    };
    for (uint32_t s = 0; s < n_stages; ++s) {
        const auto& stg = stage_at(s);
        for (int64_t g : stg.geometry) meta_w.i64(g);
        meta_w.i64(stg.layer_lo);
        meta_w.i64(stg.layer_hi);
        meta_w.u8(stg.cvec ? 1 : 0);
        write_cp_meta(stg.live, mat_dead[s].live.size(), live_gdn_for(s).size());
        meta_w.u64(stg.checkpoints.size());
        for (size_t ci = 0; ci < stg.checkpoints.size(); ++ci)
#ifdef STRATA_Q4_OPT
            write_cp_meta(stg.checkpoints[ci], mat_dead[s].cps[ci].size(), stg.checkpoints[ci].gdn_view().size());
#else
            write_cp_meta(stg.checkpoints[ci], mat_dead[s].cps[ci].size(), stg.checkpoints[ci].gdn.size());
#endif
        meta_w.u64(stg.kv.size());
        for (const auto& k : stg.kv) {
            meta_w.i64(k.format); meta_w.i64(k.cells); meta_w.i64(k.heads);
            meta_w.i64(k.head_dim); meta_w.i64(k.page_size); meta_w.i64(k.pooled_rows); meta_w.i64(k.idx_dim);
            meta_w.u64(k.k.size()); meta_w.u64(k.v.size());
            meta_w.u64(k.k_scale.size()); meta_w.u64(k.v_scale.size()); meta_w.u64(k.pooled.size());
        }
    }

    // Build section TOC + zero-copy ConstSpan table over all stage buffers.
    std::vector<SessV2SectionEntry> sections;
    std::vector<ConstSpan> spans;
    uint64_t pay_off = 0;
    auto push_sec = [&](SessV2SectionKind kind, uint32_t stage, uint64_t start_off, uint64_t end_off, uint64_t h) {
        if (end_off <= start_off) return;
        if (sections.size() < kSessV2MaxSections) {
            sections.push_back(SessV2SectionEntry{static_cast<uint32_t>(kind), stage, start_off, end_off - start_off, h});
        }
    };

    const uint64_t tok_start = pay_off;
    add_const_span(spans, pay_off, tok_w.buf.data(), tok_w.buf.size());
    push_sec(SessV2SectionKind::TokenIds, 0, tok_start, pay_off, session_hash64(tok_w.buf.data(), tok_w.buf.size(), 0));

    const uint64_t meta_start = pay_off;
    add_const_span(spans, pay_off, meta_w.buf.data(), meta_w.buf.size());
    push_sec(SessV2SectionKind::StageMeta, 0, meta_start, pay_off, session_hash64(meta_w.buf.data(), meta_w.buf.size(), 0));

    for (uint32_t s = 0; s < n_stages; ++s) {
        const auto& stg = stage_at(s);
        // TailState: ple, tails, dead, block_pos (live + checkpoints)
        const uint64_t tail_s = pay_off;
        auto add_tail = [&](const ConversationCheckpoint& c) {
#ifdef STRATA_Q4_OPT
            add_const_span(spans, pay_off, c.ple_view().data(), c.ple_view().size());
            add_const_span(spans, pay_off, c.tails_view().data(), c.tails_view().size());
            add_const_span(spans, pay_off, c.dead_view().data(), c.dead_view().size());
            add_const_span(spans, pay_off, c.block_pos_view().data(), c.block_pos_view().size());
#else
            add_const_span(spans, pay_off, c.ple.data(), c.ple.size());
            add_const_span(spans, pay_off, c.tails.data(), c.tails.size());
            add_const_span(spans, pay_off, c.dead.data(), c.dead.size());
            add_const_span(spans, pay_off, c.block_pos.data(), c.block_pos.size());
#endif
        };
        add_tail(stg.live);
        for (const auto& c : stg.checkpoints) add_tail(c);
        push_sec(SessV2SectionKind::TailState, s, tail_s, pay_off, 0);

        // GdnState: live + checkpoints
        const uint64_t gdn_s = pay_off;
        const auto& lgdn = live_gdn_for(s);
        add_const_span(spans, pay_off, lgdn.data(), lgdn.size());
#ifdef STRATA_Q4_OPT
        for (const auto& c : stg.checkpoints) add_const_span(spans, pay_off, c.gdn_view().data(), c.gdn_view().size());
#else
        for (const auto& c : stg.checkpoints) add_const_span(spans, pay_off, c.gdn.data(), c.gdn.size());
#endif
        push_sec(SessV2SectionKind::GdnState, s, gdn_s, pay_off, 0);

        // IdxFp16: materialized dead_fp16 + main kv pooled
        const uint64_t idx_s = pay_off;
        add_const_span(spans, pay_off, mat_dead[s].live.data(), mat_dead[s].live.size() * sizeof(uint16_t));
        for (const auto& v : mat_dead[s].cps) add_const_span(spans, pay_off, v.data(), v.size() * sizeof(uint16_t));
        for (size_t l = 0; l < stg.kv.size(); ++l) {
            if (!is_draft_kv_layer(stg, l)) add_const_buf(spans, pay_off, stg.kv[l].pooled);
        }
        push_sec(SessV2SectionKind::IdxFp16, s, idx_s, pay_off, 0);

        // QsaKv: main kv layers (k, v, k_scale, v_scale)
        const uint64_t kv_s = pay_off;
        for (size_t l = 0; l < stg.kv.size(); ++l) {
            if (is_draft_kv_layer(stg, l)) continue;
            add_const_buf(spans, pay_off, stg.kv[l].k);
            add_const_buf(spans, pay_off, stg.kv[l].v);
            add_const_buf(spans, pay_off, stg.kv[l].k_scale);
            add_const_buf(spans, pay_off, stg.kv[l].v_scale);
        }
        push_sec(SessV2SectionKind::QsaKv, s, kv_s, pay_off, 0);

        // MtpDraft: draft kv layer (all 5 parts)
        const uint64_t mtp_s = pay_off;
        for (size_t l = 0; l < stg.kv.size(); ++l) {
            if (!is_draft_kv_layer(stg, l)) continue;
            add_const_buf(spans, pay_off, stg.kv[l].k);
            add_const_buf(spans, pay_off, stg.kv[l].v);
            add_const_buf(spans, pay_off, stg.kv[l].k_scale);
            add_const_buf(spans, pay_off, stg.kv[l].v_scale);
            add_const_buf(spans, pay_off, stg.kv[l].pooled);
        }
        push_sec(SessV2SectionKind::MtpDraft, s, mtp_s, pay_off, 0);
    }

    const uint64_t payload_bytes = pay_off;
    const uint64_t padded_payload = ((payload_bytes + kSessV2AlignBytes - 1) / kSessV2AlignBytes) * kSessV2AlignBytes;
    const uint64_t total_file_bytes = kSessV2HeaderBytes + padded_payload + kSessV2FooterBytes;
    const uint64_t max_allowed = session_nvme_max_file_bytes();
    if (total_file_bytes > max_allowed) {
        error = "session file v2: total size " + std::to_string(total_file_bytes) +
                " exceeds STRATA_NVME_MAX_FILE_BYTES (" + std::to_string(max_allowed) + ")";
        if (status) *status = st;
        return false;
    }

    uint32_t chunk_bytes = kSessV2ChunkBytes;
    if (padded_payload > uint64_t(kSessV2MaxChunks) * chunk_bytes) {
        chunk_bytes = 8u << 20;
    }
    const uint32_t chunk_count = padded_payload == 0 ? 0u
        : static_cast<uint32_t>((padded_payload + chunk_bytes - 1) / chunk_bytes);
    if (chunk_count > kSessV2MaxChunks) {
        error = "session file v2: file too large for chunk hash table";
        if (status) *status = st;
        return false;
    }

    if (options.min_free_bytes > 0) {
        uint64_t avail = 0;
        if (!free_space(path, avail)) {
            st.error = SessionError::io;
            error = "session file v2: cannot read free space for " + path;
            if (status) *status = st;
            return false;
        }
        if (avail < total_file_bytes || avail - total_file_bytes < options.min_free_bytes) {
            st.error = SessionError::storage;
            error = "session file v2: insufficient disk space";
            if (status) *status = st;
            return false;
        }
    }

    std::string dst_dir, dst_leaf;
    if (!split_path(path, dst_dir, dst_leaf, error)) {
        if (status) *status = st;
        return false;
    }
    const std::string dst_dir_open = dst_dir.empty() ? std::string(".") : dst_dir;
    ScopedFd dst_dirfd(::open(dst_dir_open.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (dst_dirfd.fd < 0) {
        st.error = errno_kind(errno);
        error = "session file v2: cannot open target dir " + dst_dir_open + ": " + std::strerror(errno);
        if (status) *status = st;
        return false;
    }

    bool use_tmp_dir = !options.tmp_dir.empty();
    ScopedFd tmp_dirfd;
    if (use_tmp_dir) {
        tmp_dirfd.reset(::open(options.tmp_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
        if (tmp_dirfd.fd < 0) use_tmp_dir = false;
    }
    const int active_tmp_dirfd = use_tmp_dir ? tmp_dirfd.fd : dst_dirfd.fd;
    std::string tmp_name;
    ScopedFd tmp_fd;
    bool used_direct = false;
    static std::atomic<uint64_t> tmp_seq{1};
    for (int attempt = 0; attempt < 8; ++attempt) {
        const uint64_t tid_hash = std::hash<std::thread::id>{}(std::this_thread::get_id()) & 0xFFFFFFFFull;
        const uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
        tmp_name = std::to_string(static_cast<long>(::getpid())) + "_" + std::to_string(tid_hash) + "_" +
                   std::to_string(seq) + ".tmp";
        SessionError oerr = SessionError::io;
        int fd = open_direct_temp(active_tmp_dirfd, tmp_name.c_str(), used_direct, error, oerr);
        if (fd >= 0) { tmp_fd.reset(fd); break; }
        st.error = oerr;
        if (errno != EEXIST) break;
    }
    if (tmp_fd.fd < 0) {
        error = "session file v2: cannot create temp file: " + error;
        if (status) *status = st;
        return false;
    }

    bool tmp_owned = true;
    struct TmpCleanup {
        int dirfd;
        const std::string& name;
        bool& owned;
        ~TmpCleanup() { if (owned && dirfd >= 0) ::unlinkat(dirfd, name.c_str(), 0); }
    } tmp_cleanup{active_tmp_dirfd, tmp_name, tmp_owned};

    // Preallocate extents to prevent fragmentation.
    int alloc_rc = ::fallocate(tmp_fd.fd, 0, 0, static_cast<off_t>(total_file_bytes));
    if (alloc_rc != 0 && (errno == EOPNOTSUPP || errno == ENOSYS)) {
        alloc_rc = ::ftruncate(tmp_fd.fd, static_cast<off_t>(total_file_bytes));
    }
    if (alloc_rc != 0) {
        const int e = errno;
        st.error = errno_kind(e);
        error = std::string("session file v2: fallocate failed: ") + std::strerror(e);
        if (status) *status = st;
        return false;
    }

    std::vector<uint64_t> chunk_hashes(chunk_count, 0);
    const int requested_threads = options.io_threads > 0
        ? options.io_threads
        : (options.is_background ? session_nvme_write_threads() : session_spill_io_threads());
    const int n_threads = std::max(1, std::min<int>(requested_threads, std::max<int>(1, static_cast<int>(chunk_count))));

    std::atomic<uint32_t> next_chunk{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string io_err;
    SessionError io_kind = SessionError::io;

    auto worker = [&]() {
        if (options.is_background) lower_bg_io_thread_priority();
        Aligned2MBuf bounce = alloc_aligned_2m(chunk_bytes);
        if (!bounce) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!failed.exchange(true)) { io_err = "out of memory for 2 MiB bounce buffer"; io_kind = SessionError::memory; }
            return;
        }
        for (;;) {
            while (options.is_background && options.preempt_readers &&
                   options.preempt_readers->load(std::memory_order_acquire) > 0 &&
                   !(options.bypass_preempt && options.bypass_preempt->load(std::memory_order_acquire))) {
                if (is_cancelled() || failed.load(std::memory_order_acquire)) return;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            if (is_cancelled() || failed.load(std::memory_order_acquire)) return;
            const uint32_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (c >= chunk_count) return;

            const uint64_t c_off = static_cast<uint64_t>(c) * chunk_bytes;
            const size_t valid_len = c_off < payload_bytes
                ? static_cast<size_t>(std::min<uint64_t>(chunk_bytes, payload_bytes - c_off)) : 0;
            const size_t aligned_len = static_cast<size_t>(std::min<uint64_t>(chunk_bytes, padded_payload - c_off));
            if (valid_len > 0) gather_range(spans, c_off, valid_len, bounce.get());
            if (aligned_len > valid_len) std::memset(bounce.get() + valid_len, 0, aligned_len - valid_len);
            chunk_hashes[c] = session_hash64(bounce.get(), valid_len, 0);

            std::string werr;
            SessionError wkind = SessionError::io;
            if (!pwrite_all_fd(tmp_fd.fd, bounce.get(), aligned_len, kSessV2HeaderBytes + c_off, werr, wkind)) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!failed.exchange(true)) { io_err = werr; io_kind = wkind; }
                return;
            }
        }
    };

    if (chunk_count > 0) {
        if (n_threads == 1) {
            worker();
        } else {
            std::vector<std::thread> threads;
            threads.reserve(static_cast<size_t>(n_threads));
            for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker);
            for (auto& th : threads) th.join();
        }
    }

    if (is_cancelled()) {
        st.error = SessionError::io;
        error = "session file v2: write cancelled";
        if (status) *status = st;
        return false;
    }
    if (failed.load(std::memory_order_acquire)) {
        st.error = io_kind;
        error = "session file v2: " + io_err;
        if (status) *status = st;
        return false;
    }

    const std::array<uint8_t, 32> sess_key_b = key_to_bytes32(options.session_key);
    const std::array<uint8_t, 32> base_key_b = key_to_bytes32(options.parent_base_key);
    const uint64_t payload_hash64 = session_hash64(
        chunk_hashes.data(), chunk_hashes.size() * sizeof(uint64_t), payload_bytes);
    const uint64_t seq_len = image.live.ids.size();
    const uint64_t created_s = static_cast<uint64_t>(std::max<std::time_t>(0, std::time(nullptr)));

    Aligned2MBuf hdr_buf = alloc_aligned_2m(kSessV2HeaderBytes, true);
    Aligned2MBuf ftr_buf = alloc_aligned_2m(kSessV2FooterBytes, true);
    if (!hdr_buf || !ftr_buf) {
        st.error = SessionError::memory;
        error = "session file v2: out of memory for header/footer";
        if (status) *status = st;
        return false;
    }
    uint8_t* h = hdr_buf.get();
    std::memcpy(h + 0, kMagicV2, 8);
    std::memcpy(h + 8, &kVersionV2, 4);
    std::memcpy(h + 12, &kSessV2HeaderBytes, 4);
    std::memcpy(h + 16, &flags, 4);
    std::memcpy(h + 20, &n_stages, 4);
    std::memcpy(h + 24, &id.model, 8);
    std::memcpy(h + 32, &id.config, 8);
    std::memcpy(h + 40, &seq_len, 8);
    std::memcpy(h + 48, &payload_bytes, 8);
    std::memcpy(h + 56, &padded_payload, 8);
    std::memcpy(h + 64, &total_file_bytes, 8);
    std::memcpy(h + 72, &created_s, 8);
    std::memcpy(h + 80, &chunk_bytes, 4);
    std::memcpy(h + 84, &chunk_count, 4);
    std::memcpy(h + 88, tok_sha.data(), 32);
    std::memcpy(h + 120, sess_key_b.data(), 32);
    std::memcpy(h + 152, base_key_b.data(), 32);
    std::memcpy(h + 184, &tok_tail_h, 8);
    std::memcpy(h + 192, options.layer_split.data(), 32);
    std::memcpy(h + 224, &prefix64_h, 8);
    const uint32_t sec_cnt = static_cast<uint32_t>(sections.size());
    std::memcpy(h + 240, &sec_cnt, 4);
    if (sec_cnt > 0) std::memcpy(h + 256, sections.data(), sec_cnt * sizeof(SessV2SectionEntry));
    if (chunk_count > 0) std::memcpy(h + 2304, chunk_hashes.data(), chunk_count * sizeof(uint64_t));
    std::memset(h + 248, 0, 8);
    const uint64_t hh = session_hash64(h, kSessV2HeaderBytes, 0);
    std::memcpy(h + 248, &hh, 8);

    uint8_t* ftr = ftr_buf.get();
    std::memcpy(ftr + 0, &payload_hash64, 8);
    std::memcpy(ftr + 8, &seq_len, 8);
    std::memcpy(ftr + 16, sess_key_b.data(), 32);
    std::memcpy(ftr + 4088, kEndV2, 8);

    std::string werr;
    SessionError wkind = SessionError::io;
    if (!pwrite_all_fd(tmp_fd.fd, h, kSessV2HeaderBytes, 0, werr, wkind) ||
        !pwrite_all_fd(tmp_fd.fd, ftr, kSessV2FooterBytes, kSessV2HeaderBytes + padded_payload, werr, wkind)) {
        st.error = wkind;
        error = "session file v2: " + werr;
        if (status) *status = st;
        return false;
    }
    if (options.durable) {
        while (::fdatasync(tmp_fd.fd) != 0) {
            if (errno == EINTR) continue;
            st.error = errno_kind(errno);
            error = std::string("session file v2: fdatasync failed: ") + std::strerror(errno);
            if (status) *status = st;
            return false;
        }
    }
    tmp_fd.reset();

    // Acquire .shard.lock (flock LOCK_EX) across renameat to prevent inode unlink race with reaper.
    const std::string lock_path = !options.shard_lock_path.empty()
        ? options.shard_lock_path
        : (dst_dir_open + "/.shard.lock");
    ScopedFd shard_lock_fd(::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600));
    if (shard_lock_fd.fd >= 0) {
        while (::flock(shard_lock_fd.fd, LOCK_EX) != 0 && errno == EINTR) {}
    }

    if (::renameat(active_tmp_dirfd, tmp_name.c_str(), dst_dirfd.fd, dst_leaf.c_str()) != 0) {
        const int e = errno;
        st.error = errno_kind(e);
        error = std::string("session file v2: renameat failed: ") + std::strerror(e);
        if (status) *status = st;
        return false;
    }
    tmp_owned = false;
    st.published = true;
    shard_lock_fd.reset();

    if (options.durable && options.sync_parent_dir) {
        if (::fsync(dst_dirfd.fd) != 0) {
            if (errno == EINVAL) {
                st.dir_flush_unsupported = true;
            } else {
                st.error = errno_kind(errno);
                error = std::string("session file v2: fsync dir failed: ") + std::strerror(errno);
                if (status) *status = st;
                return false;
            }
        }
    }

    bytes = static_cast<size_t>(total_file_bytes);
    st.error = SessionError::none;
    if (status) *status = st;
    return true;
#endif
}

bool session_file_read_v2(const std::string& path, const SessionFileIdentity& id, SavedConversation& image,
                          size_t& bytes, std::string& error, const SessionReadLimits& limits,
                          const SessionV2ReadOptions& v2_options, SessionStatus* status) {
    SessionStatus st;
    st.error = SessionError::invalid;
    bytes = 0;
#ifdef _WIN32
    (void) path; (void) id; (void) image; (void) limits; (void) v2_options;
    error = "session file v2 requires POSIX O_DIRECT";
    if (status) *status = st;
    return false;
#else
    const auto t_read_start = std::chrono::steady_clock::now();
    uint64_t io_ns_acc = 0;
    uint64_t scatter_ns_acc = 0;
    uint64_t hash_ns_acc = 0;
    double alloc_ms = 0.0;

    ActiveReaderGuard reader_guard(v2_options.active_readers);

    bool used_direct = false;
    SessionError oerr = SessionError::io;
    ScopedFd fd(open_direct_rdonly(path.c_str(), used_direct, error, oerr));
    if (fd.fd < 0) {
        st.error = oerr;
        if (status) *status = st;
        return false;
    }

    struct stat fst{};
    if (::fstat(fd.fd, &fst) != 0) {
        st.error = errno_kind(errno);
        error = std::string("session file v2: fstat failed: ") + std::strerror(errno);
        if (status) *status = st;
        return false;
    }
    if (!S_ISREG(fst.st_mode)) { error = "session file v2: not a regular file"; if (status) *status = st; return false; }
    if (fst.st_nlink != 1) { error = "session file v2: file has hard links"; if (status) *status = st; return false; }
    {
        const int fl = ::fcntl(fd.fd, F_GETFL);
        if (fl >= 0) ::fcntl(fd.fd, F_SETFL, fl & ~O_NONBLOCK);
    }

    while (::flock(fd.fd, LOCK_SH | LOCK_NB) != 0) {
        if (errno == EINTR) continue;
        st.error = SessionError::io;
        error = std::string("session file v2: flock LOCK_SH failed: ") + std::strerror(errno);
        if (status) *status = st;
        return false;
    }

    const uint64_t size = static_cast<uint64_t>(fst.st_size);
    const uint64_t v2_max = v2_options.max_file_bytes > 0 ? v2_options.max_file_bytes : session_nvme_max_file_bytes();
    const uint64_t lim_max = session_read_max_file_bytes(limits);
    const uint64_t max_allowed = std::min(v2_max, lim_max);
    if (size < kSessV2HeaderBytes + kSessV2FooterBytes || (size % kSessV2AlignBytes) != 0) {
        error = "session file v2: invalid aligned file size";
        if (status) *status = st;
        return false;
    }
    if (size > max_allowed || size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        error = "session file v2: size " + std::to_string(size) + " exceeds limit " + std::to_string(max_allowed);
        if (status) *status = st;
        return false;
    }

    Aligned2MBuf hdr_buf = alloc_aligned_2m(kSessV2HeaderBytes);
    Aligned2MBuf ftr_buf = alloc_aligned_2m(kSessV2FooterBytes);
    if (!hdr_buf || !ftr_buf) {
        st.error = SessionError::memory;
        error = "session file v2: out of memory for header/footer";
        if (status) *status = st;
        return false;
    }
    SessionError rkind = SessionError::io;
    {
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = pread_all_fd(fd.fd, hdr_buf.get(), kSessV2HeaderBytes, 0, error, rkind);
        io_ns_acc += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        if (!ok) {
            st.error = rkind;
            if (status) *status = st;
            return false;
        }
    }
    const uint8_t* h = hdr_buf.get();
    if (std::memcmp(h, kMagic, 8) == 0) {
        fd.reset();
        return session_file_read(path, id, image, bytes, error, limits, status);
    }
    if (std::memcmp(h, kMagicV2, 8) != 0) {
        error = "session file v2: invalid magic";
        if (status) *status = st;
        return false;
    }
    {
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = pread_all_fd(fd.fd, ftr_buf.get(), kSessV2FooterBytes, size - kSessV2FooterBytes, error, rkind);
        io_ns_acc += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        if (!ok) {
            st.error = rkind;
            if (status) *status = st;
            return false;
        }
    }
    uint64_t hh = 0;
    std::memcpy(&hh, h + 248, 8);
    std::memset(hdr_buf.get() + 248, 0, 8);
    if (hh != session_hash64(h, kSessV2HeaderBytes, 0)) {
        error = "session file v2: header checksum mismatch";
        if (status) *status = st;
        return false;
    }

    uint32_t version = 0, hsize = 0, flags = 0, n_stages = 0, chunk_bytes = 0, chunk_count = 0, sec_cnt = 0;
    uint64_t model = 0, config = 0, seq_len = 0, payload_bytes = 0, padded_payload = 0, total_file_bytes = 0;
    std::array<uint8_t, 32> tok_sha{}, sess_key_b{}, base_key_b{};
    std::memcpy(&version, h + 8, 4);
    std::memcpy(&hsize, h + 12, 4);
    std::memcpy(&flags, h + 16, 4);
    std::memcpy(&n_stages, h + 20, 4);
    std::memcpy(&model, h + 24, 8);
    std::memcpy(&config, h + 32, 8);
    std::memcpy(&seq_len, h + 40, 8);
    std::memcpy(&payload_bytes, h + 48, 8);
    std::memcpy(&padded_payload, h + 56, 8);
    std::memcpy(&total_file_bytes, h + 64, 8);
    std::memcpy(&chunk_bytes, h + 80, 4);
    std::memcpy(&chunk_count, h + 84, 4);
    uint64_t hdr_tok_h = 0, hdr_p64_h = 0;
    std::memcpy(tok_sha.data(), h + 88, 32);
    std::memcpy(sess_key_b.data(), h + 120, 32);
    std::memcpy(base_key_b.data(), h + 152, 32);
    std::memcpy(&hdr_tok_h, h + 184, 8);
    std::memcpy(&hdr_p64_h, h + 224, 8);
    std::memcpy(&sec_cnt, h + 240, 4);

    if (version != kVersionV2 || hsize != kSessV2HeaderBytes) { error = "session file v2: unsupported header version"; if (status) *status = st; return false; }
    if (model != id.model) { error = "session file v2: model fingerprint mismatch"; if (status) *status = st; return false; }
    if (config != id.config) { error = "session file v2: config fingerprint mismatch"; if (status) *status = st; return false; }
    if (total_file_bytes != size || padded_payload != size - kSessV2HeaderBytes - kSessV2FooterBytes ||
        payload_bytes > padded_payload || padded_payload - payload_bytes >= kSessV2AlignBytes) {
        error = "session file v2: size fields mismatch";
        if (status) *status = st;
        return false;
    }
    if ((chunk_bytes != kSessV2ChunkBytes && chunk_bytes != (8u << 20)) || chunk_count > kSessV2MaxChunks) {
        error = "session file v2: invalid chunk geometry";
        if (status) *status = st;
        return false;
    }
    const uint32_t expected_chunks = padded_payload == 0 ? 0u
        : static_cast<uint32_t>((padded_payload + chunk_bytes - 1) / chunk_bytes);
    if (chunk_count != expected_chunks || sec_cnt > kSessV2MaxSections || n_stages == 0 || n_stages > 64) {
        error = "session file v2: invalid chunk/section/stage counts";
        if (status) *status = st;
        return false;
    }
    if (seq_len > limits.max_tokens) {
        error = "session file v2: seq_len exceeds max_tokens";
        if (status) *status = st;
        return false;
    }
    if (v2_options.expect_seq >= 0 && static_cast<int64_t>(seq_len) != v2_options.expect_seq) {
        error = "session file v2: seq_len mismatch";
        if (status) *status = st;
        return false;
    }
    const bool strict_base = v2_options.is_base_clone || ((flags & kSessV2FlagImmutableBase) != 0);
    if (strict_base) {
        if (v2_options.prompt_len >= 0 && static_cast<int64_t>(seq_len) > v2_options.prompt_len) {
            error = "session file v2: seq_len exceeds prompt_len";
            if (status) *status = st;
            return false;
        }
        if (v2_options.expect_hash64 != 0 && hdr_tok_h != 0 && hdr_tok_h != v2_options.expect_hash64) {
            error = "session file v2: token hash64 mismatch";
            if (status) *status = st;
            return false;
        }
    } else {
        if (v2_options.prompt_len >= 0 && v2_options.prompt_len < v2_options.min_hydrate_tokens) {
            error = "session file v2: prompt_len below min_hydrate_tokens";
            if (status) *status = st;
            return false;
        }
    }
    if (v2_options.expect_prefix_hash64 != 0 && hdr_p64_h != 0 && hdr_p64_h != v2_options.expect_prefix_hash64) {
        error = "session file v2: prefix64 hash mismatch";
        if (status) *status = st;
        return false;
    }
    if (!v2_options.expect_token_sha256_hex.empty()) {
        std::array<uint8_t, 32> exp_sha{};
        if (!hex_decode_32(v2_options.expect_token_sha256_hex, exp_sha) || exp_sha != tok_sha) {
            error = "session file v2: token_ids_sha256 mismatch";
            if (status) *status = st;
            return false;
        }
    }

    const uint8_t* ftr = ftr_buf.get();
    uint64_t ftr_payload_hash = 0, ftr_seq = 0;
    std::array<uint8_t, 32> ftr_sess_key{};
    std::memcpy(&ftr_payload_hash, ftr + 0, 8);
    std::memcpy(&ftr_seq, ftr + 8, 8);
    std::memcpy(ftr_sess_key.data(), ftr + 16, 32);
    if (std::memcmp(ftr + 4088, kEndV2, 8) != 0) {
        error = "session file v2: bad STRSEND\\x02 end marker";
        if (status) *status = st;
        return false;
    }
    if (ftr_seq != seq_len || ftr_sess_key != sess_key_b) {
        error = "session file v2: footer echo mismatch";
        if (status) *status = st;
        return false;
    }

    std::vector<SessV2SectionEntry> sections(sec_cnt);
    if (sec_cnt > 0) std::memcpy(sections.data(), h + 256, sec_cnt * sizeof(SessV2SectionEntry));
    std::vector<uint64_t> chunk_hashes(chunk_count, 0);
    if (chunk_count > 0) std::memcpy(chunk_hashes.data(), h + 2304, chunk_count * sizeof(uint64_t));

    if (ftr_payload_hash != session_hash64(chunk_hashes.data(), chunk_hashes.size() * sizeof(uint64_t), payload_bytes)) {
        error = "session file v2: payload_hash64 mismatch";
        if (status) *status = st;
        return false;
    }

    // Locate TokenIds + StageMeta sections at start of payload.
    uint64_t tok_off = 0, tok_bytes = 0, meta_off = 0, meta_bytes = 0;
    bool have_tok = false, have_meta = false;
    for (const auto& s : sections) {
        if (s.offset > payload_bytes || s.bytes > payload_bytes - s.offset) {
            error = "session file v2: section out of bounds";
            if (status) *status = st;
            return false;
        }
        if (s.kind == static_cast<uint32_t>(SessV2SectionKind::TokenIds)) {
            tok_off = s.offset; tok_bytes = s.bytes; have_tok = true;
        } else if (s.kind == static_cast<uint32_t>(SessV2SectionKind::StageMeta)) {
            meta_off = s.offset; meta_bytes = s.bytes; have_meta = true;
        }
    }
    if (!have_tok || !have_meta || tok_off != 0 || meta_off != tok_bytes) {
        error = "session file v2: missing or misordered TokenIds/StageMeta sections";
        if (status) *status = st;
        return false;
    }
    const uint64_t header_meta_end = meta_off + meta_bytes;
    if (header_meta_end > (uint64_t(128) << 20)) {
        error = "session file v2: metadata section too large";
        if (status) *status = st;
        return false;
    }

    if (limits.admit) {
        std::string why;
        if (!limits.admit(session_read_peak_bytes(size), why)) {
            st.error = SessionError::memory;
            error = "session file v2: " + why;
            if (status) *status = st;
            return false;
        }
    }

    // Read metadata chunks [0 .. meta_end_chunk], verifying chunk hashes inline.
    const uint32_t meta_chunks = header_meta_end == 0 ? 0u
        : static_cast<uint32_t>((header_meta_end + chunk_bytes - 1) / chunk_bytes);
    if (meta_chunks > chunk_count) {
        error = "session file v2: metadata exceeds chunk count";
        if (status) *status = st;
        return false;
    }
    std::vector<Aligned2MBuf> meta_chunk_bufs(meta_chunks);
    std::unique_ptr<uint8_t[]> meta_raw(
        header_meta_end > 0 ? new uint8_t[static_cast<size_t>(header_meta_end)] : nullptr);
    if (meta_chunks == 1) {
        Aligned2MBuf cb = alloc_aligned_2m(chunk_bytes);
        if (!cb) { st.error = SessionError::memory; error = "session file v2: OOM"; if (status) *status = st; return false; }
        const size_t valid_len = static_cast<size_t>(std::min<uint64_t>(chunk_bytes, payload_bytes));
        const size_t aligned_len = static_cast<size_t>(std::min<uint64_t>(chunk_bytes, padded_payload));
        {
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = pread_all_fd(fd.fd, cb.get(), aligned_len, kSessV2HeaderBytes, error, rkind);
            io_ns_acc += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            if (!ok) {
                st.error = rkind;
                if (status) *status = st;
                return false;
            }
        }
        {
            const auto t0 = std::chrono::steady_clock::now();
            const uint64_t h0 = session_hash64(cb.get(), valid_len, 0);
            hash_ns_acc += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            if (h0 != chunk_hashes[0]) {
                error = "session file v2: chunk 0 checksum mismatch";
                if (status) *status = st;
                return false;
            }
        }
        const size_t copy_len = static_cast<size_t>(std::min<uint64_t>(valid_len, header_meta_end));
        if (copy_len > 0) std::memcpy(meta_raw.get(), cb.get(), copy_len);
        meta_chunk_bufs[0] = std::move(cb);
    } else if (meta_chunks > 1) {
        const auto t_mw0 = std::chrono::steady_clock::now();
        const int req_mt = v2_options.io_threads > 0 ? v2_options.io_threads : session_spill_io_threads();
        const int m_threads = std::max(1, std::min<int>(req_mt, static_cast<int>(meta_chunks)));
        std::atomic<uint32_t> next_mc{0};
        std::atomic<bool> mfail{false};
        std::atomic<uint64_t> m_io_ns{0}, m_hash_ns{0};
        std::mutex m_mu;
        std::string m_err;
        SessionError m_kind = SessionError::invalid;
        auto mworker = [&]() {
            uint64_t local_io = 0, local_hash = 0;
            for (;;) {
                if (mfail.load(std::memory_order_acquire)) break;
                const uint32_t c = next_mc.fetch_add(1, std::memory_order_relaxed);
                if (c >= meta_chunks) break;
                Aligned2MBuf cb = alloc_aligned_2m(chunk_bytes);
                if (!cb) {
                    std::lock_guard<std::mutex> lk(m_mu);
                    if (!mfail.exchange(true)) { m_err = "session file v2: OOM"; m_kind = SessionError::memory; }
                    break;
                }
                const uint64_t c_off = static_cast<uint64_t>(c) * chunk_bytes;
                const size_t valid_len = static_cast<size_t>(std::min<uint64_t>(chunk_bytes, payload_bytes - c_off));
                const size_t aligned_len = static_cast<size_t>(std::min<uint64_t>(chunk_bytes, padded_payload - c_off));
                std::string rerr;
                SessionError rk = SessionError::io;
                const auto ti0 = std::chrono::steady_clock::now();
                const bool ok = pread_all_fd(fd.fd, cb.get(), aligned_len, kSessV2HeaderBytes + c_off, rerr, rk);
                local_io += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - ti0).count());
                if (!ok) {
                    std::lock_guard<std::mutex> lk(m_mu);
                    if (!mfail.exchange(true)) { m_err = rerr; m_kind = rk; }
                    break;
                }
                const auto th0 = std::chrono::steady_clock::now();
                const uint64_t ch = session_hash64(cb.get(), valid_len, 0);
                local_hash += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - th0).count());
                if (ch != chunk_hashes[c]) {
                    std::lock_guard<std::mutex> lk(m_mu);
                    if (!mfail.exchange(true)) {
                        m_err = "session file v2: chunk " + std::to_string(c) + " checksum mismatch";
                        m_kind = SessionError::invalid;
                    }
                    break;
                }
                const size_t copy_len = static_cast<size_t>(std::min<uint64_t>(valid_len, header_meta_end - c_off));
                if (copy_len > 0) std::memcpy(meta_raw.get() + c_off, cb.get(), copy_len);
                meta_chunk_bufs[c] = std::move(cb);
            }
            m_io_ns.fetch_add(local_io, std::memory_order_relaxed);
            m_hash_ns.fetch_add(local_hash, std::memory_order_relaxed);
        };
        std::vector<std::thread> mths;
        mths.reserve(static_cast<size_t>(m_threads));
        for (int t = 0; t < m_threads; ++t) mths.emplace_back(mworker);
        for (auto& th : mths) th.join();
        const uint64_t mw_wall = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_mw0).count());
        const uint64_t mw_sum = m_io_ns.load(std::memory_order_relaxed) + m_hash_ns.load(std::memory_order_relaxed);
        if (mw_sum > 0) {
            io_ns_acc += static_cast<uint64_t>(
                static_cast<double>(mw_wall) * static_cast<double>(m_io_ns.load(std::memory_order_relaxed)) / static_cast<double>(mw_sum));
            hash_ns_acc += static_cast<uint64_t>(
                static_cast<double>(mw_wall) * static_cast<double>(m_hash_ns.load(std::memory_order_relaxed)) / static_cast<double>(mw_sum));
        }
        if (mfail.load(std::memory_order_acquire)) {
            st.error = m_kind;
            error = m_err;
            if (status) *status = st;
            return false;
        }
    }

    std::vector<int32_t> top_ids;
    {
        BufReader trd{meta_raw.get(), static_cast<size_t>(tok_bytes), 0, error};
        if (!trd.i32s(top_ids, limits.max_tokens) || trd.pos != tok_bytes) {
            if (error.empty()) error = "session file v2: invalid TokenIds section";
            if (status) *status = st;
            return false;
        }
        if (top_ids.size() != seq_len || session_tokens_sha256(top_ids) != tok_sha) {
            error = "session file v2: token_ids SHA-256 mismatch";
            if (status) *status = st;
            return false;
        }
    }

    std::vector<StageMetaDesc> stage_descs;
    {
        BufReader mrd{meta_raw.get() + meta_off, static_cast<size_t>(meta_bytes), 0, error};
        if (!parse_stage_meta(mrd, stage_descs, limits, error) || mrd.pos != meta_bytes) {
            if (error.empty()) error = "session file v2: invalid StageMeta section";
            if (status) *status = st;
            return false;
        }
    }

    const auto t_alloc0 = std::chrono::steady_clock::now();
    // Pre-allocate SavedConversation + stage_images and build writable MutSpan table.
    SavedConversation parsed;
    parsed.stage_images.resize(stage_descs.size() - 1);
    std::vector<MutSpan> spans;
    spans.reserve(stage_descs.size() * 128);
    uint64_t span_off = header_meta_end;

    struct StageMatTarget {
        std::vector<uint16_t> live;
        std::vector<std::vector<uint16_t>> cps;
    };
    std::vector<StageMatTarget> read_dead_fp16(stage_descs.size());

    auto alloc_cp = [&](const StageMetaDesc::CpMeta& m, ConversationCheckpoint& cp) {
        cp.ids = m.ids;
        cp.imgs = m.imgs;
        cp.used = m.used;
        cp.pinned = m.pinned;
        resize_with_hugepage_hint(cp.ple, static_cast<size_t>(m.ple_sz));
        resize_with_hugepage_hint(cp.tails, static_cast<size_t>(m.tails_sz));
        resize_with_hugepage_hint(cp.dead, static_cast<size_t>(m.dead_sz));
        resize_with_hugepage_hint(cp.block_pos, static_cast<size_t>(m.block_pos_sz));
        resize_with_hugepage_hint(cp.gdn, static_cast<size_t>(m.gdn_sz));
    };

    auto alloc_stage = [&](size_t s) {
        const auto& sd = stage_descs[s];
        SavedConversation& stg = (s == 0) ? parsed : parsed.stage_images[s - 1];
        stg.geometry = sd.geometry;
        stg.layer_lo = sd.layer_lo;
        stg.layer_hi = sd.layer_hi;
        stg.cvec = sd.cvec;

        alloc_cp(sd.live, stg.live);
        stg.checkpoints.resize(sd.checkpoints.size());
        for (size_t ci = 0; ci < sd.checkpoints.size(); ++ci) alloc_cp(sd.checkpoints[ci], stg.checkpoints[ci]);

        stg.kv.resize(sd.kv.size());
        for (size_t l = 0; l < sd.kv.size(); ++l) {
            const auto& km = sd.kv[l];
            auto& k = stg.kv[l];
            k.format = static_cast<int>(km.format);
            k.cells = km.cells; k.heads = km.heads; k.head_dim = km.head_dim;
            k.page_size = km.page_size; k.pooled_rows = km.pooled_rows; k.idx_dim = km.idx_dim;
            k.k.resize_for_overwrite(static_cast<size_t>(km.sizes[0]));
            k.v.resize_for_overwrite(static_cast<size_t>(km.sizes[1]));
            k.k_scale.resize_for_overwrite(static_cast<size_t>(km.sizes[2]));
            k.v_scale.resize_for_overwrite(static_cast<size_t>(km.sizes[3]));
            k.pooled.resize_for_overwrite(static_cast<size_t>(km.sizes[4]));
        }

        auto& mat = read_dead_fp16[s];
        resize_with_hugepage_hint(mat.live, static_cast<size_t>(sd.live.dead_fp16_elems));
        mat.cps.resize(sd.checkpoints.size());
        for (size_t ci = 0; ci < sd.checkpoints.size(); ++ci) {
            resize_with_hugepage_hint(mat.cps[ci], static_cast<size_t>(sd.checkpoints[ci].dead_fp16_elems));
        }
    };
    if (stage_descs.size() > 1 && size >= (uint64_t(16) << 20)) {
        std::vector<std::thread> aths;
        aths.reserve(stage_descs.size());
        for (size_t s = 0; s < stage_descs.size(); ++s) {
            aths.emplace_back([&, s]() { alloc_stage(s); });
        }
        for (auto& th : aths) th.join();
    } else {
        for (size_t s = 0; s < stage_descs.size(); ++s) alloc_stage(s);
    }

    for (size_t s = 0; s < stage_descs.size(); ++s) {
        SavedConversation& stg = (s == 0) ? parsed : parsed.stage_images[s - 1];
        auto& mat = read_dead_fp16[s];

        auto add_tail = [&](ConversationCheckpoint& cp) {
            add_mut_span(spans, span_off, cp.ple.data(), cp.ple.size());
            add_mut_span(spans, span_off, cp.tails.data(), cp.tails.size());
            add_mut_span(spans, span_off, cp.dead.data(), cp.dead.size());
            add_mut_span(spans, span_off, cp.block_pos.data(), cp.block_pos.size());
        };
        add_tail(stg.live);
        for (auto& cp : stg.checkpoints) add_tail(cp);

        add_mut_span(spans, span_off, stg.live.gdn.data(), stg.live.gdn.size());
        for (auto& cp : stg.checkpoints) add_mut_span(spans, span_off, cp.gdn.data(), cp.gdn.size());

        add_mut_span(spans, span_off, mat.live.data(), mat.live.size() * sizeof(uint16_t));
        for (size_t ci = 0; ci < stg.checkpoints.size(); ++ci) {
            add_mut_span(spans, span_off, mat.cps[ci].data(), mat.cps[ci].size() * sizeof(uint16_t));
        }
        for (size_t l = 0; l < stg.kv.size(); ++l) {
            if (!is_draft_kv_layer(stg, l)) add_mut_buf(spans, span_off, stg.kv[l].pooled);
        }

        for (size_t l = 0; l < stg.kv.size(); ++l) {
            if (is_draft_kv_layer(stg, l)) continue;
            add_mut_buf(spans, span_off, stg.kv[l].k);
            add_mut_buf(spans, span_off, stg.kv[l].v);
            add_mut_buf(spans, span_off, stg.kv[l].k_scale);
            add_mut_buf(spans, span_off, stg.kv[l].v_scale);
        }

        for (size_t l = 0; l < stg.kv.size(); ++l) {
            if (!is_draft_kv_layer(stg, l)) continue;
            add_mut_buf(spans, span_off, stg.kv[l].k);
            add_mut_buf(spans, span_off, stg.kv[l].v);
            add_mut_buf(spans, span_off, stg.kv[l].k_scale);
            add_mut_buf(spans, span_off, stg.kv[l].v_scale);
            add_mut_buf(spans, span_off, stg.kv[l].pooled);
        }
    }
    alloc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_alloc0).count();

    if (span_off != payload_bytes) {
        error = "session file v2: span byte total (" + std::to_string(span_off) +
                ") mismatches payload (" + std::to_string(payload_bytes) + ")";
        if (status) *status = st;
        return false;
    }

    // Scatter any bulk bytes that landed inside the last metadata chunk.
    {
        const auto ts0 = std::chrono::steady_clock::now();
        for (uint32_t c = 0; c < meta_chunks; ++c) {
            const uint64_t c_off = static_cast<uint64_t>(c) * chunk_bytes;
            const size_t valid_len = static_cast<size_t>(std::min<uint64_t>(chunk_bytes, payload_bytes - c_off));
            if (c_off + valid_len > header_meta_end) {
                const size_t skip = c_off < header_meta_end ? static_cast<size_t>(header_meta_end - c_off) : 0;
                scatter_range(spans, c_off + skip, valid_len - skip, meta_chunk_bufs[c].get() + skip);
            }
        }
        scatter_ns_acc += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - ts0).count());
    }
    meta_chunk_bufs.clear();

    // Read remaining bulk chunks in parallel across T O_DIRECT threads.
    if (meta_chunks < chunk_count) {
        const auto t_bulk0 = std::chrono::steady_clock::now();
        const uint32_t rem = chunk_count - meta_chunks;
        const int req_t = v2_options.io_threads > 0 ? v2_options.io_threads : session_spill_io_threads();
        const int n_threads = std::max(1, std::min<int>(req_t, static_cast<int>(rem)));
        std::atomic<uint32_t> next_chunk{meta_chunks};
        std::atomic<bool> failed{false};
        std::atomic<uint64_t> w_io_ns{0}, w_hash_ns{0}, w_scatter_ns{0};
        std::mutex err_mu;
        std::string io_err;
        SessionError io_kind = SessionError::invalid;

        auto worker = [&]() {
            uint64_t local_io = 0, local_hash = 0, local_scatter = 0;
            Aligned2MBuf bounce = alloc_aligned_2m(chunk_bytes);
            if (!bounce) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!failed.exchange(true)) { io_err = "out of memory for 2 MiB bounce buffer"; io_kind = SessionError::memory; }
                return;
            }
            for (;;) {
                if ((v2_options.cancel && v2_options.cancel->load(std::memory_order_acquire)) ||
                    failed.load(std::memory_order_acquire)) break;
                const uint32_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (c >= chunk_count) break;
                const uint64_t c_off = static_cast<uint64_t>(c) * chunk_bytes;
                const size_t valid_len = c_off < payload_bytes
                    ? static_cast<size_t>(std::min<uint64_t>(chunk_bytes, payload_bytes - c_off)) : 0;
                const size_t aligned_len = static_cast<size_t>(std::min<uint64_t>(chunk_bytes, padded_payload - c_off));

                std::string rerr;
                SessionError rk = SessionError::io;
                const auto ti0 = std::chrono::steady_clock::now();
                const bool ok = pread_all_fd(fd.fd, bounce.get(), aligned_len, kSessV2HeaderBytes + c_off, rerr, rk);
                local_io += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - ti0).count());
                if (!ok) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!failed.exchange(true)) { io_err = rerr; io_kind = rk; }
                    break;
                }
                const auto th0 = std::chrono::steady_clock::now();
                const uint64_t ch = session_hash64(bounce.get(), valid_len, 0);
                local_hash += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - th0).count());
                if (ch != chunk_hashes[c]) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!failed.exchange(true)) {
                        io_err = "chunk " + std::to_string(c) + " checksum mismatch";
                        io_kind = SessionError::invalid;
                    }
                    break;
                }
                if (valid_len > 0) {
                    const auto ts0 = std::chrono::steady_clock::now();
                    scatter_range(spans, c_off, valid_len, bounce.get());
                    local_scatter += static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - ts0).count());
                }
            }
            w_io_ns.fetch_add(local_io, std::memory_order_relaxed);
            w_hash_ns.fetch_add(local_hash, std::memory_order_relaxed);
            w_scatter_ns.fetch_add(local_scatter, std::memory_order_relaxed);
        };
        if (n_threads == 1) {
            worker();
        } else {
            std::vector<std::thread> threads;
            threads.reserve(static_cast<size_t>(n_threads));
            for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker);
            for (auto& th : threads) th.join();
        }
        const uint64_t bulk_wall = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_bulk0).count());
        const uint64_t bio = w_io_ns.load(std::memory_order_relaxed);
        const uint64_t bhash = w_hash_ns.load(std::memory_order_relaxed);
        const uint64_t bscat = w_scatter_ns.load(std::memory_order_relaxed);
        const uint64_t bsum = bio + bhash + bscat;
        if (bsum > 0) {
            io_ns_acc += static_cast<uint64_t>(static_cast<double>(bulk_wall) * static_cast<double>(bio) / static_cast<double>(bsum));
            hash_ns_acc += static_cast<uint64_t>(static_cast<double>(bulk_wall) * static_cast<double>(bhash) / static_cast<double>(bsum));
            scatter_ns_acc += static_cast<uint64_t>(static_cast<double>(bulk_wall) * static_cast<double>(bscat) / static_cast<double>(bsum));
        }
        if (v2_options.cancel && v2_options.cancel->load(std::memory_order_acquire)) {
            st.error = SessionError::io;
            error = "session file v2: read cancelled";
            if (status) *status = st;
            return false;
        }
        if (failed.load(std::memory_order_acquire)) {
            st.error = io_kind;
            error = "session file v2: " + io_err;
            if (status) *status = st;
            return false;
        }
    }

    // Verify dead_fp16 parity against dead (fail closed on corruption) and attach to checkpoints.
    {
        std::atomic<bool> vfail{false};
        std::mutex vmu;
        std::string verr;
        auto verify_stage = [&](size_t s) {
            SavedConversation& stg = (s == 0) ? parsed : parsed.stage_images[s - 1];
            auto verify_dead = [&](ConversationCheckpoint& cp, std::vector<uint16_t>& df16) -> bool {
                if (df16.empty()) return true;
                std::vector<uint16_t> expected;
                session_materialize_dead_fp16(cp, expected);
                if (expected != df16) {
                    std::lock_guard<std::mutex> lk(vmu);
                    if (!vfail.exchange(true)) verr = "session file v2: dead_fp16 parity mismatch";
                    return false;
                }
                cp.dead_fp16 = std::move(df16);
                return true;
            };
            if (vfail.load(std::memory_order_acquire)) return;
            if (!verify_dead(stg.live, read_dead_fp16[s].live)) return;
            for (size_t ci = 0; ci < stg.checkpoints.size(); ++ci) {
                if (vfail.load(std::memory_order_acquire)) return;
                if (!verify_dead(stg.checkpoints[ci], read_dead_fp16[s].cps[ci])) return;
            }
        };
        if (stage_descs.size() > 1 && size >= (uint64_t(16) << 20)) {
            std::vector<std::thread> vths;
            vths.reserve(stage_descs.size());
            for (size_t s = 0; s < stage_descs.size(); ++s) {
                vths.emplace_back([&, s]() { verify_stage(s); });
            }
            for (auto& th : vths) th.join();
        } else {
            for (size_t s = 0; s < stage_descs.size(); ++s) {
                verify_stage(s);
                if (vfail.load(std::memory_order_acquire)) break;
            }
        }
        if (vfail.load(std::memory_order_acquire)) {
            error = verr;
            if (status) *status = st;
            return false;
        }
    }

    if (v2_options.touch_mtime) {
        (void) ::futimens(fd.fd, nullptr);
    }
    fd.reset();

    parsed.from_nvme = true;
    parsed.is_immutable_base = (flags & kSessV2FlagImmutableBase) != 0;
    const std::string key_hex = hex_encode(sess_key_b.data(), sess_key_b.size());
    bool any_sess_nonzero = false;
    for (uint8_t b : sess_key_b) if (b != 0) { any_sess_nonzero = true; break; }
    if (any_sess_nonzero) parsed.nvme_key = key_hex;
    bool any_base_nonzero = false;
    for (uint8_t b : base_key_b) if (b != 0) { any_base_nonzero = true; break; }
    if (any_base_nonzero) parsed.parent_base_key = hex_encode(base_key_b.data(), base_key_b.size());
    parsed.ensure_io_guard().nvme_clean_seq.store(parsed.live.ids.size(), std::memory_order_release);

    image = std::move(parsed);
    bytes = static_cast<size_t>(size);
    const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_read_start).count();
    const double io_ms = static_cast<double>(io_ns_acc) / 1e6;
    const double scatter_ms = static_cast<double>(scatter_ns_acc) / 1e6;
    const double hash_ms = static_cast<double>(hash_ns_acc) / 1e6;
    std::fprintf(stderr,
                 "session file v2 read: tokens=%zu bytes=%zu alloc_ms=%.1f io_ms=%.1f scatter_ms=%.1f total_ms=%.1f (hash_ms=%.1f)\n",
                 image.live.ids.size(), bytes, alloc_ms, io_ms, scatter_ms, total_ms, hash_ms);
    st.error = SessionError::none;
    if (status) *status = st;
    return true;
#endif
}

} // namespace strata::core
