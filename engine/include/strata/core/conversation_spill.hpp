#pragma once
// include/strata/core/conversation_spill.hpp - the SSD tier of the conversation cache (phase P2 of the admission design,
// RESULTS-ENG-1116.md): where a parked conversation is written when RAM refuses it, and how much may go there.
//
// Ownership: every engine process writes into a folder of its own, `<root>/<pid>-<16 hex nonce>`, and holds a lock on
// `<that folder>/.lock` for its whole life (POSIX flock on an open file; Windows: the file opened with no sharing).  At start a
// process removes the folders under `<root>` whose lock nobody holds - and nothing else: only folders named exactly that way,
// never a link, never a file of the root, never another process's live folder.  Two engines on one data folder therefore
// never delete or overwrite each other's files (#6034 wiped every .conv file of a shared folder at start), and a crashed
// engine's files go at the next start.  The files themselves are session files (conversation_file.hpp: a temporary name,
// then a rename; bounded reads), so an entry exists only once it is complete.
//
// Budget: min(32 GiB, 25% of the free space), never below the free-space floor; a write reserves its estimate first and
// the reservation counts until the write ends (temporary files included).

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#endif
#endif

namespace strata::core {

/// The SSD tier's size: min(32 GiB, 25% of `free_bytes`), and never more than what keeps `floor_bytes` free.
inline uint64_t spill_default_budget(uint64_t free_bytes, uint64_t floor_bytes) {
    if (free_bytes <= floor_bytes) return 0;
    uint64_t b = free_bytes / 4;
    if (b > (uint64_t(32) << 30)) b = uint64_t(32) << 30;
    if (b > free_bytes - floor_bytes) b = free_bytes - floor_bytes;
    return b;
}

/// What the tier holds and has promised: `used` (written entries) + `reserved` (writes in flight) never pass `cap`.
struct SpillBudget {
    uint64_t cap = 0, used = 0, reserved = 0;
    bool reserve(uint64_t n) {
        if (n > cap || used + reserved > cap - n) return false;
        reserved += n;
        return true;
    }
    /// A write ended: its reservation goes; `written` bytes stay (0 when it failed).  A file larger than its reservation is
    /// the caller's to remove when used would pass the cap (fits_after).
    void finish(uint64_t reserved_n, uint64_t written) {
        reserved -= reserved_n < reserved ? reserved_n : reserved;
        used += written;
    }
    bool over() const { return used + reserved > cap; }
    void drop(uint64_t n) { used -= n < used ? n : used; }
};

namespace spill_detail {
inline bool is_namespace_name(const std::string& n) {
    const size_t dash = n.find('-');
    if (dash == std::string::npos || dash == 0 || n.size() != dash + 17) return false;
    for (size_t i = 0; i < dash; ++i) if (n[i] < '0' || n[i] > '9') return false;
    for (size_t i = dash + 1; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
#if defined(_WIN32)
using LockHandle = HANDLE;
inline LockHandle no_lock() { return INVALID_HANDLE_VALUE; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    return CreateFileW(p.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
}
inline void unlock(LockHandle h) { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
inline unsigned long own_pid() { return (unsigned long) _getpid(); }
#else
using LockHandle = int;
inline LockHandle no_lock() { return -1; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) { ::close(fd); return -1; }
    return fd;
}
inline void unlock(LockHandle fd) { if (fd >= 0) ::close(fd); }
inline unsigned long own_pid() { return (unsigned long) ::getpid(); }
#endif
/// The calling thread gives way (the SSD tier's background writer, P2 step 2c): on Linux nice +10 and the lowest best-effort I/O
/// level (not the idle class, which a steady stream of expert reads could starve - and a starved writer would hold the serve loop
/// at its next push); on Windows a below-normal thread priority; elsewhere nothing.  Best effort: a refusal changes nothing.
inline void lower_thread_priority() {
#if defined(_WIN32)
    (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
    const long tid = ::syscall(SYS_gettid);
    (void) ::setpriority(PRIO_PROCESS, (id_t) tid, 10);
    constexpr int kWhoProcess = 1, kClassBestEffort = 2, kLowest = 7, kClassShift = 13;
    (void) ::syscall(SYS_ioprio_set, kWhoProcess, (int) tid, (kClassBestEffort << kClassShift) | kLowest);
#endif
}
}  // namespace spill_detail

/// Whether a conversation is worth writing to the SSD tier: reading it back (and writing it first) must cost less than reading its
/// prompt again.  A parked image has a fixed-size running state (about 236 MB on Qwen3.8-Flash-Next) whatever its length, so a short
/// conversation is cheaper to re-read than to round-trip through the disk, and a long one is not (l620, RTX PRO 5000: a 51-token
/// conversation re-read in about 220 ms against 120 ms written + 220 ms read back; an 8K one 1.6 s against about 0.5 s).  The speeds
/// are this engine's own, measured as it runs (moving averages; defaults until the first measurement: 2 tokens per ms - a mid-range
/// card's prompt speed - and 1 GB/s each way).  The prompt speed is learned only from passes of at least kMinTokens fresh tokens, so
/// a request's fixed costs do not make re-reading look slow.
struct SpillCost {
    static constexpr int64_t kMinTokens = 512;
    static constexpr double kAlpha = 0.3, kMargin = 1.25;
    double reread_tokens_per_ms = 2.0;
    double write_bytes_per_ms = 1.0e6, read_bytes_per_ms = 1.0e6;
    static void blend(double& avg, double sample) {
        if (sample > 0.0 && sample < 1e300) avg = avg * (1.0 - kAlpha) + sample * kAlpha;
    }
    void saw_prompt(int64_t tokens, double ms) { if (tokens >= kMinTokens && ms > 0.0) blend(reread_tokens_per_ms, (double) tokens / ms); }
    void saw_write(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(write_bytes_per_ms, (double) bytes / ms); }
    void saw_read(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(read_bytes_per_ms, (double) bytes / ms); }
    double reread_ms(int64_t tokens) const { return tokens > 0 ? (double) tokens / reread_tokens_per_ms : 0.0; }
    double round_trip_ms(uint64_t bytes) const { return (double) bytes / write_bytes_per_ms + (double) bytes / read_bytes_per_ms; }
    bool worth(int64_t tokens, uint64_t bytes) const { return reread_ms(tokens) > kMargin * round_trip_ms(bytes); }
};

/// This process's spill folder.  open() makes `<root>`, cleans the dead folders and takes its own; the destructor gives the
/// lock back and removes its own folder (an orderly end; after a crash the next start's clean_dead does it).
class SpillNamespace {
public:
    SpillNamespace() = default;
    SpillNamespace(const SpillNamespace&) = delete;
    SpillNamespace& operator=(const SpillNamespace&) = delete;
    ~SpillNamespace() { close(); }

    bool open(const std::filesystem::path& root, std::string& error, size_t* cleaned = nullptr) {
        close();
        std::error_code ec;
        std::filesystem::create_directories(root, ec);
        if (ec || !std::filesystem::is_directory(root, ec) || std::filesystem::is_symlink(root, ec)) {
            error = "spill folder " + root.string() + " cannot be used" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        const size_t n = clean_dead(root);
        if (cleaned) *cleaned = n;
        std::random_device rd;
        char name[64];
        std::snprintf(name, sizeof name, "%lu-%08x%08x", spill_detail::own_pid(), (unsigned) rd(), (unsigned) rd());
        const std::filesystem::path dir = root / name;
        if (!std::filesystem::create_directory(dir, ec) || ec) {
            error = "spill folder " + dir.string() + " cannot be made" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        lock_ = spill_detail::try_lock(dir / ".lock");
        if (lock_ == spill_detail::no_lock()) {
            std::filesystem::remove_all(dir, ec);
            error = "spill folder " + dir.string() + ": its lock cannot be taken";
            return false;
        }
        root_ = root;
        dir_ = dir;
        return true;
    }
    void close() {
        if (dir_.empty()) return;
        spill_detail::unlock(lock_);
        lock_ = spill_detail::no_lock();
        std::error_code ec;
        std::filesystem::remove_all(dir_, ec);
        dir_.clear();
    }
    bool is_open() const { return !dir_.empty(); }
    const std::filesystem::path& dir() const { return dir_; }
    /// the file of parked conversation `serial` (a session file; written to a temporary name first by session_file_write)
    std::filesystem::path file_for(uint64_t serial) const {
        return dir_ / ("conv-" + std::to_string(serial) + ".session");
    }

    /// Removes the folders under `root` that are named like a namespace, are real folders (not links) and whose lock can be
    /// taken - no process holds them.  Returns how many went.  Everything else under `root` is left alone.
    static size_t clean_dead(const std::filesystem::path& root) {
        size_t n = 0;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const std::filesystem::path p = it->path();
            std::error_code e2;
            if (it->is_symlink(e2) || !it->is_directory(e2) || !spill_detail::is_namespace_name(p.filename().string())) continue;
            const spill_detail::LockHandle h = spill_detail::try_lock(p / ".lock");
            if (h == spill_detail::no_lock()) continue;   // a live engine holds it (or it cannot be checked): kept
            spill_detail::unlock(h);
            std::filesystem::remove_all(p, e2);
            if (!e2) ++n;
        }
        return n;
    }

private:
    std::filesystem::path root_, dir_;
    spill_detail::LockHandle lock_ = spill_detail::no_lock();
};

/// The SSD tier's entries: parked conversations written as session files into this process's namespace, oldest first.
/// What stays in RAM per entry is only what matching needs: the token ids and picture keys of its live state and of each
/// checkpoint (no running state, no K/V).  put() deletes the oldest entries when the budget needs the room, and never
/// leaves a partial file behind; take() reads an entry back under the caller's read limits and removes it either way (a
/// file that does not read back is not tried again).
/// Thread-safe (P2 step 2c: a background writer puts while the serve loop matches and takes): the entry list and the budget are
/// under one lock, a file is written and read outside it, and an entry is reached by its serial (an index can shift when the
/// writer drops the oldest).  An entry is listed only once its file is complete.
class ConversationSpill {
public:
    struct Entry {
        uint64_t serial = 0;
        std::filesystem::path file;
        uint64_t bytes = 0;
        bool cvec = false;
        ConversationCheckpoint live;                     // ids and images only
        std::vector<ConversationCheckpoint> checkpoints;   // ids and images only
    };

    bool open(const std::filesystem::path& root, uint64_t cap, std::string& error, size_t* cleaned = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        budget_ = SpillBudget{cap, 0, 0};
        return ns_.open(root, error, cleaned);
    }
    bool enabled() const { std::lock_guard<std::mutex> lk(mu_); return enabled_locked(); }
    size_t size() const { std::lock_guard<std::mutex> lk(mu_); return entries_.size(); }
    uint64_t bytes() const { std::lock_guard<std::mutex> lk(mu_); return budget_.used; }
    SpillBudget budget() const { std::lock_guard<std::mutex> lk(mu_); return budget_; }
    Entry entry(size_t i) const { std::lock_guard<std::mutex> lk(mu_); return entries_.at(i); }
    /// the entry `serial` (a copy), if it is still listed
    std::optional<Entry> find(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        return i == SIZE_MAX ? std::nullopt : std::optional<Entry>(entries_[i]);
    }
    std::filesystem::path dir() const { std::lock_guard<std::mutex> lk(mu_); return ns_.dir(); }

    /// Writes `image` as an entry (its serial in `*serial_out`).  False (with `error`) when the tier is off, the image is larger
    /// than the whole tier, or the write failed; nothing of this call is then left on the disk.  The file is written outside the
    /// lock, under a budget reserved for it.
    bool put(const SavedConversation& image, const SessionFileIdentity& id, std::string& error, uint64_t* serial_out = nullptr) {
        const uint64_t need = (uint64_t) image.bytes() + (uint64_t(1) << 20);   // the payload and the file's own tables
        uint64_t serial = 0;
        std::filesystem::path f;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
            if (need > budget_.cap) { error = "larger than the whole SSD tier"; return false; }
            while (!budget_.reserve(need)) {
                if (entries_.empty()) { error = "no room in the SSD tier"; return false; }
                drop_locked(0);
            }
            serial = next_serial_++;
            f = ns_.file_for(serial);
        }
        size_t written = 0;
        const bool ok = session_file_write(f.string(), image, id, written, error);
        if (!ok) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
        }
        Entry e;
        if (ok) {
            e.serial = serial; e.file = f; e.bytes = written; e.cvec = image.cvec;
            e.live = stub(image.live);
            for (const auto& c : image.checkpoints) e.checkpoints.push_back(stub(c));
        }
        std::lock_guard<std::mutex> lk(mu_);
        budget_.finish(need, ok ? written : 0);
        if (!ok) return false;
        entries_.push_back(std::move(e));
        while (budget_.over() && entries_.size() > 1) drop_locked(0);   // (a file larger than its estimate)
        if (serial_out) *serial_out = serial;
        return true;
    }

    /// The entry and the prefix it gives `prompt`, by the RAM cache's rule (ConversationCache::best): its live state or a
    /// checkpoint, same pictures, same steering; ties prefer the newest.  Reach it by `serial` (find / take_serial).
    template <class Token>
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) const {
        std::lock_guard<std::mutex> lk(mu_);
        ConversationCache::Match m;
        for (size_t i = entries_.size(); i-- > 0;) {
            const Entry& e = entries_[i];
            if (e.cvec != cvec) continue;
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > m.tokens) m = {i, n, live, e.serial};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return m;
    }

    /// Reads entry `serial` back into `out` (bounded by `limits`, the identity checked) and removes the entry.  False: `out` is
    /// unchanged and the entry is gone (or was not there).  The file is read outside the lock: the entry leaves the list first.
    bool take_serial(uint64_t serial, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out,
                     std::string& error) {
        std::filesystem::path f;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such SSD entry"; return false; }
            f = entries_[i].file;
            budget_.drop(entries_[i].bytes);
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
        }
        SavedConversation image;
        size_t read = 0;
        const bool ok = session_file_read(f.string(), id, image, read, error, limits);
        std::error_code ec;
        std::filesystem::remove(f, ec);
        if (ok) out = std::move(image);
        return ok;
    }
    bool take(size_t i, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out, std::string& error) {
        uint64_t serial = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (i >= entries_.size()) { error = "no such SSD entry"; return false; }
            serial = entries_[i].serial;
        }
        return take_serial(serial, id, limits, out, error);
    }

    void drop(size_t i) { std::lock_guard<std::mutex> lk(mu_); drop_locked(i); }
    /// Drops entry `serial` and its file; false when it was not listed.
    bool drop_serial(uint64_t serial) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == SIZE_MAX) return false;
        drop_locked(i);
        return true;
    }
    /// Drops every entry and keeps the tier open (#879: after non-finite logits no parked conversation is kept).  Returns how many.
    size_t clear() {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t n = entries_.size();
        while (!entries_.empty()) drop_locked(entries_.size() - 1);
        return n;
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        while (!entries_.empty()) drop_locked(entries_.size() - 1);
        ns_.close();
    }

private:
    bool enabled_locked() const { return ns_.is_open() && budget_.cap > 0; }
    size_t index_locked(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].serial == serial) return i;
        return SIZE_MAX;
    }
    void drop_locked(size_t i) {
        std::error_code ec;
        std::filesystem::remove(entries_.at(i).file, ec);
        budget_.drop(entries_[i].bytes);
        entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
    }
    static ConversationCheckpoint stub(const ConversationCheckpoint& c) {
        ConversationCheckpoint s;
        s.ids = c.ids;
        s.imgs = c.imgs;
        return s;
    }
    mutable std::mutex mu_;
    SpillNamespace ns_;
    SpillBudget budget_;
    std::vector<Entry> entries_;
    uint64_t next_serial_ = 1;
};

/// The best prefix a parked image gives `prompt`, by the RAM cache's rule (its live state or a checkpoint, same pictures, same
/// steering): for the images the background writer still holds in RAM.  {tokens, live}; tokens 0 = none.
template <class Token>
std::pair<int64_t, bool> conversation_image_prefix(const SavedConversation& s, const std::vector<Token>& prompt,
                                                   const std::vector<ConversationImageKey>& images, bool cvec) {
    std::pair<int64_t, bool> m{0, false};
    if (s.cvec != cvec) return m;
    const int64_t l = conversation_prefix(s.live, prompt, images);
    if (l > m.first) m = {l, true};
    for (const auto& c : s.checkpoints) {
        const int64_t n = conversation_prefix(c, prompt, images);
        if (n > m.first) m = {n, false};
    }
    return m;
}

/// P2 step 2c: writes parked conversations to the SSD tier on its own thread, so a request's park does not wait for the disk.
/// At most one image is written at a time and one waits behind it (push() blocks past that): what the writer holds in RAM is at
/// most two images over the RAM tier's budget, and the physical-RAM gate sees it (it is still allocated).  A written image is not
/// freed on the writer thread: it is handed back (take_done) to be freed - or reused, it is still in RAM - on the caller's
/// thread, the one that owns the cache's allocators.  `write` runs on the writer thread and returns the SSD serial (0: failed).
template <class Item>
class BackgroundWriter {
public:
    struct Done {
        Item item;
        uint64_t serial = 0;   // its SSD entry; 0: the write failed (the image is all there is)
    };
    /// `on_start`: runs first on the writer thread (the serve loop lowers its priority there: spill_detail::lower_thread_priority)
    explicit BackgroundWriter(std::function<uint64_t(const Item&)> write, std::function<void()> on_start = {})
        : write_(std::move(write)), on_start_(std::move(on_start)), th_([this] { if (on_start_) on_start_(); run(); }) {}
    BackgroundWriter(const BackgroundWriter&) = delete;
    BackgroundWriter& operator=(const BackgroundWriter&) = delete;
    /// what is queued is not written (the namespace goes with the process); a write in flight finishes first
    ~BackgroundWriter() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            queue_.clear();
        }
        cv_.notify_all();
        th_.join();
    }
    void push(Item&& it) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return queue_.empty() || stop_; });
        if (stop_) return;
        queue_.push_back(std::move(it));
        cv_.notify_all();
    }
    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return (queue_.empty() && !busy_) || stop_; });
    }
    bool idle() const { std::lock_guard<std::mutex> lk(mu_); return queue_.empty() && !busy_; }
    /// the written ones, to free or reuse on this thread
    std::vector<Done> take_done() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Done> out;
        out.swap(done_);
        return out;
    }
    /// the queued ones (not the one in flight) back, unwritten - #879 clears them with the cache
    std::vector<Item> take_queued() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Item> out;
        for (auto& q : queue_) out.push_back(std::move(q));
        queue_.clear();
        cv_.notify_all();
        return out;
    }
    /// f(const Item&) over every image not yet handed back - queued, in flight, written - under the lock (the writer only
    /// reads an image in flight, so reading it here as well is safe)
    template <class F>
    void for_each_held(F f) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& q : queue_) f(q);
        if (inflight_) f(*inflight_);
        for (const auto& d : done_) f(d.item);
    }

private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            inflight_.emplace(std::move(queue_.front()));
            queue_.pop_front();
            busy_ = true;
            cv_.notify_all();   // (a push waiting for room)
            lk.unlock();
            uint64_t serial = 0;
            try { serial = write_(*inflight_); } catch (...) { serial = 0; }
            lk.lock();
            done_.push_back(Done{std::move(*inflight_), serial});
            inflight_.reset();
            busy_ = false;
            cv_.notify_all();
        }
    }
    std::function<uint64_t(const Item&)> write_;
    std::function<void()> on_start_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> queue_;
    std::optional<Item> inflight_;
    std::vector<Done> done_;
    bool busy_ = false, stop_ = false;
    std::thread th_;   // (last: it starts once the rest exists)
};

// ============================================================================
// Persistent NVMe v2 Store & QoS-Scheduled Async Writer/Hydrator
// (Enabled only when STRATA_NVME_PERSIST=1)
// ============================================================================

class NvmePersistStore {
public:
    static bool is_hex64(const std::string& s) {
        if (s.size() != 64) return false;
        for (unsigned char c : s) {
            if (!std::isxdigit(c)) return false;
        }
        return true;
    }

    static std::string normalize_key(const std::string& raw) {
        if (raw.empty()) return {};
        if (raw.find('/') != std::string::npos || raw.find('\\') != std::string::npos ||
            raw.find("..") != std::string::npos) {
            return {};
        }
        std::string s = raw;
        if (s.rfind("b_", 0) == 0 && s.size() == 66) s = s.substr(2);
        else if (s.rfind("base_", 0) == 0 && s.size() == 69) s = s.substr(5);
        if (is_hex64(s)) {
            for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            return s;
        }
        return session_sha256_hex(raw.data(), raw.size());
    }

    bool open(const std::filesystem::path& root, std::string& error, size_t* cleaned_tmp = nullptr) {
        if (cleaned_tmp) *cleaned_tmp = 0;
        if (root.empty()) { error = "empty NVMe persist directory"; return false; }
        std::error_code ec;
        std::filesystem::create_directories(root / "sessions", ec);
        if (ec) { error = "cannot create sessions dir: " + ec.message(); return false; }
        std::filesystem::create_directories(root / "bases", ec);
        if (ec) { error = "cannot create bases dir: " + ec.message(); return false; }
        std::filesystem::create_directories(root / "tmp", ec);
        if (ec) { error = "cannot create tmp dir: " + ec.message(); return false; }

        // Sweep ONLY tmp/*.tmp orphans on startup; NEVER touch sessions/ or bases/.
        size_t swept = 0;
        for (std::filesystem::directory_iterator it(root / "tmp", ec), end; !ec && it != end; it.increment(ec)) {
            if (it->is_regular_file(ec) && it->path().extension() == ".tmp") {
                std::error_code rec;
                if (std::filesystem::remove(it->path(), rec)) ++swept;
            }
        }
        if (cleaned_tmp) *cleaned_tmp = swept;
        root_ = root;
        open_ = true;
        return true;
    }

    // Close does NOT delete sessions/ or bases/ (cross-restart persistence).
    void close() { open_ = false; }
    bool is_open() const { return open_; }
    const std::filesystem::path& root() const { return root_; }
    std::filesystem::path tmp_dir() const { return root_ / "tmp"; }
    std::filesystem::path sessions_dir() const { return root_ / "sessions"; }
    std::filesystem::path bases_dir() const { return root_ / "bases"; }

    std::filesystem::path session_shard_dir(const std::string& norm_key) const {
        return root_ / "sessions" / norm_key.substr(0, 2);
    }
    std::filesystem::path session_path(const std::string& raw_key) const {
        const std::string k = normalize_key(raw_key);
        if (k.empty()) return {};
        return session_shard_dir(k) / (k + ".strsess");
    }
    std::filesystem::path session_shard_lock(const std::string& raw_key) const {
        const std::string k = normalize_key(raw_key);
        if (k.empty()) return {};
        return session_shard_dir(k) / ".shard.lock";
    }
    std::filesystem::path base_path(const std::string& raw_key) const {
        const std::string k = normalize_key(raw_key);
        if (k.empty()) return {};
        return bases_dir() / ("b_" + k + ".strsess");
    }
    std::filesystem::path base_shard_lock() const { return bases_dir() / ".shard.lock"; }

    bool ensure_session_shard(const std::string& raw_key, std::string& error) const {
        const std::string k = normalize_key(raw_key);
        if (k.empty()) { error = "invalid session key"; return false; }
        std::error_code ec;
        std::filesystem::create_directories(session_shard_dir(k), ec);
        if (ec) { error = ec.message(); return false; }
        return true;
    }

    bool file_exists(const std::filesystem::path& p, uint64_t* size_out = nullptr) const {
        if (p.empty()) return false;
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec)) return false;
        if (size_out) *size_out = static_cast<uint64_t>(std::filesystem::file_size(p, ec));
        return !ec;
    }

private:
    std::filesystem::path root_;
    bool open_ = false;
};

enum class HydratePollState { Pending, Ready, Failed, NotFound };

class NvmeIoManager {
public:
    NvmeIoManager() = default;
    ~NvmeIoManager() { shutdown(); }
    NvmeIoManager(const NvmeIoManager&) = delete;
    NvmeIoManager& operator=(const NvmeIoManager&) = delete;

    bool start(const std::filesystem::path& root, const SessionFileIdentity& id,
               std::array<int64_t, 4> layer_split, uint64_t min_free_bytes,
               std::string& error, size_t* cleaned_tmp = nullptr) {
        shutdown();
        if (!store_.open(root, error, cleaned_tmp)) return false;
        id_ = id;
        layer_split_ = layer_split;
        min_free_bytes_ = min_free_bytes;
        stop_.store(false, std::memory_order_release);
        cancel_writes_.store(false, std::memory_order_release);
        bypass_preempt_.store(false, std::memory_order_release);
        shutdown_bypass_.store(false, std::memory_order_release);
        gpu_busy_.store(false, std::memory_order_release);
        active_readers_.store(0, std::memory_order_release);
        hydrates_in_flight_.store(0, std::memory_order_release);
        foreground_busy_.store(0, std::memory_order_release);
        queued_write_bytes_.store(0, std::memory_order_release);
        if (const char* qmax = std::getenv("STRATA_NVME_WRITE_QUEUE_MAX_MIB"); qmax != nullptr && qmax[0] != '\0') {
            const long long mb = std::atoll(qmax);
            write_queue_max_bytes_ = mb > 0 ? (static_cast<uint64_t>(mb) << 20) : (uint64_t(4096) << 20);
        } else {
            write_queue_max_bytes_ = uint64_t(4096) << 20;
        }
        write_thread_ = std::thread([this] {
            spill_detail::lower_thread_priority();
            write_loop();
        });
        hydrate_thread_ = std::thread([this] { hydrate_loop(); });
        started_ = true;
        return true;
    }

    void update_identity(const SessionFileIdentity& id) {
        std::lock_guard<std::mutex> lk(mu_);
        id_ = id;
    }

    bool active() const { return started_ && store_.is_open(); }
    const NvmePersistStore& store() const { return store_; }
    std::atomic<int>& active_readers() { return active_readers_; }
    int hydrates_in_flight() const { return hydrates_in_flight_.load(std::memory_order_acquire); }
    bool write_busy() const {
        std::lock_guard<std::mutex> lk(mu_);
        return write_busy_ || !write_queue_.empty();
    }

    struct Telemetry {
        uint64_t evict_spills = 0;
        uint64_t idle_flushes = 0;
        uint64_t shutdown_flushes = 0;
        uint64_t hydrates_total = 0;
        uint64_t hydrate_skips = 0;
        uint64_t queued_write_bytes = 0;
    };
    Telemetry telemetry() const {
        return Telemetry{
            evict_spills_.load(std::memory_order_relaxed),
            idle_flushes_.load(std::memory_order_relaxed),
            shutdown_flushes_.load(std::memory_order_relaxed),
            hydrates_total_.load(std::memory_order_relaxed),
            hydrate_skips_.load(std::memory_order_relaxed),
            queued_write_bytes_.load(std::memory_order_relaxed),
        };
    }
    void note_evict_spill() { evict_spills_.fetch_add(1, std::memory_order_relaxed); }
    void note_idle_flush() { idle_flushes_.fetch_add(1, std::memory_order_relaxed); }
    void note_shutdown_flush() { shutdown_flushes_.fetch_add(1, std::memory_order_relaxed); }

    void set_gpu_busy(bool busy) {
        const bool prev = gpu_busy_.exchange(busy, std::memory_order_acq_rel);
        if (prev != busy) refresh_foreground_busy();
    }
    void set_shutdown_bypass(bool on) {
        shutdown_bypass_.store(on, std::memory_order_release);
        refresh_bypass_preempt();
        if (on) cv_pause_.notify_all();
    }
    void refresh_foreground_busy() {
        const int fg = (gpu_busy_.load(std::memory_order_acquire) ? 1 : 0) +
                       active_readers_.load(std::memory_order_acquire);
        const int prev = foreground_busy_.exchange(fg, std::memory_order_acq_rel);
        if (fg == 0 && prev > 0) cv_pause_.notify_all();
    }
    void refresh_bypass_preempt() {
        const bool bp = shutdown_bypass_.load(std::memory_order_acquire) ||
                        queued_write_bytes_.load(std::memory_order_acquire) >= write_queue_max_bytes_;
        bypass_preempt_.store(bp, std::memory_order_release);
        if (bp) cv_pause_.notify_all();
    }

    uint64_t committed_seq(const std::string& raw_key) const {
        const std::string k = NvmePersistStore::normalize_key(raw_key);
        std::lock_guard<std::mutex> lk(mu_);
        auto it = committed_seq_.find(k);
        return it == committed_seq_.end() ? 0 : it->second;
    }

    std::shared_ptr<SavedConversation> find_in_flight(const std::string& raw_key) const {
        const std::string k = NvmePersistStore::normalize_key(raw_key);
        if (k.empty()) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = in_flight_writes_.find(k);
        return it == in_flight_writes_.end() ? nullptr : it->second;
    }

    void flush_dirty_dirs() {
        std::vector<std::string> dirs;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (dirty_dirs_.empty()) return;
            dirs.assign(dirty_dirs_.begin(), dirty_dirs_.end());
            dirty_dirs_.clear();
        }
        std::string ferr;
        for (const auto& d : dirs) (void) session_fsync_dir(d, ferr);
    }

    // Queue coalesced async write-behind (session or immutable base).
    bool enqueue_write(std::shared_ptr<SavedConversation> img, const std::string& raw_key,
                       bool is_base = false, const std::string& parent_base_key = {}) {
        if (!active() || !img || cancel_writes_.load(std::memory_order_acquire)) return false;
        const std::string k = NvmePersistStore::normalize_key(raw_key);
        if (k.empty()) return false;
        const uint64_t seq = img->live.ids.size();
        const uint64_t img_bytes = img->bytes();
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_.load(std::memory_order_acquire)) return false;
        if (is_base && store_.file_exists(store_.base_path(k))) {
            return true; // write-once immutable base already persisted
        }
        if (!is_base) {
            auto it = committed_seq_.find(k);
            if (it != committed_seq_.end() && it->second >= seq) return true;
        }
        if (!is_base) {
            auto ifit = in_flight_writes_.find(k);
            if (ifit == in_flight_writes_.end() || !ifit->second || ifit->second->live.ids.size() <= seq) {
                in_flight_writes_[k] = img;
            }
        }
        for (auto& q : write_queue_) {
            if (q.key == k && q.is_base == is_base) {
                if (q.image->live.ids.size() <= seq) {
                    const uint64_t cur = queued_write_bytes_.load(std::memory_order_acquire);
                    const uint64_t base_cur = cur >= q.bytes ? cur - q.bytes : 0;
                    queued_write_bytes_.store(base_cur + img_bytes, std::memory_order_release);
                    q.image = std::move(img);
                    q.parent_base_key = parent_base_key;
                    q.bytes = img_bytes;
                    refresh_bypass_preempt();
                }
                return true;
            }
        }
        queued_write_bytes_.fetch_add(img_bytes, std::memory_order_acq_rel);
        write_queue_.push_back(WriteJob{std::move(img), k, parent_base_key, is_base, img_bytes});
        refresh_bypass_preempt();
        cv_write_.notify_one();
        return true;
    }

    // Non-blocking pre-hydrate start. Returns: "MISS" or "QUEUED <req_id>".
    std::string start_hydrate(const std::string& req_id, const std::string& raw_key,
                              const std::string& raw_base_key, int64_t expect_seq,
                              const std::string& expect_sha, const SessionReadLimits& limits,
                              bool is_base_clone, int64_t prompt_len = -1,
                              uint64_t expect_prefix_hash64 = 0, uint64_t expect_hash64 = 0) {
        if (!active() || req_id.empty()) return "MISS";
        const std::string k = NvmePersistStore::normalize_key(raw_key);
        const std::string bk = NvmePersistStore::normalize_key(raw_base_key);
        if (k.empty() && bk.empty()) return "MISS";

        std::filesystem::path target;
        uint64_t fbytes = 0;
        bool using_base = false;
        if (is_base_clone) {
            if (bk.empty()) return "MISS";
            target = store_.base_path(bk);
            if (!store_.file_exists(target, &fbytes)) return "MISS";
            using_base = true;
        } else {
            if (!k.empty()) {
                target = store_.session_path(k);
                if (!store_.file_exists(target, &fbytes)) target.clear();
            }
            if (target.empty() && !bk.empty()) {
                target = store_.base_path(bk);
                if (store_.file_exists(target, &fbytes)) using_base = true;
                else target.clear();
            }
            if (target.empty()) return "MISS";
        }

        // Fast fail-closed 12 KiB header check before allocating SegmentPool slabs or queueing I/O.
        if (prompt_len >= 0 || expect_seq >= 0 || expect_prefix_hash64 != 0 || expect_hash64 != 0) {
            SessionV2HeaderInfo hinfo;
            std::string perr;
            if (!session_file_probe_v2(target.string(), hinfo, perr)) {
                hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                return "MISS";
            }
            if (prompt_len >= 0 && static_cast<int64_t>(hinfo.seq_len) > prompt_len) {
                hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                return "MISS";
            }
            if (expect_seq >= 0 && static_cast<int64_t>(hinfo.seq_len) != expect_seq) {
                hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                return "MISS";
            }
            if (expect_prefix_hash64 != 0 && hinfo.prefix64_hash64 != 0 &&
                hinfo.prefix64_hash64 != expect_prefix_hash64) {
                hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                return "MISS";
            }
            if (expect_hash64 != 0 && hinfo.token_hash64 != 0 &&
                hinfo.token_hash64 != expect_hash64) {
                hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                return "MISS";
            }
        }

        auto task = std::make_shared<HydrateTask>();
        task->req_id = req_id;
        task->session_key = k;
        task->parent_base_key = bk;
        task->path = target;
        task->file_bytes = fbytes;
        task->is_base_clone = is_base_clone || using_base;
        task->expect_seq = expect_seq;
        task->prompt_len = prompt_len;
        task->expect_prefix_hash64 = expect_prefix_hash64;
        task->expect_hash64 = expect_hash64;
        task->expect_sha = expect_sha;
        task->limits = limits;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_.load(std::memory_order_acquire)) return "MISS";
            tasks_[req_id] = task;
            hydrates_in_flight_.fetch_add(1, std::memory_order_acq_rel);
            hydrates_total_.fetch_add(1, std::memory_order_relaxed);
            hydrate_queue_.push_back(task);
            std::stable_sort(hydrate_queue_.begin(), hydrate_queue_.end(),
                             [](const std::shared_ptr<HydrateTask>& a, const std::shared_ptr<HydrateTask>& b) {
                                 return a->file_bytes < b->file_bytes;
                             });
        }
        cv_hydrate_.notify_one();
        return "QUEUED " + req_id;
    }

    HydratePollState poll_hydrate(const std::string& req_id, std::shared_ptr<SavedConversation>& out_conv,
                                  size_t& out_tokens, std::string& out_err) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = tasks_.find(req_id);
        if (it == tasks_.end()) return HydratePollState::NotFound;
        auto task = it->second;
        if (task->state == HydratePollState::Pending) return HydratePollState::Pending;
        const HydratePollState st = task->state;
        out_conv = std::move(task->result);
        out_tokens = out_conv ? out_conv->live.ids.size() : 0;
        out_err = task->error;
        tasks_.erase(it);
        return st;
    }

    void wait_writes_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_write_.wait(lk, [&] { return (write_queue_.empty() && !write_busy_) || stop_.load(); });
    }

    bool wait_writes_idle_for(int timeout_ms) {
        std::unique_lock<std::mutex> lk(mu_);
        return cv_write_.wait_for(lk, std::chrono::milliseconds(std::max(0, timeout_ms)), [&] {
            return (write_queue_.empty() && !write_busy_) || stop_.load();
        });
    }

    void cancel_and_drain_writes() {
        cancel_writes_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            write_queue_.clear();
            in_flight_writes_.clear();
            queued_write_bytes_.store(0, std::memory_order_release);
        }
        cv_write_.notify_all();
        cv_pause_.notify_all();
    }

    void shutdown() {
        if (!started_) return;
        cancel_writes_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            write_queue_.clear();
            in_flight_writes_.clear();
            hydrate_queue_.clear();
            queued_write_bytes_.store(0, std::memory_order_release);
        }
        cv_write_.notify_all();
        cv_hydrate_.notify_all();
        cv_pause_.notify_all();
        if (hydrate_thread_.joinable()) hydrate_thread_.join();
        if (write_thread_.joinable()) write_thread_.join();
        flush_dirty_dirs();
        store_.close();
        started_ = false;
    }

private:
    struct WriteJob {
        std::shared_ptr<SavedConversation> image;
        std::string key;
        std::string parent_base_key;
        bool is_base = false;
        uint64_t bytes = 0;
    };

    struct HydrateTask {
        std::string req_id;
        std::string session_key;
        std::string parent_base_key;
        std::filesystem::path path;
        uint64_t file_bytes = 0;
        bool is_base_clone = false;
        int64_t expect_seq = -1;
        int64_t prompt_len = -1;
        uint64_t expect_prefix_hash64 = 0;
        uint64_t expect_hash64 = 0;
        std::string expect_sha;
        SessionReadLimits limits;
        HydratePollState state = HydratePollState::Pending;
        std::string error;
        std::shared_ptr<SavedConversation> result;
    };

    void write_loop() {
        for (;;) {
            WriteJob job;
            SessionFileIdentity id;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_write_.wait(lk, [&] { return stop_.load() || !write_queue_.empty(); });
                if (stop_.load()) return;
                job = std::move(write_queue_.front());
                write_queue_.pop_front();
                const uint64_t cur = queued_write_bytes_.load(std::memory_order_acquire);
                queued_write_bytes_.store(cur >= job.bytes ? cur - job.bytes : 0, std::memory_order_release);
                write_busy_ = true;
                id = id_;
                refresh_bypass_preempt();
            }

            // Cooperative foreground pause gate before opening files or hashing.
            {
                std::unique_lock<std::mutex> plk(mu_);
                cv_pause_.wait(plk, [&] {
                    return stop_.load(std::memory_order_acquire) ||
                           cancel_writes_.load(std::memory_order_acquire) ||
                           bypass_preempt_.load(std::memory_order_acquire) ||
                           foreground_busy_.load(std::memory_order_acquire) == 0;
                });
            }

            if (!stop_.load(std::memory_order_acquire) && !cancel_writes_.load(std::memory_order_acquire) && job.image) {
                SavedConversation::IoPin pin(*job.image);
                job.image->wait_all_pending();

                std::string err;
                const std::filesystem::path dst = job.is_base
                    ? store_.base_path(job.key)
                    : store_.session_path(job.key);
                const std::filesystem::path lock_p = job.is_base
                    ? store_.base_shard_lock()
                    : store_.session_shard_lock(job.key);

                bool ready = job.is_base ? true : store_.ensure_session_shard(job.key, err);
                if (ready && !dst.empty()) {
                    SessionV2WriteOptions wo;
                    wo.min_free_bytes = min_free_bytes_;
                    wo.durable = true;
                    wo.sync_parent_dir = false;
                    wo.is_immutable_base = job.is_base;
                    wo.session_key = job.key;
                    wo.parent_base_key = job.parent_base_key;
                    wo.layer_split = layer_split_;
                    wo.tmp_dir = store_.tmp_dir().string();
                    wo.shard_lock_path = lock_p.string();
                    wo.cancel = &cancel_writes_;
                    wo.cancel2 = &job.image->ensure_io_guard().io_cancel;
                    wo.preempt_readers = &foreground_busy_;
                    wo.bypass_preempt = &bypass_preempt_;
                    wo.is_background = true;

                    size_t written = 0;
                    if (session_file_write_v2(dst.string(), *job.image, id, written, err, wo)) {
                        const uint64_t seq = job.image->live.ids.size();
                        job.image->ensure_io_guard().nvme_clean_seq.store(seq, std::memory_order_release);
                        std::lock_guard<std::mutex> lk(mu_);
                        dirty_dirs_.insert(dst.parent_path().string());
                        if (!job.is_base) {
                            auto& prev = committed_seq_[job.key];
                            if (seq > prev) prev = seq;
                        }
                    }
                }
            }

            bool queue_drained = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!job.is_base) {
                    auto ifit = in_flight_writes_.find(job.key);
                    if (ifit != in_flight_writes_.end() && ifit->second == job.image) {
                        in_flight_writes_.erase(ifit);
                    }
                }
                write_busy_ = false;
                queue_drained = write_queue_.empty();
                cv_write_.notify_all();
            }
            job.image.reset();
            if (queue_drained) flush_dirty_dirs();
        }
    }

    void hydrate_loop() {
        for (;;) {
            std::shared_ptr<HydrateTask> task;
            SessionFileIdentity id;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_hydrate_.wait(lk, [&] { return stop_.load() || !hydrate_queue_.empty(); });
                if (stop_.load()) return;
                task = std::move(hydrate_queue_.front());
                hydrate_queue_.pop_front();
                id = id_;
            }

            active_readers_.fetch_add(1, std::memory_order_acq_rel);
            refresh_foreground_busy();

            auto conv = std::make_shared<SavedConversation>();
            size_t read_bytes = 0;
            std::string err;
            SessionV2ReadOptions ro;
            ro.expect_seq = task->expect_seq;
            ro.prompt_len = task->prompt_len;
            ro.expect_prefix_hash64 = task->expect_prefix_hash64;
            ro.expect_hash64 = task->expect_hash64;
            ro.expect_token_sha256_hex = task->expect_sha;
            ro.touch_mtime = false; // deferred after Ready so utimensat stays off TTFT critical path
            ro.cancel = &stop_;
            ro.active_readers = nullptr; // already counted above

            const bool ok = session_file_read_v2(task->path.string(), id, *conv, read_bytes, err, task->limits, ro);
            if (ok) {
                if (!task->session_key.empty()) conv->nvme_key = task->session_key;
                if (task->is_base_clone) {
                    conv->is_immutable_base = false;
                    conv->parent_base_key = task->parent_base_key;
                }
                conv->from_nvme = true;
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (ok) {
                    task->result = std::move(conv);
                    task->state = HydratePollState::Ready;
                } else {
                    task->error = err.empty() ? "hydrate failed" : err;
                    task->state = HydratePollState::Failed;
                }
            }

            if (ok) {
#ifndef _WIN32
                (void) ::utimensat(AT_FDCWD, task->path.c_str(), nullptr, AT_SYMLINK_NOFOLLOW);
#endif
            }

            active_readers_.fetch_sub(1, std::memory_order_acq_rel);
            hydrates_in_flight_.fetch_sub(1, std::memory_order_acq_rel);
            refresh_foreground_busy();
        }
    }

    NvmePersistStore store_;
    SessionFileIdentity id_{};
    std::array<int64_t, 4> layer_split_{};
    uint64_t min_free_bytes_ = 0;

    mutable std::mutex mu_;
    std::condition_variable cv_write_;
    std::condition_variable cv_hydrate_;
    std::condition_variable cv_pause_;
    std::deque<WriteJob> write_queue_;
    std::deque<std::shared_ptr<HydrateTask>> hydrate_queue_;
    std::unordered_map<std::string, std::shared_ptr<HydrateTask>> tasks_;
    std::unordered_map<std::string, uint64_t> committed_seq_;
    std::unordered_map<std::string, std::shared_ptr<SavedConversation>> in_flight_writes_;
    std::unordered_set<std::string> dirty_dirs_;
    std::atomic<int> active_readers_{0};
    std::atomic<int> hydrates_in_flight_{0};
    std::atomic<int> foreground_busy_{0};
    std::atomic<bool> cancel_writes_{false};
    std::atomic<bool> stop_{false};
    std::atomic<bool> gpu_busy_{false};
    std::atomic<bool> shutdown_bypass_{false};
    std::atomic<bool> bypass_preempt_{false};
    std::atomic<uint64_t> queued_write_bytes_{0};
    std::atomic<uint64_t> evict_spills_{0};
    std::atomic<uint64_t> idle_flushes_{0};
    std::atomic<uint64_t> shutdown_flushes_{0};
    std::atomic<uint64_t> hydrates_total_{0};
    std::atomic<uint64_t> hydrate_skips_{0};
    uint64_t write_queue_max_bytes_ = uint64_t(4096) << 20;
    bool write_busy_ = false;
    bool started_ = false;
    std::thread write_thread_;
    std::thread hydrate_thread_;
};

}  // namespace strata::core
