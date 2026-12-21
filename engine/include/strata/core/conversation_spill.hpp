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
#include "strata/core/conversation_segment_pool.hpp"
#include "strata/core/nvme_delta_v2.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/conversation_memory.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstring>
#include <cstdint>
#include <cstring>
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
/// `fp-<16 hex>`: the stable folder of one model fingerprint (--conversation-spill-persist)
inline std::string persist_name(uint64_t fingerprint) {
    char b[32];
    std::snprintf(b, sizeof b, "fp-%016llx", (unsigned long long) fingerprint);
    return b;
}
inline bool is_persist_name(const std::string& n) {
    if (n.size() != 19 || n.compare(0, 3, "fp-") != 0) return false;
    for (size_t i = 3; i < n.size(); ++i)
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

    /// `persist_fp`: the model fingerprint whose stable folder `<root>/fp-<hex>` is taken instead of a per-process one (it and its
    /// files outlive the process).  The folders of other fingerprints nobody holds are removed; when the stable folder is held by a
    /// live engine, this one falls back to its own per-process folder (persistent() false).
    bool open(const std::filesystem::path& root, std::string& error, size_t* cleaned = nullptr,
              const uint64_t* persist_fp = nullptr) {
        close();
        std::error_code ec;
        std::filesystem::create_directories(root, ec);
        if (ec || !std::filesystem::is_directory(root, ec) || std::filesystem::is_symlink(root, ec)) {
            error = "spill folder " + root.string() + " cannot be used" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        const std::string keep = persist_fp ? spill_detail::persist_name(*persist_fp) : std::string();
        const size_t n = clean_dead(root, persist_fp != nullptr, keep);
        if (cleaned) *cleaned = n;
        if (persist_fp) {
            const std::filesystem::path pdir = root / keep;
            std::error_code e3;
            if (!std::filesystem::is_symlink(pdir, e3) && (std::filesystem::is_directory(pdir, e3) || std::filesystem::create_directory(pdir, e3))) {
                const spill_detail::LockHandle h = spill_detail::try_lock(pdir / ".lock");
                if (h != spill_detail::no_lock()) {
                    lock_ = h;
                    root_ = root;
                    dir_ = pdir;
                    persistent_ = true;
                    return true;
                }
            }
        }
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
        if (!persistent_) {
            std::error_code ec;
            std::filesystem::remove_all(dir_, ec);
        }
        persistent_ = false;
        dir_.clear();
    }
    bool persistent() const { return persistent_; }
    bool is_open() const { return !dir_.empty(); }
    const std::filesystem::path& dir() const { return dir_; }
    /// the file of parked conversation `serial` (a session file; written to a temporary name first by session_file_write)
    std::filesystem::path file_for(uint64_t serial) const {
        return dir_ / ("conv-" + std::to_string(serial) + ".session");
    }

    /// Removes the folders under `root` that are named like a namespace, are real folders (not links) and whose lock can be
    /// taken - no process holds them.  Returns how many went.  Everything else under `root` is left alone.
    /// With `persist`, the unheld `fp-<hex>` folders other than `keep` go too (another model's spilled conversations).
    static size_t clean_dead(const std::filesystem::path& root, bool persist = false, const std::string& keep = {}) {
        size_t n = 0;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const std::filesystem::path p = it->path();
            std::error_code e2;
            if (it->is_symlink(e2) || !it->is_directory(e2) || !(spill_detail::is_namespace_name(p.filename().string()) ||
                (persist && spill_detail::is_persist_name(p.filename().string()) && p.filename().string() != keep))) continue;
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
    bool persistent_ = false;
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
#ifdef STRATA_WITH_LOOP
        uint64_t loop_key = 0;
#endif
        uint64_t used = 0;                               // last use (written, matched-and-read): the least recently used goes first
        ConversationCheckpoint live;                     // ids and images only
        std::vector<ConversationCheckpoint> checkpoints;   // ids and images only
    };

    /// `persist`: the tier lives in the stable folder of persist->model and keeps its entries across restarts: those of the files
    /// whose identity is `*persist` (model and config) are adopted (`*adopted` counts them, oldest use first), any other file of
    /// that folder is deleted.  The folders of other fingerprints go.  Reads leave the entries in place; a per-process folder
    /// (persist null, or the stable one held by another engine) behaves as before.
    bool open(const std::filesystem::path& root, uint64_t cap, std::string& error, size_t* cleaned = nullptr,
              const SessionFileIdentity* persist = nullptr, size_t* adopted = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        budget_ = SpillBudget{cap, 0, 0};
        tick_ = 0;
        next_serial_ = 1;
        if (adopted) *adopted = 0;
        const bool ok = ns_.open(root, error, cleaned, persist ? &persist->model : nullptr);
        if (ok && ns_.persistent()) {
            const size_t n = adopt_locked(*persist);
            if (adopted) *adopted = n;
        }
        return ok;
    }
    bool persistent() const { std::lock_guard<std::mutex> lk(mu_); return ns_.persistent(); }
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
                size_t victim = SIZE_MAX;   // an entry this one extends goes first (it would go anyway), then the least recently used
                for (size_t i = 0; i < entries_.size() && victim == SIZE_MAX; ++i)
                    if (superseded_by(entries_[i], image)) victim = i;
                drop_locked(victim != SIZE_MAX ? victim : lru_locked());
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
#ifdef STRATA_WITH_LOOP
            e.serial = serial; e.file = f; e.bytes = written; e.cvec = image.cvec; e.loop_key = image.loop_key;
#else
            e.serial = serial; e.file = f; e.bytes = written; e.cvec = image.cvec;
#endif
            e.live = stub(image.live);
            for (const auto& c : image.checkpoints) e.checkpoints.push_back(stub(c));
        }
        std::lock_guard<std::mutex> lk(mu_);
        budget_.finish(need, ok ? written : 0);
        if (ok && ns_.persistent() && !meta_write(f, e, id)) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
            budget_.drop(written);
            error = "the entry's index file could not be written";
            return false;
        }
        if (!ok) return false;
        e.used = ++tick_;
        // the same conversation grown: an entry whose tokens are a prefix of this one's is served by this one in full
        for (size_t i = entries_.size(); i-- > 0;)
            if (superseded_by(entries_[i], image)) drop_locked(i);
        entries_.push_back(std::move(e));
        while (budget_.over() && entries_.size() > 1) drop_locked(lru_locked());   // (a file larger than its estimate)
        if (serial_out) *serial_out = serial;
        return true;
    }

    /// The entry and the prefix it gives `prompt`, by the RAM cache's rule (ConversationCache::best): its live state or a
    /// checkpoint, same pictures, same steering; ties prefer the newest.  Reach it by `serial` (find / take_serial).
    template <class Token>
#ifdef STRATA_WITH_LOOP
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                  bool cvec, uint64_t loop_key = 0) const {
#else
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) const {
#endif
        std::lock_guard<std::mutex> lk(mu_);
        ConversationCache::Match m;
        for (size_t i = entries_.size(); i-- > 0;) {
            const Entry& e = entries_[i];
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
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
            if (ns_.persistent()) {   // kept: a restart finds it again; the next spill that extends it replaces it
                entries_[i].used = ++tick_;
                std::error_code ec;
                std::filesystem::last_write_time(meta_path(f), std::filesystem::file_time_type::clock::now(), ec);
            } else {
                budget_.drop(entries_[i].bytes);
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            }
        }
        const bool keep = persistent_now();
        SavedConversation image;
        size_t read = 0;
        const bool ok = session_file_read(f.string(), id, image, read, error, limits);
        if (!keep) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
        } else if (!ok) {
            drop_serial(serial);   // (a file that does not read back is not tried again)
        }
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
    /// A snapshot of the same conversation is being parked, grown past these tokens: deletes the entries (file and index file)
    /// whose live tokens are a prefix of `image_live` (same steering and pictures) - they would never be read again.  Returns the
    /// token counts of the deleted entries.
#ifdef STRATA_WITH_LOOP
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                        bool cvec, uint64_t loop_key = 0) {
#else
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec) {
#endif
        SavedConversation image_live;   // (tokens and pictures only)
        image_live.live.ids = ids;
        image_live.live.imgs = imgs;
        image_live.cvec = cvec;
#ifdef STRATA_WITH_LOOP
        image_live.loop_key = loop_key;
#endif
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<size_t> out;
        for (size_t i = entries_.size(); i-- > 0;)
            if (superseded_by(entries_[i], image_live)) { out.push_back(entries_[i].live.ids.size()); drop_locked(i); }
        return out;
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
        if (!ns_.persistent()) while (!entries_.empty()) drop_locked(entries_.size() - 1);   // (a stable folder keeps its entries)
        entries_.clear();
        ns_.close();
    }

private:
    bool enabled_locked() const { return ns_.is_open() && budget_.cap > 0; }
    size_t index_locked(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].serial == serial) return i;
        return SIZE_MAX;
    }
    bool persistent_now() const { std::lock_guard<std::mutex> lk(mu_); return ns_.persistent(); }
    static std::filesystem::path meta_path(std::filesystem::path f) { return f.replace_extension(".meta"); }
    size_t lru_locked() const {
        size_t b = 0;
        for (size_t i = 1; i < entries_.size(); ++i)
            if (entries_[i].used < entries_[b].used) b = i;
        return b;
    }
    /// `e` is a prefix (equal or shorter) of `image`'s live tokens, same steering and pictures: `image` serves every resume `e` could
    static bool superseded_by(const Entry& e, const SavedConversation& image) {
        const size_t n = e.live.ids.size();
#ifdef STRATA_WITH_LOOP
        if (n == 0 || e.cvec != image.cvec || e.loop_key != image.loop_key || n > image.live.ids.size() ||
#else
        if (n == 0 || e.cvec != image.cvec || n > image.live.ids.size() ||
#endif
            !std::equal(e.live.ids.begin(), e.live.ids.end(), image.live.ids.begin())) return false;
        for (const auto& k : e.live.imgs) {   // its pictures are the first ones of the image's
            bool found = false;
            for (const auto& m : image.live.imgs) if (m == k) { found = true; break; }
            if (!found) return false;
        }
        size_t within = 0;
        for (const auto& m : image.live.imgs) if (m.start < (int64_t) n) ++within;
        return within == e.live.imgs.size();
    }
    // The index file beside a persistent entry (`conv-N.meta`): what matching needs, so a restart adopts the entry without reading
    // its session file.  Written after the session file is complete, by a temporary name and a rename.
    template <class T> static void put_pod(std::string& b, const T& v) { b.append((const char*) &v, sizeof v); }
    static void put_ckpt(std::string& b, const ConversationCheckpoint& c) {
        put_pod(b, (uint64_t) c.ids.size());
        b.append((const char*) c.ids.data(), c.ids.size() * sizeof(int32_t));
        put_pod(b, (uint64_t) c.imgs.size());
        for (const auto& k : c.imgs) { put_pod(b, k.start); put_pod(b, k.hash); }
    }
    static bool meta_write(const std::filesystem::path& f, const Entry& e, const SessionFileIdentity& id) {
#ifdef STRATA_WITH_LOOP
        std::string b = e.loop_key != 0 ? "SPM2" : "SPM1";
#else
        std::string b = "SPM1";
#endif
        put_pod(b, id.model); put_pod(b, id.config);
#ifdef STRATA_WITH_LOOP
        put_pod(b, (uint8_t) e.cvec);
        if (e.loop_key != 0) put_pod(b, e.loop_key);
        put_pod(b, e.bytes);
#else
        put_pod(b, (uint8_t) e.cvec); put_pod(b, e.bytes);
#endif
        put_ckpt(b, e.live);
        put_pod(b, (uint64_t) e.checkpoints.size());
        for (const auto& c : e.checkpoints) put_ckpt(b, c);
        const std::filesystem::path m = meta_path(f);
        std::filesystem::path t = m;
        t += ".tmp";
        {
            std::FILE* fp = std::fopen(t.string().c_str(), "wb");
            if (!fp) return false;
            const bool ok = std::fwrite(b.data(), 1, b.size(), fp) == b.size();
            if (std::fclose(fp) != 0 || !ok) { std::error_code ec; std::filesystem::remove(t, ec); return false; }
        }
        std::error_code ec;
        std::filesystem::rename(t, m, ec);
        if (ec) { std::filesystem::remove(t, ec); return false; }
        return true;
    }
    struct Rd {
        const std::string& b; size_t at = 0; bool bad = false;
        template <class T> T pod() { T v{}; if (bad || at + sizeof v > b.size()) { bad = true; return v; } std::memcpy(&v, b.data() + at, sizeof v); at += sizeof v; return v; }
    };
    static bool get_ckpt(Rd& r, ConversationCheckpoint& c, uint64_t file_bytes) {
        const uint64_t n = r.pod<uint64_t>();
        if (r.bad || n > file_bytes || r.at + n * sizeof(int32_t) > r.b.size()) return false;
        c.ids.resize((size_t) n);
        std::memcpy(c.ids.data(), r.b.data() + r.at, (size_t) n * sizeof(int32_t));
        r.at += (size_t) n * sizeof(int32_t);
        const uint64_t m = r.pod<uint64_t>();
        if (r.bad || m > r.b.size()) return false;
        for (uint64_t i = 0; i < m; ++i) { ConversationImageKey k; k.start = r.pod<int64_t>(); k.hash = r.pod<uint64_t>(); c.imgs.push_back(k); }
        return !r.bad;
    }
    /// Lists the entries a previous run left in the stable folder (mu_ held): a session file whose index file reads back, whose size
    /// is the one written and whose identity is `id` is adopted, oldest use (the index file's time) first; everything else in the
    /// folder - another identity, a half-written or orphaned file - is deleted.
    size_t adopt_locked(const SessionFileIdentity& id) {
        namespace fs = std::filesystem;
        struct Found { Entry e; fs::file_time_type t; };
        std::vector<Found> found;
        std::error_code ec;
        std::vector<fs::path> all;
        for (fs::directory_iterator it(ns_.dir(), ec), end; !ec && it != end; it.increment(ec)) all.push_back(it->path());
        auto serial_of = [](const fs::path& p, uint64_t& out) {
            const std::string n = p.stem().string();   // conv-<serial>
            if (n.size() < 6 || n.compare(0, 5, "conv-") != 0) return false;
            out = 0;
            for (size_t i = 5; i < n.size(); ++i) { if (n[i] < '0' || n[i] > '9') return false; out = out * 10 + (uint64_t)(n[i] - '0'); }
            return true;
        };
        std::vector<uint64_t> seen;
        for (const auto& p : all) {
            if (p.extension() != ".meta") continue;
            uint64_t serial = 0;
            std::error_code e2;
            const fs::path sess = fs::path(p).replace_extension(".session");
            bool good = serial_of(p, serial) && fs::is_regular_file(sess, e2) && fs::is_regular_file(p, e2);
            Found f;
            if (good) {
                std::string b;
                if (std::FILE* fp = std::fopen(p.string().c_str(), "rb")) {
                    char buf[65536];
                    size_t n;
                    while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0) { b.append(buf, n); if (b.size() > (size_t(1) << 28)) break; }
                    std::fclose(fp);
                } else good = false;
                Rd r{b};
#ifdef STRATA_WITH_LOOP
                const bool is_v2 = b.size() >= 4 && b.compare(0, 4, "SPM2") == 0;
                good = good && (is_v2 || (b.size() >= 4 && b.compare(0, 4, "SPM1") == 0));
#else
                good = good && b.compare(0, 4, "SPM1") == 0;
#endif
                if (good) {
                    r.at = 4;
                    const uint64_t model = r.pod<uint64_t>(), config = r.pod<uint64_t>();
                    f.e.cvec = r.pod<uint8_t>() != 0;
#ifdef STRATA_WITH_LOOP
                    f.e.loop_key = is_v2 ? r.pod<uint64_t>() : 0;
#endif
                    f.e.bytes = r.pod<uint64_t>();
                    good = !r.bad && model == id.model && config == id.config && fs::file_size(sess, e2) == f.e.bytes && !e2 &&
                           get_ckpt(r, f.e.live, f.e.bytes);
                    const uint64_t nc = good ? r.pod<uint64_t>() : 0;
                    for (uint64_t i = 0; good && i < nc; ++i) { ConversationCheckpoint c; good = get_ckpt(r, c, f.e.bytes); if (good) f.e.checkpoints.push_back(std::move(c)); }
                    good = good && !r.bad;
                }
                if (good) { f.e.serial = serial; f.e.file = sess; f.t = fs::last_write_time(p, e2); good = !e2; }
            }
            if (good) { seen.push_back(serial); found.push_back(std::move(f)); }
            else { fs::remove(p, e2); fs::remove(sess, e2); }
        }
        for (const auto& p : all) {   // whatever is not an adopted entry's file (a .session without index, a leftover temporary)
            if (p.filename() == ".lock") continue;
            uint64_t serial = 0;
            const bool listed = (p.extension() == ".meta" || p.extension() == ".session") && serial_of(p, serial) &&
                                std::find(seen.begin(), seen.end(), serial) != seen.end();
            if (!listed) { std::error_code e2; fs::remove_all(p, e2); }
        }
        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.t != b.t ? a.t < b.t : a.e.serial < b.e.serial; });
        for (auto& f : found) {
            f.e.used = ++tick_;
            if (f.e.serial >= next_serial_) next_serial_ = f.e.serial + 1;
            budget_.used += f.e.bytes;
            entries_.push_back(std::move(f.e));
        }
        while (budget_.over() && entries_.size() > 1) drop_locked(lru_locked());   // (the cap is now smaller than what was kept)
        return entries_.size();
    }
    void drop_locked(size_t i) {
        std::error_code ec;
        std::filesystem::remove(meta_path(entries_.at(i).file), ec);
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
    uint64_t next_serial_ = 1, tick_ = 0;
};

/// The best prefix a parked image gives `prompt`, by the RAM cache's rule (its live state or a checkpoint, same pictures, same
/// steering): for the images the background writer still holds in RAM.  {tokens, live}; tokens 0 = none.
template <class Token>
std::pair<int64_t, bool> conversation_image_prefix(const SavedConversation& s, const std::vector<Token>& prompt,
#ifdef STRATA_WITH_LOOP
                                                   const std::vector<ConversationImageKey>& images, bool cvec,
                                                   uint64_t loop_key = 0) {
#else
                                                   const std::vector<ConversationImageKey>& images, bool cvec) {
#endif
    std::pair<int64_t, bool> m{0, false};
#ifdef STRATA_WITH_LOOP
    if (s.cvec != cvec || s.loop_key != loop_key) return m;
#else
    if (s.cvec != cvec) return m;
#endif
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

/// Phase 1A Unified 1.5 MiB (65,536 x 24 B) Flat Open-Addressed Ring Table + Integer Decay Score:
/// Collapses TinyLFU (CMS + Bloom), 1 MiB Ghost Ring, and exp() GDSF into one deterministic O(1) structure.
/// - hits == 1: one-shot ghost (blocked from mutable leaf NVMe spill).
/// - hits >= 2: eligible for capture / mutable leaf NVMe spill (hits >= 3 under TBW Soft Throttle).
/// - Integer decay score: (min(hits, 8) * saved_tok * fanout_weight) / max(1, size_kib * (1 + idle_s / 300)).
struct FlatCacheRingEntry {
    uint64_t key64 = 0;         // 8 B (0 = empty slot)
    uint32_t last_seen_s = 0;   // 4 B (monotonic seconds)
    uint16_t hits = 0;          // 2 B (saturating)
    uint16_t flags = 0;         // 2 B (bit0=is_base, bit1=nvme_persisted, bit2=hot_fp32)
    uint32_t saved_tok = 0;     // 4 B
    uint32_t size_kib = 0;      // 4 B
};
static_assert(sizeof(FlatCacheRingEntry) == 24, "FlatCacheRingEntry must be exactly 24 bytes");

class FlatCacheRingTable {
public:
    static constexpr size_t kSlots = 65536;  // 65,536 x 24 B = 1,572,864 B (1.5 MiB)
    static constexpr size_t kMask = kSlots - 1;
    static constexpr size_t kProbeLen = 8;
    static constexpr uint16_t kFlagBase = 1u << 0;
    static constexpr uint16_t kFlagNvme = 1u << 1;

    FlatCacheRingTable() : entries_(kSlots) {}

    static uint64_t hash_key(const std::string& s) noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
        return h == 0 ? 1ULL : h;
    }

    static uint32_t steady_seconds_now() noexcept {
        return static_cast<uint32_t>(
            std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    uint16_t touch(uint64_t key64, uint32_t saved_tok, uint32_t size_kib, bool is_base, uint32_t now_s = 0) noexcept {
        if (key64 == 0) key64 = 1;
        if (now_s == 0) now_s = steady_seconds_now();
        const size_t start = static_cast<size_t>(key64) & kMask;
        size_t victim = start;
        uint32_t oldest_s = UINT32_MAX;
        for (size_t p = 0; p < kProbeLen; ++p) {
            const size_t idx = (start + p) & kMask;
            auto& e = entries_[idx];
            if (e.key64 == key64) {
                if (e.hits < UINT16_MAX) ++e.hits;
                e.last_seen_s = now_s;
                if (saved_tok > e.saved_tok) e.saved_tok = saved_tok;
                if (size_kib > 0) e.size_kib = size_kib;
                if (is_base) e.flags |= kFlagBase;
                return e.hits;
            }
            if (e.key64 == 0) {
                e.key64 = key64;
                e.last_seen_s = now_s;
                e.hits = 1;
                e.flags = is_base ? kFlagBase : 0;
                e.saved_tok = saved_tok;
                e.size_kib = std::max<uint32_t>(1, size_kib);
                return 1;
            }
            if (e.last_seen_s < oldest_s) {
                oldest_s = e.last_seen_s;
                victim = idx;
            }
        }
        auto& v = entries_[victim];
        v.key64 = key64;
        v.last_seen_s = now_s;
        v.hits = 1;
        v.flags = is_base ? kFlagBase : 0;
        v.saved_tok = saved_tok;
        v.size_kib = std::max<uint32_t>(1, size_kib);
        return 1;
    }

    uint16_t hits_of(uint64_t key64) const noexcept {
        if (key64 == 0) key64 = 1;
        const size_t start = static_cast<size_t>(key64) & kMask;
        for (size_t p = 0; p < kProbeLen; ++p) {
            const auto& e = entries_[(start + p) & kMask];
            if (e.key64 == key64) return e.hits;
            if (e.key64 == 0) return 0;
        }
        return 0;
    }

    /// Integer decay eviction score: higher score = keep; lower score = evict first.
    static uint64_t decay_score(uint16_t hits, uint32_t saved_tok, uint64_t size_bytes,
                                bool is_base, uint32_t last_seen_s, uint32_t now_s) noexcept {
        const uint64_t h = std::min<uint64_t>(std::max<uint16_t>(1, hits), 8);
        const uint64_t fanout = is_base ? 4ULL : 1ULL;
        const uint64_t idle_s = (now_s > last_seen_s) ? (now_s - last_seen_s) : 0ULL;
        const uint64_t size_kib = std::max<uint64_t>(1ULL, size_bytes >> 10);
        const uint64_t denom = std::max<uint64_t>(1ULL, size_kib * (1ULL + idle_s / 300ULL));
        return (h * uint64_t(std::max<uint32_t>(1, saved_tok)) * fanout * 1024ULL) / denom;
    }

    size_t table_bytes() const noexcept { return entries_.size() * sizeof(FlatCacheRingEntry); }

private:
    std::vector<FlatCacheRingEntry> entries_;
};

/// Phase 1A SN850X TBW Token Bucket (150 GB/day Soft / 300 GB/day Hard):
///   - Green (< 150 GB/d):    base floor >= 4,096 tok; leaf floor >= 12,288 tok + hits >= 2.
///   - Soft  (150..300 GB/d): base floor >= 4,096 tok; leaf floor >= 32,768 tok + hits >= 3 + pace <= 1.74 MB/s.
///   - Hard  (>= 300 GB/d):   freeze mutable leaf NVMe writes (0 B); base trickle (16 GB/d for unseen >= 8K bases);
///                            all NVMe reads remain 100% unrestricted.
enum class NvmeWriteReason : uint8_t {
    Auto = 0,
    IdleShadow = 1,
    Base = 2,
    Eviction = 3,
    Shutdown = 4,
};

class TbwWriteGovernor {
public:
    enum class Regime : uint8_t { Green = 0, Soft = 1, Hard = 2 };

    struct Config {
        uint64_t soft_bytes_per_day = 150ULL * 1000ULL * 1000ULL * 1000ULL;  // 150 GB/day
        uint64_t hard_bytes_per_day = 300ULL * 1000ULL * 1000ULL * 1000ULL;  // 300 GB/day
        uint64_t hard_base_trickle_per_day = 16ULL * 1000ULL * 1000ULL * 1000ULL; // 16 GB/day for unseen >= 8K bases
        uint64_t base_min_tokens = 4096;
        uint64_t hard_base_min_tokens = 8192;
        uint64_t leaf_min_tokens_green = 12288;
        uint64_t leaf_min_tokens_soft = 32768;
        uint16_t leaf_min_hits_green = 2;
        uint16_t leaf_min_hits_soft = 3;
        uint64_t soft_leaf_pace_bps = 1740000ULL;  // 1.74 MB/s
#ifdef STRATA_Q4_OPT
        uint64_t daily_budget_bytes = 0ULL;        // STRATA_NVME_DAILY_BUDGET_GIB (0 = use soft/hard defaults)
        static Config from_env() noexcept {
            Config c{};
            c.hard_bytes_per_day = 200ULL * 1000ULL * 1000ULL * 1000ULL;  // 200 GB/day graceful RAM-only fallback
            c.soft_leaf_pace_bps = 0ULL;                                  // 0 ms sleep stall: non-stalling admission-only throttling
            if (const char* sv = std::getenv("STRATA_TBW_SOFT_GB_DAY"); sv != nullptr && sv[0] != '\0') {
                const long long gb = std::atoll(sv);
                if (gb > 0) c.soft_bytes_per_day = static_cast<uint64_t>(gb) * 1000ULL * 1000ULL * 1000ULL;
            }
            if (const char* hv = std::getenv("STRATA_TBW_HARD_GB_DAY"); hv != nullptr && hv[0] != '\0') {
                const long long gb = std::atoll(hv);
                if (gb > 0) c.hard_bytes_per_day = static_cast<uint64_t>(gb) * 1000ULL * 1000ULL * 1000ULL;
            }
            if (const char* db = std::getenv("STRATA_NVME_DAILY_BUDGET_GIB"); db != nullptr && db[0] != '\0') {
                const long long gib = std::atoll(db);
                if (gib > 0) {
                    c.daily_budget_bytes = static_cast<uint64_t>(gib) << 30;
                    c.hard_bytes_per_day = c.daily_budget_bytes;
                    c.soft_bytes_per_day = (c.daily_budget_bytes * 85ULL) / 100ULL;
                }
            }
            if (c.hard_bytes_per_day < c.soft_bytes_per_day) c.hard_bytes_per_day = c.soft_bytes_per_day;
            return c;
        }
#endif
    };

    TbwWriteGovernor() : cfg_(Config{}) {}
    explicit TbwWriteGovernor(const Config& cfg) : cfg_(cfg) {}

#ifdef STRATA_Q4_OPT
    const Config& config() const noexcept { return cfg_; }
    uint64_t effective_daily_budget() const noexcept {
        return cfg_.daily_budget_bytes > 0 ? cfg_.daily_budget_bytes : cfg_.hard_bytes_per_day;
    }
    uint64_t reserved_bytes() const noexcept { return reserved_bytes_; }
    uint64_t paused_count() const noexcept { return paused_count_; }
    bool allows_idle_shadow(uint64_t now_s = 0) const noexcept {
        if (force_ram_only_active()) return false;
        if (now_s == 0) now_s = FlatCacheRingTable::steady_seconds_now();
        if (cfg_.daily_budget_bytes > 0) {
            const uint64_t used_plus_res = rolling_24h_bytes(now_s) + reserved_bytes_;
            return used_plus_res < cfg_.soft_bytes_per_day && used_plus_res < cfg_.daily_budget_bytes;
        }
        return regime(now_s) == Regime::Green;
    }
    static bool shutdown_respects_force_ram_only() noexcept {
        const char* v = std::getenv("STRATA_NVME_SHUTDOWN_RESPECT_FORCE_RAM_ONLY");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }
    bool try_reserve(NvmeWriteReason reason, uint64_t est_bytes, uint64_t tokens, uint16_t hits,
                     bool delta_v2_on, bool speculative_base, uint64_t now_s = 0) noexcept {
        if (now_s == 0) now_s = FlatCacheRingTable::steady_seconds_now();
        const bool force_ram = force_ram_only_active();
        if (reason == NvmeWriteReason::Shutdown) {
            if (force_ram && shutdown_respects_force_ram_only()) {
                ++paused_count_;
                return false;
            }
            reserved_bytes_ += est_bytes;
            return true;
        }
        const Regime gov_reg = regime(now_s);
        maybe_log_regime_transition(gov_reg, now_s);
        if (force_ram) {
            ++paused_count_;
            return false;
        }
        const bool is_base = (reason == NvmeWriteReason::Base);
        const bool evicting = (reason == NvmeWriteReason::Eviction);
        // Atomic daily token-bucket budget when STRATA_NVME_DAILY_BUDGET_GIB > 0:
        // - IdleShadow / Base pause cleanly if rolling_24h + reserved + est > budget.
        // - Eviction bypasses the daily budget pause (never drops evicted sessions) while debiting actual bytes.
        if (cfg_.daily_budget_bytes > 0) {
            if (evicting) {
                reserved_bytes_ += est_bytes;
                return true;
            }
            const uint64_t used_plus_res = rolling_24h_bytes(now_s) + reserved_bytes_;
            if (used_plus_res > cfg_.daily_budget_bytes || est_bytes > (cfg_.daily_budget_bytes - used_plus_res)) {
                ++paused_count_;
                return false;
            }
            if (reason == NvmeWriteReason::IdleShadow && used_plus_res >= cfg_.soft_bytes_per_day) {
                ++paused_count_;
                return false;
            }
            if (delta_v2_on || (is_base && speculative_base)) {
                if (!allow_write(is_base, tokens, hits, est_bytes, now_s)) {
                    ++paused_count_;
                    return false;
                }
            }
            reserved_bytes_ += est_bytes;
            return true;
        }
        if (gov_reg == Regime::Hard) {
            if (!is_base) { ++paused_count_; return false; }
            if (!allow_write(true, tokens, hits, est_bytes, now_s)) { ++paused_count_; return false; }
        } else if (gov_reg == Regime::Soft) {
            if (!is_base && !evicting) { ++paused_count_; return false; }
            if (!allow_write(is_base, tokens, hits, est_bytes, now_s)) { ++paused_count_; return false; }
        } else {
            if (delta_v2_on) {
                if (!allow_write(is_base, tokens, hits, est_bytes, now_s)) { ++paused_count_; return false; }
            } else if (is_base && speculative_base) {
                if (!allow_write(true, tokens, hits, est_bytes, now_s)) { ++paused_count_; return false; }
            }
        }
        reserved_bytes_ += est_bytes;
        return true;
    }
    void release_reservation(uint64_t reserved_est) noexcept {
        reserved_bytes_ = reserved_bytes_ >= reserved_est ? (reserved_bytes_ - reserved_est) : 0ULL;
    }
    void restore_reservation(uint64_t reserved_est) noexcept {
        reserved_bytes_ += reserved_est;
    }
    void commit_reservation(uint64_t reserved_est, uint64_t actual_written, bool is_base, uint64_t now_s = 0) noexcept {
        release_reservation(reserved_est);
        if (actual_written > 0) record_write(actual_written, is_base, now_s);
    }
    void set_state_path(std::string path) { state_path_ = std::move(path); }
    void set_force_ram_only_path(std::string path) { force_ram_only_path_ = std::move(path); }
    bool force_ram_only_active() const noexcept {
#if !defined(_WIN32)
        if (!force_ram_only_path_.empty() && ::access(force_ram_only_path_.c_str(), F_OK) == 0) return true;
#endif
        return false;
    }
    void maybe_log_regime_transition(Regime r, uint64_t now_s = 0) const noexcept {
        if (r == last_logged_regime_) return;
        last_logged_regime_ = r;
        const double gb = static_cast<double>(rolling_24h_bytes(now_s)) / 1e9;
        if (r == Regime::Hard) {
            std::fprintf(stderr, "[TBW-GOV] regime=HARD_RAM_ONLY rolling_24h_gb=%.2f force_ram_only=%d\n",
                         gb, force_ram_only_active() ? 1 : 0);
        } else if (r == Regime::Soft) {
            std::fprintf(stderr, "[TBW-GOV] regime=SOFT_EVICT_ONLY rolling_24h_gb=%.2f\n", gb);
        } else {
            std::fprintf(stderr, "[TBW-GOV] regime=GREEN rolling_24h_gb=%.2f\n", gb);
        }
    }
    struct PersistBucket {
        uint64_t unix_hour = 0;
        uint64_t bytes = 0;
        uint64_t hard_base_bytes = 0;
    };
    struct PersistSnapshot {
        uint64_t now_unix_s = 0;
        uint64_t daily_budget_bytes = 0;
        uint64_t paused_count = 0;
        std::vector<PersistBucket> buckets;
    };
    PersistSnapshot capture_snapshot(uint64_t now_s = 0) const noexcept {
        if (now_s == 0) now_s = FlatCacheRingTable::steady_seconds_now();
        const uint64_t cur_hr = (now_s / 3600ULL) + kHourOffset;
        const uint64_t now_unix_s = static_cast<uint64_t>(std::max<std::time_t>(0, std::time(nullptr)));
        const uint64_t cur_unix_hr = now_unix_s / 3600ULL;
        PersistSnapshot snap;
        snap.now_unix_s = now_unix_s;
        snap.daily_budget_bytes = effective_daily_budget();
        snap.paused_count = paused_count_;
        snap.buckets.reserve(24);
        for (size_t i = 0; i < 24; ++i) {
            const auto& b = buckets_[i];
            if (b.hour != UINT64_MAX && cur_hr >= b.hour && (cur_hr - b.hour) < 24ULL && b.bytes > 0) {
                const uint64_t age = cur_hr - b.hour;
                const uint64_t uh = b.unix_hour > 0 ? b.unix_hour : (cur_unix_hr >= age ? cur_unix_hr - age : 0);
                snap.buckets.push_back(PersistBucket{uh, b.bytes, b.hard_base_bytes});
            }
        }
        return snap;
    }
    static bool write_snapshot_file(const std::string& path, const PersistSnapshot& snap) noexcept {
        if (path.empty()) return false;
#if !defined(_WIN32)
        delta_v2_detail::ScopedShardLock state_lk(path + ".lock", false);
#endif
        const std::string tmp = path + ".tmp." + std::to_string(
#if defined(_WIN32)
            0
#else
            static_cast<long>(::getpid())
#endif
        );
        std::FILE* fp = std::fopen(tmp.c_str(), "wb");
        if (!fp) return false;
        // Emit atomic C++ TBW state ("buckets":[...]) for cross-restart persistence and read-only Python inspection.
        std::fprintf(fp, "{\"version\":1,\"updated_unix_s\":%llu,\"daily_budget_bytes\":%llu,\"paused_count\":%llu,\"buckets\":[",
                     static_cast<unsigned long long>(snap.now_unix_s),
                     static_cast<unsigned long long>(snap.daily_budget_bytes),
                     static_cast<unsigned long long>(snap.paused_count));
        for (size_t i = 0; i < snap.buckets.size(); ++i) {
            const auto& b = snap.buckets[i];
            std::fprintf(fp, "%s{\"unix_hour\":%llu,\"bytes\":%llu,\"hard_base_bytes\":%llu}",
                         i == 0 ? "" : ",",
                         static_cast<unsigned long long>(b.unix_hour),
                         static_cast<unsigned long long>(b.bytes),
                         static_cast<unsigned long long>(b.hard_base_bytes));
        }
        std::fprintf(fp, "]}\n");
        bool ok = (std::fflush(fp) == 0);
#if !defined(_WIN32)
        if (ok) {
            const int fd = ::fileno(fp);
            if (fd >= 0 && ::fsync(fd) != 0 && errno != EINVAL) ok = false;
        }
#endif
        if (std::fclose(fp) != 0) ok = false;
        if (!ok) { std::remove(tmp.c_str()); return false; }
        if (std::rename(tmp.c_str(), path.c_str()) != 0) {
            std::remove(tmp.c_str());
            return false;
        }
        return true;
    }
    bool save_state_file(const std::string& path, uint64_t now_s = 0) const noexcept {
        return write_snapshot_file(path, capture_snapshot(now_s));
    }
    bool load_state_file(const std::string& path, uint64_t now_s = 0) noexcept {
        if (path.empty()) return false;
#if !defined(_WIN32)
        delta_v2_detail::ScopedShardLock state_lk(path + ".lock", true);
#endif
        std::FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;
        std::string text;
        char buf[1024];
        while (size_t n = std::fread(buf, 1, sizeof(buf), fp)) {
            text.append(buf, n);
            if (text.size() > 65536) break;
        }
        std::fclose(fp);
        if (text.empty()) return false;
        if (now_s == 0) now_s = FlatCacheRingTable::steady_seconds_now();
        const uint64_t cur_hr = (now_s / 3600ULL) + kHourOffset;
        const uint64_t cur_unix_hr = static_cast<uint64_t>(std::max<std::time_t>(0, std::time(nullptr))) / 3600ULL;
        size_t pos = 0;
        bool loaded_any = false;
        auto add_bucket = [&](uint64_t uh, uint64_t by, uint64_t hb) {
            if (cur_unix_hr >= uh && (cur_unix_hr - uh) < 24ULL && by > 0) {
                const uint64_t age = cur_unix_hr - uh;
                if (cur_hr >= age) {
                    const uint64_t target_hr = cur_hr - age;
                    auto& b = buckets_[target_hr % 24ULL];
                    if (b.hour != target_hr) {
                        b.hour = target_hr;
                        b.unix_hour = uh;
                        b.bytes = 0;
                        b.hard_base_bytes = 0;
                    }
                    b.bytes += by;
                    b.hard_base_bytes += hb;
                    loaded_any = true;
                }
            }
        };
        auto parse_u64_after = [&](const char* key, size_t from, uint64_t& val, size_t& next_pos) -> bool {
            const size_t k = text.find(key, from);
            if (k == std::string::npos) return false;
            size_t p2 = k + std::strlen(key);
            while (p2 < text.size() && (text[p2] == ' ' || text[p2] == ':' || text[p2] == '\t')) ++p2;
            char* endp = nullptr;
            val = std::strtoull(text.c_str() + p2, &endp, 10);
            if (endp == text.c_str() + p2) return false;
            next_pos = static_cast<size_t>(endp - text.c_str());
            return true;
        };
        // 1. Parse detailed C++ bucket objects ("buckets":[...])
        while (pos < text.size()) {
            uint64_t uh = 0, by = 0, hb = 0;
            size_t p1 = 0, p2 = 0, p3 = 0;
            if (!parse_u64_after("\"unix_hour\"", pos, uh, p1)) break;
            if (!parse_u64_after("\"bytes\"", p1, by, p2)) break;
            if (!parse_u64_after("\"hard_base_bytes\"", p2, hb, p3)) break;
            pos = p3;
            add_bucket(uh, by, hb);
        }
        // 2. Fallback: parse Python DailyTbwBudget dict format ("buckets":{"<unix_hour>":<bytes>,...})
        if (!loaded_any) {
            const size_t bk = text.find("\"buckets\"");
            if (bk != std::string::npos) {
                size_t sp = bk + 9;
                while (sp < text.size() && (text[sp] == ' ' || text[sp] == '\t' || text[sp] == '\r' || text[sp] == '\n')) ++sp;
                if (sp < text.size() && text[sp] == ':') {
                    ++sp;
                    while (sp < text.size() && (text[sp] == ' ' || text[sp] == '\t' || text[sp] == '\r' || text[sp] == '\n')) ++sp;
                }
                const size_t ob = (sp < text.size() && text[sp] == '{') ? sp : std::string::npos;
                const size_t cb = (ob != std::string::npos) ? text.find('}', ob + 1) : std::string::npos;
                if (ob != std::string::npos && cb != std::string::npos && cb > ob) {
                    size_t p = ob + 1;
                    while (p < cb) {
                        const size_t q1 = text.find('"', p);
                        if (q1 == std::string::npos || q1 >= cb) break;
                        const size_t q2 = text.find('"', q1 + 1);
                        if (q2 == std::string::npos || q2 >= cb) break;
                        char* endk = nullptr;
                        const uint64_t uh = std::strtoull(text.c_str() + q1 + 1, &endk, 10);
                        const size_t col = text.find(':', q2 + 1);
                        if (col == std::string::npos || col >= cb) break;
                        size_t vp = col + 1;
                        while (vp < cb && (text[vp] == ' ' || text[vp] == '\t')) ++vp;
                        char* endv = nullptr;
                        const uint64_t by = std::strtoull(text.c_str() + vp, &endv, 10);
                        if (endk != text.c_str() + q1 + 1 && endv != text.c_str() + vp) {
                            add_bucket(uh, by, 0ULL);
                        }
                        p = (endv != nullptr) ? static_cast<size_t>(endv - text.c_str()) : (col + 1);
                    }
                }
            }
        }
        return loaded_any;
    }
    bool prepare_periodic_persist(std::string& out_path, PersistSnapshot& out_snap, uint64_t now_s = 0) const noexcept {
        if (state_path_.empty()) return false;
        if (now_s == 0) now_s = FlatCacheRingTable::steady_seconds_now();
        if (last_persist_s_ == 0 || (now_s >= last_persist_s_ && (now_s - last_persist_s_) >= 300ULL)) {
            last_persist_s_ = now_s;
            out_path = state_path_;
            out_snap = capture_snapshot(now_s);
            return true;
        }
        return false;
    }
    void maybe_persist_state(uint64_t now_s = 0) const noexcept {
        std::string p;
        PersistSnapshot snap;
        if (prepare_periodic_persist(p, snap, now_s)) {
            (void) write_snapshot_file(p, snap);
        }
    }
#endif

    Regime regime(uint64_t now_s = 0) const noexcept {
#ifdef STRATA_Q4_OPT
        if (force_ram_only_active()) return Regime::Hard;
#endif
        const uint64_t used = rolling_24h_bytes(now_s);
        if (used >= cfg_.hard_bytes_per_day) return Regime::Hard;
        if (used >= cfg_.soft_bytes_per_day) return Regime::Soft;
        return Regime::Green;
    }

    uint64_t rolling_24h_bytes(uint64_t now_s = 0) const noexcept {
        if (now_s == 0) now_s = FlatCacheRingTable::steady_seconds_now();
        const uint64_t cur_hr = (now_s / 3600ULL) + kHourOffset;
        uint64_t sum = 0;
        for (size_t i = 0; i < 24; ++i) {
            if (cur_hr >= buckets_[i].hour && (cur_hr - buckets_[i].hour) < 24ULL) {
                sum += buckets_[i].bytes;
            }
        }
        return sum;
    }

    uint64_t rolling_24h_hard_base_bytes(uint64_t now_s = 0) const noexcept {
        if (now_s == 0) now_s = FlatCacheRingTable::steady_seconds_now();
        const uint64_t cur_hr = (now_s / 3600ULL) + kHourOffset;
        uint64_t sum = 0;
        for (size_t i = 0; i < 24; ++i) {
            if (cur_hr >= buckets_[i].hour && (cur_hr - buckets_[i].hour) < 24ULL) {
                sum += buckets_[i].hard_base_bytes;
            }
        }
        return sum;
    }

    bool allow_write(bool is_base, uint64_t tokens, uint16_t hits, uint64_t bytes, uint64_t now_s = 0) const noexcept {
#ifdef STRATA_Q4_OPT
        if (force_ram_only_active()) return false; // Watchdog force_ram_only: block 100% of NVMe writes (leaves AND bases, 0 B)
#endif
        if (now_s == 0) now_s = FlatCacheRingTable::steady_seconds_now();
        const Regime r = regime(now_s);
        if (is_base) {
            if (r == Regime::Hard) {
                return tokens >= cfg_.hard_base_min_tokens &&
                       (rolling_24h_hard_base_bytes(now_s) + bytes) <= cfg_.hard_base_trickle_per_day;
            }
            return tokens >= cfg_.base_min_tokens;
        }
        // Mutable session leaf:
        if (r == Regime::Hard) return false;
        if (r == Regime::Soft) {
            return tokens >= cfg_.leaf_min_tokens_soft && hits >= cfg_.leaf_min_hits_soft;
        }
        return tokens >= cfg_.leaf_min_tokens_green && hits >= cfg_.leaf_min_hits_green;
    }

    uint64_t soft_pace_delay_ms(bool is_base, uint64_t bytes, uint64_t now_s = 0) const noexcept {
        if (is_base || cfg_.soft_leaf_pace_bps == 0) return 0;
        if (regime(now_s) != Regime::Soft) return 0;
        return (bytes * 1000ULL) / cfg_.soft_leaf_pace_bps;
    }

    void record_write(uint64_t bytes, bool is_base, uint64_t now_s = 0) noexcept {
        if (now_s == 0) now_s = FlatCacheRingTable::steady_seconds_now();
        const bool in_hard = (regime(now_s) == Regime::Hard);
        const uint64_t cur_hr = (now_s / 3600ULL) + kHourOffset;
        auto& b = buckets_[cur_hr % 24ULL];
        if (b.hour != cur_hr) {
            b.hour = cur_hr;
#ifdef STRATA_Q4_OPT
            b.unix_hour = static_cast<uint64_t>(std::max<std::time_t>(0, std::time(nullptr))) / 3600ULL;
#endif
            b.bytes = 0;
            b.hard_base_bytes = 0;
        }
        b.bytes += bytes;
        if (is_base && in_hard) b.hard_base_bytes += bytes;
    }

private:
    static constexpr uint64_t kHourOffset = 24ULL;
    struct HourBucket {
        uint64_t hour = UINT64_MAX;
#ifdef STRATA_Q4_OPT
        uint64_t unix_hour = 0;
#endif
        uint64_t bytes = 0;
        uint64_t hard_base_bytes = 0;
    };
    Config cfg_;
    std::array<HourBucket, 24> buckets_{};
#ifdef STRATA_Q4_OPT
    std::string state_path_;
    std::string force_ram_only_path_ = "/run/nvme-tbw-watchdog/force_ram_only";
    mutable Regime last_logged_regime_ = Regime::Green;
    mutable uint64_t last_persist_s_ = 0;
    uint64_t reserved_bytes_ = 0;
    uint64_t paused_count_ = 0;
#endif
};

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
    /// #9744: cancel and reclaim a queued item matching `pred` immediately without waiting for unrelated in-flight writes.
    template <class Pred>
    std::optional<Item> take_queued_matching(Pred pred) {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = queue_.begin(); it != queue_.end(); ++it) {
            if (pred(*it)) {
                Item out = std::move(*it);
                queue_.erase(it);
                cv_.notify_all();
                return out;
            }
        }
        return std::nullopt;
    }
    /// #9744: wait ONLY while the currently in-flight item matches `pred` (never stall resuming C on unrelated write D).
    template <class Pred>
    bool wait_inflight_if(Pred pred) {
        std::unique_lock<std::mutex> lk(mu_);
        bool waited = false;
        while (!stop_ && busy_ && inflight_ && pred(*inflight_)) {
            waited = true;
            cv_.wait(lk);
        }
        return waited;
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

    static bool is_hex16(const std::string& s) {
        if (s.size() != 16) return false;
        for (unsigned char c : s) {
            if (!std::isxdigit(c)) return false;
        }
        return true;
    }

    static std::string normalize_compat_key(const std::string& raw) {
        if (!is_hex16(raw)) return {};
        std::string s = raw;
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    }

    bool open(const std::filesystem::path& root, std::string& error, size_t* cleaned_tmp = nullptr,
              const std::string& compat_key = {}, uint64_t model_fp = 0, uint64_t config_fp = 0) {
        if (cleaned_tmp) *cleaned_tmp = 0;
        if (root.empty()) { error = "empty NVMe persist directory"; return false; }
        const std::string ns = normalize_compat_key(compat_key);
        const std::filesystem::path eff_root = ns.empty() ? root : (root / ns);
        std::error_code ec;
        std::filesystem::create_directories(eff_root / "sessions", ec);
        if (ec) { error = "cannot create sessions dir: " + ec.message(); return false; }
        std::filesystem::create_directories(eff_root / "bases", ec);
        if (ec) { error = "cannot create bases dir: " + ec.message(); return false; }
        std::filesystem::create_directories(eff_root / "tmp", ec);
        if (ec) { error = "cannot create tmp dir: " + ec.message(); return false; }

        // Sweep ONLY active namespace's tmp/*.tmp orphans on startup; NEVER touch sessions/, bases/, or sibling namespaces.
        size_t swept = 0;
        for (std::filesystem::directory_iterator it(eff_root / "tmp", ec), end; !ec && it != end; it.increment(ec)) {
            if (it->is_regular_file(ec) && it->path().extension() == ".tmp") {
                std::error_code rec;
                if (std::filesystem::remove(it->path(), rec)) ++swept;
            }
        }
        if (cleaned_tmp) *cleaned_tmp = swept;
        base_root_ = root;
        compat_key_ = ns;
        root_ = eff_root;
        open_ = true;

        if (!ns.empty()) {
            const std::filesystem::path meta_p = eff_root / "compat_meta.json";
            const std::filesystem::path tmp_p = eff_root / "tmp" / ("compat_meta_" + std::to_string(
#if defined(_WIN32)
                0
#else
                static_cast<long>(::getpid())
#endif
            ) + ".tmp");
            if (std::FILE* fp = std::fopen(tmp_p.string().c_str(), "wb")) {
                const uint64_t now_unix = static_cast<uint64_t>(std::max<std::time_t>(0, std::time(nullptr)));
                std::fprintf(fp,
                             "{\"version\":1,\"compat_key\":\"%s\",\"model_fp\":\"0x%016llx\","
                             "\"config_fp\":\"0x%016llx\",\"updated_unix_s\":%llu}\n",
                             ns.c_str(),
                             static_cast<unsigned long long>(model_fp),
                             static_cast<unsigned long long>(config_fp),
                             static_cast<unsigned long long>(now_unix));
                const bool ok = (std::fflush(fp) == 0);
                std::fclose(fp);
                if (ok) {
                    std::error_code ren_ec;
                    std::filesystem::rename(tmp_p, meta_p, ren_ec);
                    if (ren_ec) { std::error_code rm_ec; std::filesystem::remove(tmp_p, rm_ec); }
                } else {
                    std::error_code rm_ec;
                    std::filesystem::remove(tmp_p, rm_ec);
                }
            }
        }
        return true;
    }

    // Close does NOT delete sessions/ or bases/ (cross-restart persistence).
    void close() { open_ = false; }
    bool is_open() const { return open_; }
    const std::filesystem::path& root() const { return root_; }
    const std::filesystem::path& base_root() const { return base_root_.empty() ? root_ : base_root_; }
    const std::string& compat_key() const { return compat_key_; }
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
    std::filesystem::path base_root_;
    std::filesystem::path root_;
    std::string compat_key_;
    bool open_ = false;
};

enum class HydratePollState { Pending, Ready, Failed, NotFound };

inline bool base_clone_direct_enabled() {
    const char* v = std::getenv("STRATA_BASE_CLONE_DIRECT");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline int clamp_prompt_cache_count(int count, bool direct_on, bool* clamped = nullptr) {
    if (clamped) *clamped = false;
    if (count < 0) count = 0;
    if (direct_on && count > 64) {
        if (clamped) *clamped = true;
        return 64;
    }
    return count;
}

inline size_t slot_unpinned_checkpoint_cap(int prompt_cache_count, bool direct_on) {
    return direct_on ? static_cast<size_t>(std::clamp(prompt_cache_count, 4, 64)) : 4u;
}


#ifdef STRATA_Q4_OPT
namespace spill_v2_detail {

inline std::array<uint8_t, 32> key_to_bytes32(const std::string& k) noexcept {
    std::array<uint8_t, 32> out{};
    if (k.size() == 64) {
        auto hex = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
            if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
            return -1;
        };
        bool ok = true;
        for (size_t i = 0; i < 32; ++i) {
            int hi = hex(k[2 * i]), lo = hex(k[2 * i + 1]);
            if (hi < 0 || lo < 0) { ok = false; break; }
            out[i] = static_cast<uint8_t>((hi << 4) | lo);
        }
        if (ok) return out;
    }
    uint64_t h1 = FlatCacheRingTable::hash_key(k);
    uint64_t h2 = FlatCacheRingTable::hash_key(k + "#1");
    uint64_t h3 = FlatCacheRingTable::hash_key(k + "#2");
    uint64_t h4 = FlatCacheRingTable::hash_key(k + "#3");
    std::memcpy(out.data() + 0,  &h1, 8);
    std::memcpy(out.data() + 8,  &h2, 8);
    std::memcpy(out.data() + 16, &h3, 8);
    std::memcpy(out.data() + 24, &h4, 8);
    return out;
}

inline bool gdn_layout_for(const SavedConversation& sc, size_t raw_gdn_bytes,
                           size_t& n_layers, size_t& s_floats, size_t& conv_floats) noexcept {
    const int64_t ssm_state = sc.geometry[3];
    const int64_t ssm_vh    = sc.geometry[5];
    const int64_t ssm_dconv = sc.geometry[6];
    const int64_t ssm_cch   = sc.geometry[7];
    if (ssm_state <= 0 || ssm_vh <= 0 || ssm_dconv <= 1 || ssm_cch <= 0) return false;
    s_floats = static_cast<size_t>(ssm_state) * static_cast<size_t>(ssm_vh) * static_cast<size_t>(ssm_state);
    conv_floats = static_cast<size_t>(ssm_cch) * static_cast<size_t>(ssm_dconv - 1);
    const size_t row_bytes = (s_floats + conv_floats) * sizeof(float);
    if (row_bytes == 0 || raw_gdn_bytes == 0 || (raw_gdn_bytes % row_bytes) != 0) return false;
    n_layers = raw_gdn_bytes / row_bytes;
    return n_layers > 0;
}

inline bool compress_gdn_bytes(const SavedConversation& sc, const std::vector<uint8_t>& raw_gdn,
                               GdnCompressMode mode, bool is_base, uint64_t session_hash,
                               uint64_t turn_seq, uint32_t layer_offset, size_t max_bytes,
                               std::vector<uint8_t>& out_blob, GdnCompressMode& out_mode, std::string& err) {
    out_mode = GdnCompressMode::None;
    if (mode == GdnCompressMode::None || raw_gdn.empty()) {
        out_blob = raw_gdn;
        return true;
    }
    size_t n_layers = 0, s_floats = 0, conv_floats = 0;
    if (!gdn_layout_for(sc, raw_gdn.size(), n_layers, s_floats, conv_floats)) {
        out_blob = raw_gdn;
        return true;
    }
    GdnCompressParams params{};
    params.mode = mode;
    params.use_stochastic_rounding = !is_base;
    params.session_hash = session_hash;
    params.turn_seq = turn_seq;
    params.layer_offset = layer_offset;
    params.max_output_bytes = max_bytes;
    GdnCompressedBlob blob;
    const bool force_lossless = (mode == GdnCompressMode::Fp32ExpSplitLz4);
    if (!gdn_compress_with_auto_fallback(reinterpret_cast<const float*>(raw_gdn.data()),
                                         n_layers, s_floats, conv_floats, params,
                                         force_lossless, blob, err)) {
        return false;
    }
    out_mode = blob.mode;
    out_blob = std::move(blob.data);
    return true;
}

inline bool is_gdn1_blob_for(const SavedConversation& sc, const std::vector<uint8_t>& buf) noexcept {
    if (buf.size() < 26) return false;
    uint32_t magic = 0;
    std::memcpy(&magic, buf.data(), 4);
    if (magic != GdnCompressedBlob::kMagic) return false;
    uint32_t nl = 0;
    uint64_t sf = 0, cf = 0;
    std::memcpy(&nl, buf.data() + 6, 4);
    std::memcpy(&sf, buf.data() + 10, 8);
    std::memcpy(&cf, buf.data() + 18, 8);
    const size_t expected_raw = static_cast<size_t>(nl) * static_cast<size_t>(sf + cf) * sizeof(float);
    size_t check_nl = 0, check_sf = 0, check_cf = 0;
    if (!gdn_layout_for(sc, expected_raw, check_nl, check_sf, check_cf)) return false;
    return check_nl == nl && check_sf == sf && check_cf == cf;
}

inline bool decompress_gdn_inplace(const SavedConversation& sc, std::vector<uint8_t>& gdn_buf, std::string& err) {
    if (!is_gdn1_blob_for(sc, gdn_buf)) return true;
    std::vector<float> fp32;
    GdnCompressMode mode = GdnCompressMode::None;
    if (!gdn_decompress_state(gdn_buf.data(), gdn_buf.size(), fp32, &mode, err)) {
        return false;
    }
    gdn_buf.resize(fp32.size() * sizeof(float));
    if (!fp32.empty()) std::memcpy(gdn_buf.data(), fp32.data(), gdn_buf.size());
    return true;
}

inline bool decompress_conv_gdn_inplace(SavedConversation& conv, std::string& err) {
    if (!decompress_gdn_inplace(conv, conv.live.gdn, err)) return false;
    for (auto& cp : conv.checkpoints) {
        if (!decompress_gdn_inplace(conv, cp.gdn, err)) return false;
    }
    for (auto& stg : conv.stage_images) {
        if (!decompress_conv_gdn_inplace(stg, err)) return false;
    }
    return true;
}

inline void append_u32(std::vector<uint8_t>& out, uint32_t v) {
    const size_t at = out.size(); out.resize(at + 4); std::memcpy(out.data() + at, &v, 4);
}
inline void append_u64(std::vector<uint8_t>& out, uint64_t v) {
    const size_t at = out.size(); out.resize(at + 8); std::memcpy(out.data() + at, &v, 8);
}
inline void append_i64(std::vector<uint8_t>& out, int64_t v) {
    const size_t at = out.size(); out.resize(at + 8); std::memcpy(out.data() + at, &v, 8);
}
inline void append_bytes(std::vector<uint8_t>& out, const void* p, size_t n) {
    append_u64(out, n);
    if (n) {
        const size_t at = out.size(); out.resize(at + n); std::memcpy(out.data() + at, p, n);
    }
}
inline bool read_u32(const uint8_t* p, size_t n, size_t& off, uint32_t& v) {
    if (off + 4 > n) return false;
    std::memcpy(&v, p + off, 4);
    off += 4;
    return true;
}
inline bool read_u64(const uint8_t* p, size_t n, size_t& off, uint64_t& v) {
    if (off + 8 > n) return false;
    std::memcpy(&v, p + off, 8);
    off += 8;
    return true;
}
inline bool read_i64(const uint8_t* p, size_t n, size_t& off, int64_t& v) {
    if (off + 8 > n) return false;
    std::memcpy(&v, p + off, 8);
    off += 8;
    return true;
}
inline bool read_vec_u8(const uint8_t* p, size_t n, size_t& off, std::vector<uint8_t>& v) {
    uint64_t len = 0;
    if (!read_u64(p, n, off, len) || off + len > n) return false;
    v.resize(static_cast<size_t>(len));
    if (len) std::memcpy(v.data(), p + off, static_cast<size_t>(len));
    off += static_cast<size_t>(len);
    return true;
}

inline void copy_buf_slice(const ConversationBuffer& src, size_t off, size_t len, uint8_t* dst) {
    if (len == 0) return;
    (void) src.visit(off, len, [&](const uint8_t* sp, size_t sn, size_t sat) {
        std::memcpy(dst + (sat - off), sp, sn);
        return true;
    });
}
inline bool write_buf_slice(ConversationBuffer& dst, size_t off, size_t len, const uint8_t* src) {
    if (len == 0) return true;
    if (off > dst.size() || len > dst.size() - off) return false;
    return dst.visit(off, len, [&](uint8_t* dp, size_t dn, size_t dat) {
        std::memcpy(dp, src + (dat - off), dn);
        return true;
    });
}

inline uint64_t tokens_prefix64_hash(const std::vector<int32_t>& ids) noexcept {
    const size_t n = std::min<size_t>(ids.size(), 64);
    if (n == 0) return 0;
    return session_hash64(ids.data(), n * sizeof(int32_t), 0x5354524154415036ULL);
}

inline uint64_t tokens_prefix_n_hash(const std::vector<int32_t>& ids, size_t n_toks) noexcept {
    if (n_toks == 0 || n_toks > ids.size()) return 0;
    return session_hash64(ids.data(), n_toks * sizeof(int32_t), 0x5354524154414350ULL);
}

struct DeltaSessionState {
    uint64_t commit_seq = 0;
    uint64_t committed_chunks = 0;
    uint64_t qsa_chunk_bytes = 0;
    uint32_t qsa_crc32c = 0;
    uint64_t prefix64_hash64 = 0;
    uint64_t committed_prefix_hash64 = 0;
    uint64_t slot_bytes = 0;
    uint32_t v3_flags = 0;
    bool is_v3 = false;
};

/// Select checkpoints retained inside Delta V3 .gdn.slots:
/// keep_unpinned_deepest <= 0: keep all.
/// keep_unpinned_deepest > 0: keep ALL pinned/turn_k_preserved checkpoints plus the N deepest unpinned checkpoints.
inline std::vector<size_t> select_delta_v3_checkpoint_indices(
    const std::vector<ConversationCheckpoint>& cps, int keep_unpinned_deepest) {
    std::vector<size_t> out;
    if (cps.empty()) return out;
    if (keep_unpinned_deepest <= 0) {
        out.resize(cps.size());
        for (size_t i = 0; i < cps.size(); ++i) out[i] = i;
        return out;
    }
    std::vector<uint8_t> keep(cps.size(), 0);
    std::vector<size_t> unpinned;
    unpinned.reserve(cps.size());
    for (size_t i = 0; i < cps.size(); ++i) {
        if (cps[i].pinned || cps[i].turn_k_preserved) keep[i] = 1;
        else unpinned.push_back(i);
    }
    std::sort(unpinned.begin(), unpinned.end(), [&](size_t a, size_t b) {
        const size_t sa = cps[a].ids_view().size();
        const size_t sb = cps[b].ids_view().size();
        if (sa != sb) return sa > sb;
        return a > b;
    });
    const size_t lim = std::min<size_t>(unpinned.size(), static_cast<size_t>(keep_unpinned_deepest));
    for (size_t k = 0; k < lim; ++k) keep[unpinned[k]] = 1;
    for (size_t i = 0; i < cps.size(); ++i) {
        if (keep[i]) out.push_back(i);
    }
    return out;
}

inline uint32_t infer_pooled_idx_block(uint64_t total_toks, int64_t pooled_rows, size_t pooled_bytes) noexcept {
    if (total_toks < kDeltaV2QsaChunkTokens || pooled_rows <= 0 || pooled_bytes == 0) return 0u;
    if ((pooled_bytes % static_cast<size_t>(pooled_rows)) != 0) return 0u;
    constexpr std::array<uint32_t, 7> kCandidates = {4u, 8u, 16u, 32u, 64u, 2u, 1u};
    // Exact snapshot layout (conversation_snapshot.cpp: pooled_rows == total_toks / idx_block + 1)
    for (uint32_t b : kCandidates) {
        if (static_cast<int64_t>(total_toks / b + 1ULL) == pooled_rows) return b;
    }
    // Synthetic fixture fallback (pooled_rows == total_toks / idx_block without trailing spare row)
    for (uint32_t b : kCandidates) {
        if (static_cast<int64_t>(total_toks / b) == pooled_rows) return b;
    }
    return 0u;
}

inline void serialize_checkpoint_meta_and_state(const ConversationCheckpoint& c, bool include_gdn, std::vector<uint8_t>& out) {
#ifdef STRATA_Q4_OPT
    const auto& c_ids = c.ids_view();
    const auto& c_imgs = c.imgs_view();
    const auto& c_gdn = c.gdn_view();
    const auto& c_ple = c.ple_view();
    const auto& c_tails = c.tails_view();
    const auto& c_dead = c.dead_view();
    const auto& c_bpos = c.block_pos_view();
    append_u64(out, c_ids.size());
    if (!c_ids.empty()) {
        const size_t at = out.size(); out.resize(at + c_ids.size() * sizeof(int32_t));
        std::memcpy(out.data() + at, c_ids.data(), c_ids.size() * sizeof(int32_t));
    }
    append_u64(out, c_imgs.size());
    for (const auto& im : c_imgs) { append_i64(out, im.start); append_u64(out, im.hash); }
    append_bytes(out, include_gdn ? c_gdn.data() : nullptr, include_gdn ? c_gdn.size() : 0);
    append_bytes(out, c_ple.data(), c_ple.size());
    append_bytes(out, c_tails.data(), c_tails.size());
    append_bytes(out, c_dead.data(), c_dead.size());
    append_bytes(out, c_bpos.data(), c_bpos.size());
#else
    append_u64(out, c.ids.size());
    if (!c.ids.empty()) {
        const size_t at = out.size(); out.resize(at + c.ids.size() * sizeof(int32_t));
        std::memcpy(out.data() + at, c.ids.data(), c.ids.size() * sizeof(int32_t));
    }
    append_u64(out, c.imgs.size());
    for (const auto& im : c.imgs) { append_i64(out, im.start); append_u64(out, im.hash); }
    append_bytes(out, include_gdn ? c.gdn.data() : nullptr, include_gdn ? c.gdn.size() : 0);
    append_bytes(out, c.ple.data(), c.ple.size());
    append_bytes(out, c.tails.data(), c.tails.size());
    append_bytes(out, c.dead.data(), c.dead.size());
    append_bytes(out, c.block_pos.data(), c.block_pos.size());
#endif
    append_u64(out, c.used);
}

inline bool deserialize_checkpoint_meta_and_state(const uint8_t* p, size_t n, size_t& off,
                                                  ConversationCheckpoint& c) {
    uint64_t nids = 0, nimgs = 0;
    if (!read_u64(p, n, off, nids) || off + nids * sizeof(int32_t) > n) return false;
    c.ids.resize(static_cast<size_t>(nids));
    if (nids) std::memcpy(c.ids.data(), p + off, static_cast<size_t>(nids) * sizeof(int32_t));
    off += static_cast<size_t>(nids) * sizeof(int32_t);
    if (!read_u64(p, n, off, nimgs)) return false;
    c.imgs.resize(static_cast<size_t>(nimgs));
    for (size_t i = 0; i < static_cast<size_t>(nimgs); ++i) {
        if (!read_i64(p, n, off, c.imgs[i].start) || !read_u64(p, n, off, c.imgs[i].hash)) return false;
    }
    if (!read_vec_u8(p, n, off, c.gdn) ||
        !read_vec_u8(p, n, off, c.ple) ||
        !read_vec_u8(p, n, off, c.tails) ||
        !read_vec_u8(p, n, off, c.dead) ||
        !read_vec_u8(p, n, off, c.block_pos) ||
        !read_u64(p, n, off, c.used)) return false;
    return true;
}

inline bool write_conversation_delta_v2(const std::string& base_prefix,
                                        const std::string& shard_lock_path,
                                        const SavedConversation& img,
                                        const SessionFileIdentity& id,
                                        const std::string& session_key,
                                        const std::string& parent_base_key,
                                        DeltaSessionState& st,
                                        std::atomic<bool>* cancel,
                                        std::atomic<bool>* cancel2,
                                        size_t& bytes_written,
                                        std::string& err,
                                        int64_t deadline_steady_ns = 0) {
    bytes_written = 0;
    const bool use_v3 = nvme_delta_v3_enabled();
    const uint64_t total_toks = img.live.ids.size();
    const uint64_t full_chunks = total_toks / kDeltaV2QsaChunkTokens;
    const uint64_t p64 = tokens_prefix64_hash(img.live.ids);
    const auto skey32 = key_to_bytes32(session_key);

    // Collect all stage pointers: [0] = img, [1..N] = img.stage_images
    std::vector<const SavedConversation*> stages;
    stages.reserve(1 + img.stage_images.size());
    stages.push_back(&img);
    for (const auto& s : img.stage_images) stages.push_back(&s);

    // Compute per-64-token QSA (+ chunked pooled indexer in V3) stride across all stages and KV layers
    size_t raw_chunk_bytes = 0;
    uint32_t inferred_idx_block = 0;
    bool any_pooled_chunked = false;
    struct KvStride {
        size_t k_per64 = 0, v_per64 = 0, ks_per64 = 0, vs_per64 = 0, pooled_per64 = 0;
        size_t k_tot = 0, v_tot = 0, ks_tot = 0, vs_tot = 0, pooled_tot = 0;
    };
    std::vector<std::vector<KvStride>> strides(stages.size());
    for (size_t si = 0; si < stages.size(); ++si) {
        strides[si].resize(stages[si]->kv.size());
        for (size_t li = 0; li < stages[si]->kv.size(); ++li) {
            const ConversationKv& kv = stages[si]->kv[li];
            KvStride& ks = strides[si][li];
            ks.k_tot = kv.k.size(); ks.v_tot = kv.v.size();
            ks.ks_tot = kv.k_scale.size(); ks.vs_tot = kv.v_scale.size();
            ks.pooled_tot = kv.pooled.size();
            if (kv.cells > 0 && full_chunks > 0 && static_cast<uint64_t>(kv.cells) >= full_chunks * kDeltaV2QsaChunkTokens) {
                ks.k_per64  = (ks.k_tot  / static_cast<size_t>(kv.cells)) * kDeltaV2QsaChunkTokens;
                ks.v_per64  = (ks.v_tot  / static_cast<size_t>(kv.cells)) * kDeltaV2QsaChunkTokens;
                ks.ks_per64 = (ks.ks_tot / static_cast<size_t>(kv.cells)) * kDeltaV2QsaChunkTokens;
                ks.vs_per64 = (ks.vs_tot / static_cast<size_t>(kv.cells)) * kDeltaV2QsaChunkTokens;
            }
            if (use_v3 && full_chunks > 0 && kv.pooled_rows > 0 && ks.pooled_tot > 0) {
                const uint32_t ib = infer_pooled_idx_block(total_toks, kv.pooled_rows, ks.pooled_tot);
                if (ib > 0) {
                    const size_t rows_per64 = static_cast<size_t>(kDeltaV2QsaChunkTokens / ib);
                    const size_t row_bytes = ks.pooled_tot / static_cast<size_t>(kv.pooled_rows);
                    if (full_chunks * rows_per64 <= static_cast<uint64_t>(kv.pooled_rows)) {
                        ks.pooled_per64 = rows_per64 * row_bytes;
                        if (inferred_idx_block == 0) inferred_idx_block = ib;
                        any_pooled_chunked = true;
                    }
                }
            }
            raw_chunk_bytes += ks.k_per64 + ks.v_per64 + ks.ks_per64 + ks.vs_per64 + ks.pooled_per64;
        }
    }
    const uint64_t aligned_chunk_bytes =
        raw_chunk_bytes > 0 ? delta_v2_detail::align_up_4k(raw_chunk_bytes) : kDeltaV2AlignBytes;
    const uint32_t qsa_flags = (use_v3 && any_pooled_chunked) ? kQsaDeltaFlagIncludesPooled : 0u;

    // On delta_sessions_ miss (e.g. after server restart), probe on-disk .gdn.slots so next_seq is
    // strictly > max on-disk commit_seq (preventing stale-slot resurrection), slot_bytes stays fixed,
    // and under Delta V3 we recover committed_chunks + qsa_crc32c for zero-rewrite append continuation!
    if (st.commit_seq == 0 || st.slot_bytes == 0) {
        PingPongGdnSlotHeader disk_hdr{};
        std::string probe_err;
        if (nvme_delta_v2_probe(base_prefix, 0, 0, nullptr, disk_hdr, probe_err,
                                nvme_delta_slot_bytes_default(), shard_lock_path)) {
            if (disk_hdr.commit_seq > st.commit_seq) st.commit_seq = disk_hdr.commit_seq;
            if (st.slot_bytes == 0 && disk_hdr.slot_bytes >= kDeltaV2SlotHeaderBytes * 2) {
                st.slot_bytes = disk_hdr.slot_bytes;
            }
            if (use_v3 && disk_hdr.version == 3u &&
                disk_hdr.model_fp == id.model && disk_hdr.config_fp == id.config &&
                disk_hdr.session_key == skey32 &&
                disk_hdr.prefix64_hash64 != 0 && disk_hdr.prefix64_hash64 == p64 &&
                disk_hdr.qsa_chunk_bytes == aligned_chunk_bytes &&
                disk_hdr.v3_flags == qsa_flags &&
                disk_hdr.committed_qsa_chunks <= full_chunks) {
                const uint64_t disk_comm_toks = disk_hdr.committed_qsa_chunks * kDeltaV2QsaChunkTokens;
                const bool full_prefix_ok = (disk_hdr.committed_qsa_chunks == 0) ||
                    (disk_hdr.committed_prefix_hash64 != 0 &&
                     disk_comm_toks <= img.live.ids.size() &&
                     tokens_prefix_n_hash(img.live.ids, static_cast<size_t>(disk_comm_toks)) ==
                         disk_hdr.committed_prefix_hash64);
                if (full_prefix_ok) {
                    st.committed_chunks = disk_hdr.committed_qsa_chunks;
                    st.qsa_chunk_bytes = disk_hdr.qsa_chunk_bytes;
                    st.qsa_crc32c = disk_hdr.qsa_crc32c;
                    st.prefix64_hash64 = disk_hdr.prefix64_hash64;
                    st.committed_prefix_hash64 = disk_hdr.committed_prefix_hash64;
                    st.v3_flags = disk_hdr.v3_flags;
                    st.is_v3 = true;
                }
            }
        }
    }

    // Reset delta baseline if format, geometry, pooled flags, prefix (including post-token-64 edits / <think> strip),
    // or rewind changed so stale chunks in .qsa.delta are NEVER silently kept.
    bool comm_prefix_matches = true;
    if (st.committed_chunks > 0) {
        const uint64_t prev_comm_toks = st.committed_chunks * kDeltaV2QsaChunkTokens;
        if (prev_comm_toks > img.live.ids.size() || st.committed_prefix_hash64 == 0 ||
            tokens_prefix_n_hash(img.live.ids, static_cast<size_t>(prev_comm_toks)) != st.committed_prefix_hash64) {
            comm_prefix_matches = false;
        }
    }
    if (st.committed_chunks > full_chunks || st.qsa_chunk_bytes != aligned_chunk_bytes ||
        (st.prefix64_hash64 != 0 && p64 != st.prefix64_hash64) ||
        !comm_prefix_matches ||
        st.is_v3 != use_v3 || st.v3_flags != qsa_flags) {
        st.committed_chunks = 0;
        st.qsa_crc32c = 0;
        st.committed_prefix_hash64 = 0;
    }

    // Streaming 4 MiB chunk packer callback: packs ONLY new 64-tok QSA (+ pooled in V3) chunks
    // [st.committed_chunks .. full_chunks) directly into O_DIRECT batch buffers (0 GiB flat copy!).
    auto pack_chunk = [&](uint64_t ci, uint8_t* dst, size_t chunk_bytes) -> bool {
        size_t at = 0;
        for (size_t si = 0; si < stages.size(); ++si) {
            for (size_t li = 0; li < stages[si]->kv.size(); ++li) {
                const ConversationKv& kv = stages[si]->kv[li];
                const KvStride& ks = strides[si][li];
                const size_t need = ks.k_per64 + ks.v_per64 + ks.ks_per64 + ks.vs_per64 + ks.pooled_per64;
                if (at + need > chunk_bytes) return false;
                copy_buf_slice(kv.k,       static_cast<size_t>(ci) * ks.k_per64,      ks.k_per64,      dst + at); at += ks.k_per64;
                copy_buf_slice(kv.v,       static_cast<size_t>(ci) * ks.v_per64,      ks.v_per64,      dst + at); at += ks.v_per64;
                copy_buf_slice(kv.k_scale, static_cast<size_t>(ci) * ks.ks_per64,     ks.ks_per64,     dst + at); at += ks.ks_per64;
                copy_buf_slice(kv.v_scale, static_cast<size_t>(ci) * ks.vs_per64,     ks.vs_per64,     dst + at); at += ks.vs_per64;
                if (ks.pooled_per64 > 0) {
                    copy_buf_slice(kv.pooled, static_cast<size_t>(ci) * ks.pooled_per64, ks.pooled_per64, dst + at);
                    at += ks.pooled_per64;
                }
            }
        }
        return true;
    };

    // Pack <64-tok QSA (+ <16-row pooled in V3) remainder tail across all stages & layers
    std::vector<uint8_t> qsa_tail;
    for (size_t si = 0; si < stages.size(); ++si) {
        for (size_t li = 0; li < stages[si]->kv.size(); ++li) {
            const ConversationKv& kv = stages[si]->kv[li];
            const KvStride& ks = strides[si][li];
            auto append_tail = [&](const ConversationBuffer& b, size_t per64) {
                const size_t covered = static_cast<size_t>(full_chunks) * per64;
                const size_t rem = b.size() > covered ? b.size() - covered : 0;
                append_u64(qsa_tail, rem);
                if (rem) {
                    const size_t at = qsa_tail.size();
                    qsa_tail.resize(at + rem);
                    copy_buf_slice(b, covered, rem, qsa_tail.data() + at);
                }
            };
            append_tail(kv.k, ks.k_per64);
            append_tail(kv.v, ks.v_per64);
            append_tail(kv.k_scale, ks.ks_per64);
            append_tail(kv.v_scale, ks.vs_per64);
            // Under V3, pooled_per64 > 0 moves immutable pooled rows into .qsa.delta and leaves only the tail!
            append_tail(kv.pooled, use_v3 ? ks.pooled_per64 : 0u);
        }
    }

    // Compress per-stage live GDN using gdn_compress_with_auto_fallback
    GdnCompressMode req_mode = gdn_park_compress_mode();
    if (req_mode == GdnCompressMode::None) req_mode = GdnCompressMode::Fp32ExpSplitLz4;
    const uint64_t shash = FlatCacheRingTable::hash_key(session_key);
    const uint64_t next_seq = st.commit_seq + 1;

    std::vector<uint8_t> gdn_payload;
    append_u32(gdn_payload, static_cast<uint32_t>(stages.size()));
    GdnCompressMode eff_mode = req_mode;
    uint32_t layer_off = 0;
    for (size_t si = 0; si < stages.size(); ++si) {
        std::vector<uint8_t> cblob;
        GdnCompressMode smode = GdnCompressMode::None;
        if (!compress_gdn_bytes(*stages[si], stages[si]->live.gdn, req_mode, false, shash, next_seq, layer_off,
                                0, cblob, smode, err)) {
            return false;
        }
        if (si == 0) eff_mode = smode;
        append_bytes(gdn_payload, cblob.data(), cblob.size());
        size_t nl = 0, sf = 0, cf = 0;
        if (gdn_layout_for(*stages[si], stages[si]->live.gdn.size(), nl, sf, cf)) layer_off += static_cast<uint32_t>(nl);
    }

    // Serialize per-stage metadata, idx tails, pruned checkpoints, and KV headers into idx_tail
    std::vector<uint8_t> idx_tail;
    append_u32(idx_tail, use_v3 ? 2u : 1u);  // schema version (1=V2, 2=V3 chunked pooled)
    append_u32(idx_tail, static_cast<uint32_t>(stages.size()));
    append_u64(idx_tail, p64);
    const int keep_ckpts = use_v3 ? nvme_delta_keep_ckpts() : 0;
    for (size_t si = 0; si < stages.size(); ++si) {
        const SavedConversation& sc = *stages[si];
        for (int64_t gv : sc.geometry) append_i64(idx_tail, gv);
        append_i64(idx_tail, sc.layer_lo);
        append_i64(idx_tail, sc.layer_hi);
        append_u32(idx_tail, sc.cvec ? 1u : 0u);
        if (use_v3) {
#ifdef STRATA_WITH_LOOP
            append_u64(idx_tail, sc.loop_key);
#else
            append_u64(idx_tail, 0ULL);
#endif
        }
        serialize_checkpoint_meta_and_state(sc.live, false, idx_tail);
        const std::vector<size_t> kept_cps = select_delta_v3_checkpoint_indices(sc.checkpoints, keep_ckpts);
        append_u32(idx_tail, static_cast<uint32_t>(kept_cps.size()));
        for (size_t cpi : kept_cps) {
            const auto& cp = sc.checkpoints[cpi];
            // Compress checkpoint GDN too when enabled
#ifdef STRATA_Q4_OPT
            if (cp.is_shared()) {
                const auto& cg_src = cp.gdn_view();
                if (!cg_src.empty()) {
                    std::vector<uint8_t> cg;
                    GdnCompressMode cm = GdnCompressMode::None;
                    if (compress_gdn_bytes(sc, cg_src, req_mode, false, shash, next_seq, 0, 0, cg, cm, err)) {
                        ConversationCheckpoint ctmp;
                        ctmp.ids = cp.ids_view();
                        ctmp.imgs = cp.imgs_view();
                        ctmp.gdn = std::move(cg);
                        ctmp.ple = cp.ple_view();
                        ctmp.tails = cp.tails_view();
                        ctmp.dead = cp.dead_view();
                        ctmp.block_pos = cp.block_pos_view();
                        ctmp.used = cp.used;
                        serialize_checkpoint_meta_and_state(ctmp, true, idx_tail);
                        continue;
                    }
                }
                serialize_checkpoint_meta_and_state(cp, true, idx_tail);
                continue;
            }
#endif
            ConversationCheckpoint ctmp = cp;
            if (!cp.gdn.empty()) {
                std::vector<uint8_t> cg;
                GdnCompressMode cm = GdnCompressMode::None;
                if (compress_gdn_bytes(sc, cp.gdn, req_mode, false, shash, next_seq, 0, 0, cg, cm, err)) {
                    ctmp.gdn = std::move(cg);
                }
            }
            serialize_checkpoint_meta_and_state(ctmp, true, idx_tail);
        }
        append_u32(idx_tail, static_cast<uint32_t>(sc.kv.size()));
        for (size_t li = 0; li < sc.kv.size(); ++li) {
            const ConversationKv& kv = sc.kv[li];
            const KvStride& ks = strides[si][li];
            append_i64(idx_tail, kv.format);
            append_i64(idx_tail, kv.cells);
            append_i64(idx_tail, kv.heads);
            append_i64(idx_tail, kv.head_dim);
            append_i64(idx_tail, kv.page_size);
            append_i64(idx_tail, kv.pooled_rows);
            append_i64(idx_tail, kv.idx_dim);
            append_u64(idx_tail, ks.k_tot);
            append_u64(idx_tail, ks.v_tot);
            append_u64(idx_tail, ks.ks_tot);
            append_u64(idx_tail, ks.vs_tot);
            append_u64(idx_tail, ks.k_per64);
            append_u64(idx_tail, ks.v_per64);
            append_u64(idx_tail, ks.ks_per64);
            append_u64(idx_tail, ks.vs_per64);
            if (use_v3) {
                append_u64(idx_tail, ks.pooled_tot);
                append_u64(idx_tail, ks.pooled_per64);
            }
        }
    }

    const size_t total_slot_payload =
        gdn_payload.size() + idx_tail.size() + qsa_tail.size() + img.live.ids.size() * sizeof(int32_t);
    uint64_t slot_bytes = (st.slot_bytes >= kDeltaV2SlotHeaderBytes * 2) ? st.slot_bytes : nvme_delta_slot_bytes_default();
    if (kDeltaV2SlotHeaderBytes + total_slot_payload > slot_bytes) {
        slot_bytes = delta_v2_detail::align_up_4k(kDeltaV2SlotHeaderBytes + total_slot_payload + (size_t(1) << 20));
    }

    const uint64_t new_committed_prefix_hash64 = (raw_chunk_bytes > 0 && full_chunks > 0)
        ? tokens_prefix_n_hash(img.live.ids, static_cast<size_t>(full_chunks * kDeltaV2QsaChunkTokens))
        : 0ULL;

    DeltaV2CommitResult cres{};
    for (int attempt = 0; attempt < 2; ++attempt) {
        const uint64_t n_new_chunks = (raw_chunk_bytes > 0 && full_chunks > st.committed_chunks)
            ? (full_chunks - st.committed_chunks) : 0ULL;
        DeltaV2CommitRequest req{};
        req.base_path_prefix = base_prefix;
        req.shard_lock_path = shard_lock_path;
        req.commit_seq = next_seq;
        req.t_leaf = total_toks;
        req.already_committed_chunks = st.committed_chunks;
        req.qsa_chunk_bytes = aligned_chunk_bytes;
        req.slot_bytes = slot_bytes;
        req.model_fp = id.model;
        req.config_fp = id.config;
        req.session_key = skey32;
        if (!parent_base_key.empty()) req.parent_base_key = key_to_bytes32(parent_base_key);
        req.gdn_mode = eff_mode;
        req.use_v3 = use_v3;
        req.qsa_flags = qsa_flags;
        req.prefix64_hash64 = p64;
        req.committed_prefix_hash64 = new_committed_prefix_hash64;
        req.idx_block = inferred_idx_block;
        req.v3_flags = qsa_flags;
        req.delta_chunk_count = n_new_chunks;
        if (n_new_chunks > 0) req.pack_delta_chunk = pack_chunk;
        req.gdn_payload = gdn_payload.data();
        req.gdn_payload_bytes = gdn_payload.size();
        req.idx_tail = idx_tail.data();
        req.idx_tail_bytes = idx_tail.size();
        req.qsa_tail = qsa_tail.data();
        req.qsa_tail_bytes = qsa_tail.size();
        req.token_ids = img.live.ids.data();
        req.token_count = img.live.ids.size();
        req.prev_qsa_crc32c = st.qsa_crc32c;
        req.has_prev_qsa_crc32c = true;
        req.cancel = cancel;
        req.cancel2 = cancel2;
        req.deadline_steady_ns = deadline_steady_ns;
        req.durable = true;

        cres = nvme_delta_v2_commit(req);
        if (cres.ok || cres.cancelled || st.committed_chunks == 0 || attempt == 1) break;
        // Existing .qsa.delta truncated or header-mismatched on append: fall back once to full rewrite.
        st.committed_chunks = 0;
        st.qsa_crc32c = 0;
        st.committed_prefix_hash64 = 0;
    }
    if (!cres.ok) {
        err = cres.error;
        return false;
    }
    st.commit_seq = next_seq;
    st.committed_chunks = st.committed_chunks + cres.qsa_chunks_appended;
    st.qsa_chunk_bytes = aligned_chunk_bytes;
    st.qsa_crc32c = cres.qsa_crc32c;
    st.prefix64_hash64 = p64;
    st.committed_prefix_hash64 = new_committed_prefix_hash64;
    st.slot_bytes = cres.slot_bytes_used ? cres.slot_bytes_used : slot_bytes;
    st.v3_flags = qsa_flags;
    st.is_v3 = use_v3;
    bytes_written = static_cast<size_t>(cres.bytes_written_qsa + cres.bytes_written_gdn);
    return true;
}

inline bool read_conversation_delta_v2(const std::string& base_prefix,
                                       const std::string& shard_lock_path,
                                       const SessionFileIdentity& id,
                                       const std::string& session_key,
                                       const SessionV2ReadOptions& ro,
                                       SavedConversation& out,
                                       size_t& bytes_read,
                                       std::string& err,
                                       DeltaSessionState* out_state = nullptr,
                                       bool* out_compat_mismatch = nullptr) {
    bytes_read = 0;
    if (out_compat_mismatch) *out_compat_mismatch = false;
    try {
    const auto skey32 = key_to_bytes32(session_key);

    struct KvSpec {
        size_t k_tot = 0, v_tot = 0, ks_tot = 0, vs_tot = 0, pooled_tot = 0;
        size_t k_per64 = 0, v_per64 = 0, ks_per64 = 0, vs_per64 = 0, pooled_per64 = 0;
    };
    uint32_t schema = 0, n_stages = 0;
    uint64_t p64 = 0;
    std::vector<std::vector<KvSpec>> specs;
    std::string cb_err;

    auto on_meta_ready = [&](const DeltaV2RestoreResult& r) -> bool {
        if (ro.expect_seq >= 0 && static_cast<int64_t>(r.t_leaf) != ro.expect_seq) {
            cb_err = "nvme_delta_v2_restore: expect_seq mismatch";
            return false;
        }
        const uint8_t* ip = r.idx_tail.data();
        const size_t in = r.idx_tail.size();
        size_t ioff = 0;
        if (!read_u32(ip, in, ioff, schema) || (schema != 1u && schema != 2u) ||
            !read_u32(ip, in, ioff, n_stages) || n_stages == 0 || n_stages > 64u ||
            !read_u64(ip, in, ioff, p64)) {
            cb_err = "nvme_delta_v2_restore: corrupt idx_tail header";
            return false;
        }
        if (ro.expect_prefix_hash64 != 0 && p64 != 0 && p64 != ro.expect_prefix_hash64) {
            cb_err = "nvme_delta_v2_restore: prefix64 mismatch";
            return false;
        }
        const uint8_t* gp = r.gdn_payload.data();
        const size_t gn = r.gdn_payload.size();
        size_t goff = 0;
        uint32_t g_stages = 0;
        if (!read_u32(gp, gn, goff, g_stages) || g_stages != n_stages) {
            cb_err = "nvme_delta_v2_restore: gdn_payload stage count mismatch";
            return false;
        }

        out = SavedConversation{};
        out.stage_images.resize(n_stages - 1);
        specs.assign(n_stages, {});

        for (uint32_t si = 0; si < n_stages; ++si) {
            SavedConversation& sc = (si == 0) ? out : out.stage_images[si - 1];
            for (int64_t& gv : sc.geometry) {
                if (!read_i64(ip, in, ioff, gv)) { cb_err = "corrupt geometry"; return false; }
            }
            uint32_t cvec_u = 0;
            if (!read_i64(ip, in, ioff, sc.layer_lo) || !read_i64(ip, in, ioff, sc.layer_hi) ||
                !read_u32(ip, in, ioff, cvec_u)) {
                cb_err = "corrupt stage header";
                return false;
            }
            sc.cvec = (cvec_u != 0);
            if (schema == 2u) {
                uint64_t lkey = 0;
                if (!read_u64(ip, in, ioff, lkey)) { cb_err = "corrupt stage loop_key"; return false; }
#ifdef STRATA_WITH_LOOP
                sc.loop_key = lkey;
#else
                (void) lkey;
#endif
            }
            if (!deserialize_checkpoint_meta_and_state(ip, in, ioff, sc.live)) {
                cb_err = "corrupt live checkpoint";
                return false;
            }
            if (!read_vec_u8(gp, gn, goff, sc.live.gdn) || !decompress_gdn_inplace(sc, sc.live.gdn, cb_err)) {
                return false;
            }
            uint32_t ncp = 0;
            if (!read_u32(ip, in, ioff, ncp) || ncp > 4096u) { cb_err = "corrupt checkpoint count"; return false; }
            sc.checkpoints.resize(ncp);
            for (uint32_t ci = 0; ci < ncp; ++ci) {
                if (!deserialize_checkpoint_meta_and_state(ip, in, ioff, sc.checkpoints[ci]) ||
                    !decompress_gdn_inplace(sc, sc.checkpoints[ci].gdn, cb_err)) {
                    return false;
                }
            }
            uint32_t nkv = 0;
            if (!read_u32(ip, in, ioff, nkv) || nkv > 1024u) { cb_err = "corrupt kv count"; return false; }
            sc.kv.resize(nkv);
            specs[si].resize(nkv);
            for (uint32_t li = 0; li < nkv; ++li) {
                ConversationKv& kv = sc.kv[li];
                KvSpec& sp = specs[si][li];
                int64_t fmt = 0;
                uint64_t kt = 0, vt = 0, kst = 0, vst = 0, kp = 0, vp = 0, ksp = 0, vsp = 0;
                uint64_t pt = 0, pp = 0;
                if (!read_i64(ip, in, ioff, fmt) || !read_i64(ip, in, ioff, kv.cells) ||
                    !read_i64(ip, in, ioff, kv.heads) || !read_i64(ip, in, ioff, kv.head_dim) ||
                    !read_i64(ip, in, ioff, kv.page_size) || !read_i64(ip, in, ioff, kv.pooled_rows) ||
                    !read_i64(ip, in, ioff, kv.idx_dim) ||
                    !read_u64(ip, in, ioff, kt) || !read_u64(ip, in, ioff, vt) ||
                    !read_u64(ip, in, ioff, kst) || !read_u64(ip, in, ioff, vst) ||
                    !read_u64(ip, in, ioff, kp) || !read_u64(ip, in, ioff, vp) ||
                    !read_u64(ip, in, ioff, ksp) || !read_u64(ip, in, ioff, vsp)) {
                    cb_err = "corrupt kv header";
                    return false;
                }
                if (schema == 2u) {
                    if (!read_u64(ip, in, ioff, pt) || !read_u64(ip, in, ioff, pp)) {
                        cb_err = "corrupt v3 pooled kv header";
                        return false;
                    }
                }
                constexpr uint64_t kMaxSingleKvBuf = uint64_t(16) << 30;
                if (kt > kMaxSingleKvBuf || vt > kMaxSingleKvBuf || kst > kMaxSingleKvBuf ||
                    vst > kMaxSingleKvBuf || pt > kMaxSingleKvBuf) {
                    cb_err = "corrupt kv buffer size exceeds limit";
                    return false;
                }
                auto fits_chunks = [&](uint64_t per64, uint64_t tot) -> bool {
                    if (per64 == 0 || r.committed_qsa_chunks == 0) return true;
                    return r.committed_qsa_chunks <= tot / per64;
                };
                if (!fits_chunks(kp, kt) || !fits_chunks(vp, vt) ||
                    !fits_chunks(ksp, kst) || !fits_chunks(vsp, vst) ||
                    (schema == 2u && !fits_chunks(pp, pt))) {
                    cb_err = "corrupt kv chunk stride exceeds buffer size";
                    return false;
                }
                kv.format = static_cast<int>(fmt);
                sp = {static_cast<size_t>(kt), static_cast<size_t>(vt), static_cast<size_t>(kst),
                      static_cast<size_t>(vst), static_cast<size_t>(pt),
                      static_cast<size_t>(kp), static_cast<size_t>(vp), static_cast<size_t>(ksp),
                      static_cast<size_t>(vsp), static_cast<size_t>(pp)};
                kv.k.resize_for_overwrite(sp.k_tot);
                kv.v.resize_for_overwrite(sp.v_tot);
                kv.k_scale.resize_for_overwrite(sp.ks_tot);
                kv.v_scale.resize_for_overwrite(sp.vs_tot);
                if (schema == 2u) kv.pooled.resize_for_overwrite(sp.pooled_tot);
            }
        }
        return true;
    };

    auto on_qsa_chunk = [&](uint64_t ci, const uint8_t* src, size_t chunk_bytes) -> bool {
        size_t at = 0;
        for (uint32_t si = 0; si < n_stages; ++si) {
            SavedConversation& sc = (si == 0) ? out : out.stage_images[si - 1];
            for (size_t li = 0; li < sc.kv.size(); ++li) {
                const KvSpec& sp = specs[si][li];
                ConversationKv& kv = sc.kv[li];
                const size_t need = sp.k_per64 + sp.v_per64 + sp.ks_per64 + sp.vs_per64 + sp.pooled_per64;
                if (need < sp.k_per64 || at > chunk_bytes || need > chunk_bytes - at) {
                    cb_err = "corrupt qsa chunk stride";
                    return false;
                }
                auto put_chunk = [&](ConversationBuffer& buf, size_t per64) -> bool {
                    if (per64 == 0) return true;
                    if (ci > buf.size() / per64) return false;
                    const size_t off = static_cast<size_t>(ci) * per64;
                    if (!write_buf_slice(buf, off, per64, src + at)) return false;
                    at += per64;
                    return true;
                };
                if (!put_chunk(kv.k, sp.k_per64) ||
                    !put_chunk(kv.v, sp.v_per64) ||
                    !put_chunk(kv.k_scale, sp.ks_per64) ||
                    !put_chunk(kv.v_scale, sp.vs_per64) ||
                    (sp.pooled_per64 > 0 && !put_chunk(kv.pooled, sp.pooled_per64))) {
                    cb_err = "corrupt qsa chunk write bounds";
                    return false;
                }
            }
        }
        return true;
    };

    DeltaV2RestoreResult r = nvme_delta_v2_restore(
        base_prefix, id.model, id.config, &skey32, nvme_delta_slot_bytes_default(),
        ro.cancel, shard_lock_path, on_meta_ready, on_qsa_chunk);
    if (!r.ok) {
        out = SavedConversation{};
        if (out_compat_mismatch) *out_compat_mismatch = r.compat_mismatch;
        err = !cb_err.empty() ? cb_err : r.error;
        return false;
    }
    bytes_read = static_cast<size_t>(r.bytes_read);

    // Unpack <64-tok QSA remainder tail + pooled remainder rows
    const uint8_t* qp = r.qsa_tail.data();
    const size_t qn = r.qsa_tail.size();
    size_t qoff = 0;
    for (uint32_t si = 0; si < n_stages; ++si) {
        SavedConversation& sc = (si == 0) ? out : out.stage_images[si - 1];
        for (size_t li = 0; li < sc.kv.size(); ++li) {
            const KvSpec& sp = specs[si][li];
            ConversationKv& kv = sc.kv[li];
            auto read_tail = [&](ConversationBuffer& b, size_t per64) -> bool {
                uint64_t rem = 0;
                if (!read_u64(qp, qn, qoff, rem) || rem > qn - qoff) return false;
                if (per64 > 0 && r.committed_qsa_chunks > b.size() / per64) return false;
                const size_t covered = static_cast<size_t>(r.committed_qsa_chunks) * per64;
                if (rem > b.size() - covered) return false;
                if (!write_buf_slice(b, covered, static_cast<size_t>(rem), qp + qoff)) return false;
                qoff += static_cast<size_t>(rem);
                return true;
            };
            if (!read_tail(kv.k, sp.k_per64) || !read_tail(kv.v, sp.v_per64) ||
                !read_tail(kv.k_scale, sp.ks_per64) || !read_tail(kv.v_scale, sp.vs_per64)) {
                out = SavedConversation{};
                err = "corrupt qsa_tail";
                return false;
            }
            if (schema == 2u) {
                if (!read_tail(kv.pooled, sp.pooled_per64)) {
                    out = SavedConversation{};
                    err = "corrupt v3 pooled tail";
                    return false;
                }
            } else {
                uint64_t plen = 0;
                if (!read_u64(qp, qn, qoff, plen) || plen > qn - qoff) {
                    out = SavedConversation{};
                    err = "corrupt pooled tail";
                    return false;
                }
                kv.pooled.resize_for_overwrite(static_cast<size_t>(plen));
                if (!write_buf_slice(kv.pooled, 0, static_cast<size_t>(plen), qp + qoff)) {
                    out = SavedConversation{};
                    err = "corrupt pooled tail write";
                    return false;
                }
                qoff += static_cast<size_t>(plen);
            }
        }
    }
    if (out_state != nullptr) {
        out_state->commit_seq = r.commit_seq;
        out_state->committed_chunks = r.committed_qsa_chunks;
        out_state->qsa_chunk_bytes = r.qsa_chunk_bytes;
        out_state->qsa_crc32c = r.qsa_crc32c;
        out_state->prefix64_hash64 = p64;
        uint64_t comm_p = r.committed_prefix_hash64;
        if (comm_p == 0 && r.committed_qsa_chunks > 0) {
            comm_p = tokens_prefix_n_hash(out.live.ids, static_cast<size_t>(r.committed_qsa_chunks * kDeltaV2QsaChunkTokens));
        }
        out_state->committed_prefix_hash64 = comm_p;
        out_state->slot_bytes = r.slot_bytes;
        out_state->v3_flags = r.v3_flags;
        out_state->is_v3 = (r.format_version >= 3u);
    }
    return true;
    } catch (const std::bad_alloc&) {
        out = SavedConversation{};
        err = "nvme_delta_v2_restore: host allocation failed";
        return false;
    }
}

}  // namespace spill_v2_detail
#endif

#ifdef STRATA_Q4_OPT
struct SessionState;
struct ModelGeometry;
struct QsaState;

inline bool nvme_stream_hydrate_enabled() noexcept {
    const char* v = std::getenv("STRATA_NVME_STREAM_HYDRATE");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

struct StreamHydrateHostPinHooks {
    bool (*register_portable)(void* ptr, size_t bytes) = nullptr;
    void (*unregister)(void* ptr) = nullptr;
};

inline StreamHydrateHostPinHooks& stream_hydrate_host_pin_hooks() noexcept {
    static StreamHydrateHostPinHooks hooks{};
    return hooks;
}

/// Double-buffered 2 x 64 MiB (configurable) O_DIRECT-safe pinned host ring.
/// Allocates via posix_memalign(2 MiB), pre-faults every page via memset() BEFORE cudaHostRegisterPortable()
/// so Linux ext4 O_DIRECT pin_user_pages_fast() always succeeds with zero NVIDIA VM_PFNMAP faults.
class StreamDirectSlabRing {
public:
    static constexpr size_t kDefaultSlabBytes = size_t(64) << 20;
    static constexpr size_t kAlignBytes = size_t(2) << 20;
    static constexpr size_t kDirectBlock = 4096u;

    explicit StreamDirectSlabRing(size_t slab_bytes = kDefaultSlabBytes) noexcept
        : slab_bytes_(align_slab(slab_bytes)) {}

    ~StreamDirectSlabRing() { release(); }

    StreamDirectSlabRing(const StreamDirectSlabRing&) = delete;
    StreamDirectSlabRing& operator=(const StreamDirectSlabRing&) = delete;

    bool init(std::string& err) {
        if (slabs_[0] != nullptr && slabs_[1] != nullptr) return true;
        release();
        auto& hooks = stream_hydrate_host_pin_hooks();
        for (int i = 0; i < 2; ++i) {
            void* p = nullptr;
#if defined(_WIN32)
            p = ::_aligned_malloc(slab_bytes_, kDirectBlock);
            if (!p) { release(); err = "stream hydrate: aligned alloc failed"; return false; }
#else
            const size_t align = (slab_bytes_ >= kAlignBytes) ? kAlignBytes : kDirectBlock;
            if (::posix_memalign(&p, align, slab_bytes_) != 0 || !p) {
                if (align != kDirectBlock && ::posix_memalign(&p, kDirectBlock, slab_bytes_) != 0) p = nullptr;
                if (!p) { release(); err = "stream hydrate: posix_memalign failed"; return false; }
            }
#endif
            // Mandatory pre-fault BEFORE cudaHostRegister(..., cudaHostRegisterPortable)!
            std::memset(p, 0, slab_bytes_);
            slabs_[i] = static_cast<uint8_t*>(p);
            if (hooks.register_portable != nullptr) {
                cuda_pinned_[i] = hooks.register_portable(p, slab_bytes_);
            }
        }
        return true;
    }

    void release() noexcept {
        auto& hooks = stream_hydrate_host_pin_hooks();
        for (int i = 0; i < 2; ++i) {
            if (slabs_[i] != nullptr) {
                if (cuda_pinned_[i] && hooks.unregister != nullptr) {
                    hooks.unregister(slabs_[i]);
                }
                cuda_pinned_[i] = false;
#if defined(_WIN32)
                ::_aligned_free(slabs_[i]);
#else
                std::free(slabs_[i]);
#endif
                slabs_[i] = nullptr;
            }
        }
    }

    uint8_t* slab(int idx) noexcept { return slabs_[idx & 1]; }
    const uint8_t* slab(int idx) const noexcept { return slabs_[idx & 1]; }
    size_t slab_bytes() const noexcept { return slab_bytes_; }
    size_t total_ring_bytes() const noexcept { return (slabs_[0] ? slab_bytes_ : 0) + (slabs_[1] ? slab_bytes_ : 0); }
    bool all_cuda_pinned() const noexcept { return cuda_pinned_[0] && cuda_pinned_[1]; }

private:
    static size_t align_slab(size_t n) noexcept {
        if (n < 16384u) n = 16384u;
        return ((n + kDirectBlock - 1u) / kDirectBlock) * kDirectBlock;
    }
    size_t slab_bytes_ = kDefaultSlabBytes;
    uint8_t* slabs_[2] = {nullptr, nullptr};
    bool cuda_pinned_[2] = {false, false};
};

namespace stream_hydrate_detail {

struct DirectRoFile {
    int fd = -1;
    bool used_direct = false;
    uint64_t file_size = 0;
    std::string path;

    ~DirectRoFile() { close_fd(); }
    DirectRoFile() = default;
    DirectRoFile(const DirectRoFile&) = delete;
    DirectRoFile& operator=(const DirectRoFile&) = delete;

    void close_fd() noexcept {
#if !defined(_WIN32)
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
    }

    bool open(const std::string& p, std::string& err) {
        close_fd();
        path = p;
#if defined(_WIN32)
        err = "stream hydrate requires POSIX";
        return false;
#else
        used_direct = false;
#ifdef O_DIRECT
        fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd >= 0) {
            used_direct = true;
        } else if (errno == EINVAL || errno == EOPNOTSUPP || errno == EPERM) {
            // Auto-fallback off O_DIRECT on tmpfs / non-DIO filesystems.
            fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            used_direct = false;
        }
#else
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
#endif
        if (fd < 0) {
            err = std::string("stream hydrate open failed: ") + std::strerror(errno);
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            close_fd();
            err = "stream hydrate: not a regular file";
            return false;
        }
        file_size = static_cast<uint64_t>(st.st_size);
        return true;
#endif
    }

    bool reopen_buffered(std::string& err) {
#if defined(_WIN32)
        err = "stream hydrate requires POSIX";
        return false;
#else
        close_fd();
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        used_direct = false;
        if (fd < 0) {
            err = std::string("stream hydrate buffered reopen failed: ") + std::strerror(errno);
            return false;
        }
        return true;
#endif
    }

    /// 3-way 4096-aligned O_DIRECT pread into `slab` (slab_bytes multiple of 4096, 4096-aligned ptr)
    /// with sub-slicing via `out_lead` and seamless EINVAL fallback to buffered O_RDONLY.
    bool pread_aligned(uint8_t* slab, size_t slab_bytes, uint64_t file_off, size_t want_len,
                       size_t& out_lead, size_t& out_got, std::string& err) {
        out_lead = 0;
        out_got = 0;
        if (want_len == 0) return true;
#if defined(_WIN32)
        (void) slab; (void) slab_bytes; (void) file_off;
        err = "stream hydrate requires POSIX";
        return false;
#else
        if (!slab || slab_bytes < 8192u) { err = "stream hydrate: invalid slab"; return false; }
        const uint64_t aligned_off = file_off & ~uint64_t(4095);
        const size_t lead = static_cast<size_t>(file_off - aligned_off);
        const size_t max_payload = slab_bytes - lead;
        const size_t clamped_want = std::min(want_len, max_payload);
        const size_t aligned_len = ((lead + clamped_want + 4095u) / 4096u) * 4096u;
        if (aligned_len > slab_bytes) {
            err = "stream hydrate: aligned read exceeds slab";
            return false;
        }
        size_t total = 0;
        while (total < lead + clamped_want) {
            const size_t rem = aligned_len - total;
            const ssize_t r = ::pread(fd, slab + total, rem, static_cast<off_t>(aligned_off + total));
            if (r < 0) {
                if (errno == EINTR) continue;
                if (errno == EINVAL && used_direct) {
                    if (!reopen_buffered(err)) return false;
                    total = 0;
                    continue;
                }
                err = std::string("stream hydrate pread failed: ") + std::strerror(errno);
                return false;
            }
            if (r == 0) break;
            total += static_cast<size_t>(r);
            strata::core::progress_beat();
        }
        if (total < lead + clamped_want) {
            err = "stream hydrate: short read before EOF";
            return false;
        }
        out_lead = lead;
        out_got = clamped_want;
        return true;
#endif
    }
};

struct BufReader {
    const uint8_t* p = nullptr;
    size_t n = 0;
    size_t pos = 0;
    std::string& err;
    bool need(size_t k) {
        if (k > n - pos) { err = "stream hydrate v2: truncated metadata"; return false; }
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
        if (cnt > limit || cnt > (n - pos) / sizeof(int32_t)) { err = "stream hydrate v2: token count exceeds limit"; return false; }
        v.resize(static_cast<size_t>(cnt));
        return raw(v.data(), static_cast<size_t>(cnt) * sizeof(int32_t));
    }
    bool imgs(std::vector<ConversationImageKey>& v, uint64_t limit) {
        uint64_t cnt = 0;
        if (!u64(cnt)) return false;
        if (cnt > limit || cnt > (n - pos) / 16) { err = "stream hydrate v2: image count exceeds limit"; return false; }
        v.resize(static_cast<size_t>(cnt));
        for (auto& k : v) if (!i64(k.start) || !u64(k.hash)) return false;
        return true;
    }
};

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

inline bool is_draft_kv_meta(const StageMetaDesc& sd, size_t idx) noexcept {
    if (sd.kv.size() <= 1 || idx + 1 != sd.kv.size()) return false;
    return sd.kv[0].idx_dim > 0 && sd.kv[idx].idx_dim == 0;
}

inline bool hex_decode_32(const std::string& hex, std::array<uint8_t, 32>& out) noexcept {
    if (hex.size() != 64) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        const int hi = nib(hex[2 * i]), lo = nib(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

inline bool parse_stage_meta(BufReader& rd, std::vector<StageMetaDesc>& out, const SessionReadLimits& limits,
                             std::string& error) {
    uint32_t n_stages = 0;
    if (!rd.u32(n_stages)) return false;
    if (n_stages == 0 || n_stages > 64) { error = "stream hydrate v2: invalid stage count"; return false; }
    if (!limits.stage_limits.empty() && n_stages != limits.stage_limits.size()) {
        error = "stream hydrate v2: stage count mismatch";
        return false;
    }
    out.resize(n_stages);
    auto read_cp = [&](StageMetaDesc::CpMeta& m, const std::array<uint64_t, 5>& max_state) -> bool {
        uint8_t pin = 0;
        if (!rd.i32s(m.ids, limits.max_tokens) || !rd.imgs(m.imgs, limits.max_tokens) ||
            !rd.u64(m.used) || !rd.u8(pin) ||
            !rd.u64(m.gdn_sz) || !rd.u64(m.ple_sz) || !rd.u64(m.tails_sz) ||
            !rd.u64(m.dead_sz) || !rd.u64(m.block_pos_sz) || !rd.u64(m.dead_fp16_elems)) return false;
        m.pinned = pin != 0;
        if (m.gdn_sz > max_state[0] || m.ple_sz > max_state[1] ||
            m.tails_sz > max_state[2] || m.dead_sz > max_state[3] ||
            m.block_pos_sz > max_state[4] || m.dead_fp16_elems > max_state[3]) {
            error = "stream hydrate v2: checkpoint state exceeds limit";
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
            error = "stream hydrate v2: model geometry mismatch";
            return false;
        }
        uint8_t cv = 0;
        if (!rd.i64(d.layer_lo) || !rd.i64(d.layer_hi) || !rd.u8(cv)) return false;
        if (check_stage && st_range && (st_range->first != d.layer_lo || st_range->second != d.layer_hi)) {
            error = "stream hydrate v2: layer range mismatch";
            return false;
        }
        d.cvec = cv != 0;
        if (!read_cp(d.live, st_state)) return false;
        uint64_t n_ck = 0;
        if (!rd.u64(n_ck) || n_ck > limits.max_checkpoints || n_ck > 65536) {
            error = "stream hydrate v2: checkpoint count exceeds limit";
            return false;
        }
        d.checkpoints.resize(static_cast<size_t>(n_ck));
        for (size_t i = 0; i < static_cast<size_t>(n_ck); ++i) if (!read_cp(d.checkpoints[i], st_state)) return false;
        uint64_t n_kv = 0;
        if (!rd.u64(n_kv) || n_kv > st_kv_layers || n_kv > 4096) {
            error = "stream hydrate v2: K/V layer count exceeds limit";
            return false;
        }
        d.kv.resize(static_cast<size_t>(n_kv));
        for (size_t l = 0; l < static_cast<size_t>(n_kv); ++l) {
            auto& km = d.kv[l];
            if (!rd.i64(km.format) || !rd.i64(km.cells) || !rd.i64(km.heads) || !rd.i64(km.head_dim) ||
                !rd.i64(km.page_size) || !rd.i64(km.pooled_rows) || !rd.i64(km.idx_dim)) return false;
            for (size_t part = 0; part < 5; ++part) {
                if (!rd.u64(km.sizes[part])) return false;
                if (check_stage && l < st_kv_bytes.size() && km.sizes[part] > st_kv_bytes[l][part]) {
                    error = "stream hydrate v2: K/V buffer exceeds limit";
                    return false;
                }
            }
        }
    }
    return true;
}

enum class StreamSpanKind : uint8_t {
    HostVec = 0,
    KvPart  = 1,
    Discard = 2,
};

struct StreamSpan {
    uint64_t pay_off = 0;
    uint64_t len = 0;
    StreamSpanKind kind = StreamSpanKind::Discard;
    uint32_t stage = 0;
    uint32_t layer = 0;
    uint32_t part = 0;        // 0=k,1=v,2=k_scale,3=v_scale,4=pooled
    bool is_draft = false;
    bool ends_stage_state = false;
    uint8_t* host_dst = nullptr;
};

struct StreamReadCallbacks {
    // Called after TokenIds + StageMeta are parsed and validated; returns false to abort.
    std::function<bool(const std::vector<int32_t>& top_ids,
                       const std::vector<StageMetaDesc>& stage_descs,
                       std::vector<SavedConversation>& stage_states,
                       std::string& err)> on_meta_ready;
    // Called right before slab_idx (0 or 1) is overwritten by the next pread (cudaEventSynchronize across all 4 GPUs).
    std::function<bool(int slab_idx, std::string& err)> on_before_reuse_slab;
    // Called as soon as a stage's TailState + GdnState finish streaming (for immediate async GDN H2D).
    std::function<bool(size_t stage_idx, SavedConversation& stg, std::string& err)> on_stage_state_ready;
    // Called for every KV/Idx/Mtp slice living directly inside the pinned ring slab `slab_idx`.
    std::function<bool(int slab_idx, uint32_t stage_idx, uint32_t layer_idx, uint32_t part_idx,
                       bool is_draft, uint64_t logical_off, const uint8_t* slab_ptr, size_t len,
                       std::string& err)> on_kv_slice;
    // Called after a full slab's slices have been dispatched (record per-GPU events before looping to next slab).
    std::function<bool(int slab_idx, std::string& err)> on_slab_dispatched;
    // Called after the entire payload & all chunk hashes pass verification.
    std::function<bool(std::string& err)> on_finish;
};

struct StreamReadSummary {
    uint64_t bytes_read = 0;
    uint64_t slabs_streamed = 0;
    uint64_t peak_ring_bytes = 0;
    bool used_direct_io = false;
    bool ring_cuda_pinned = false;
};

/// Single-pass Stage-0-first <= slab_bytes O_DIRECT streaming STRSESS\x02 reader.
/// Never assumes Step 1 (TokenIds + StageMeta + TailState + GdnState) fits in a single slab;
/// streams all metadata, states, and KV in 4096-aligned <= slab_bytes slices with full chunk-hash verification.
inline bool stream_read_v2_staged(const std::string& path,
                                  const SessionFileIdentity& id,
                                  StreamDirectSlabRing& ring,
                                  const SessionReadLimits& limits,
                                  const SessionV2ReadOptions& v2_options,
                                  const StreamReadCallbacks& cb,
                                  StreamReadSummary& summary,
                                  std::string& error) {
    summary = StreamReadSummary{};
    if (!ring.init(error)) return false;
    summary.peak_ring_bytes = ring.total_ring_bytes();
    summary.ring_cuda_pinned = ring.all_cuda_pinned();

    DirectRoFile f;
    if (!f.open(path, error)) return false;
    const uint64_t min_size = uint64_t(kSessV2HeaderBytes) + uint64_t(kSessV2FooterBytes);
    const uint64_t max_allowed = v2_options.max_file_bytes > 0 ? v2_options.max_file_bytes : session_nvme_max_file_bytes();
    if (f.file_size < min_size || f.file_size > max_allowed) {
        error = "stream hydrate v2: invalid file size";
        return false;
    }

    // Read 12 KiB header + 4 KiB footer into slab 0 via 4096-aligned O_DIRECT pread.
    size_t lead = 0, got = 0;
    if (!f.pread_aligned(ring.slab(0), ring.slab_bytes(), 0, kSessV2HeaderBytes, lead, got, error)) return false;
    std::vector<uint8_t> hdr_copy(kSessV2HeaderBytes);
    std::memcpy(hdr_copy.data(), ring.slab(0) + lead, kSessV2HeaderBytes);
    const uint8_t* h = hdr_copy.data();

    static constexpr char kMagicV2[8] = {'S', 'T', 'R', 'S', 'E', 'S', 'S', 2};
    static constexpr char kEndV2[8]   = {'S', 'T', 'R', 'S', 'E', 'N', 'D', 2};
    if (std::memcmp(h, kMagicV2, 8) != 0) { error = "stream hydrate v2: bad magic"; return false; }
    uint32_t ver = 0, hbytes = 0, flags = 0, n_stages = 0, chunk_bytes = 0, chunk_count = 0, sec_cnt = 0;
    uint64_t model_fp = 0, cfg_fp = 0, seq_len = 0, payload_bytes = 0, padded_payload = 0, total_fb = 0;
    uint64_t hdr_tok_h = 0, hdr_p64_h = 0, stored_hh = 0;
    std::array<uint8_t, 32> tok_sha{}, sess_key_b{};
    std::memcpy(&ver, h + 8, 4);
    std::memcpy(&hbytes, h + 12, 4);
    std::memcpy(&flags, h + 16, 4);
    std::memcpy(&n_stages, h + 20, 4);
    std::memcpy(&model_fp, h + 24, 8);
    std::memcpy(&cfg_fp, h + 32, 8);
    std::memcpy(&seq_len, h + 40, 8);
    std::memcpy(&payload_bytes, h + 48, 8);
    std::memcpy(&padded_payload, h + 56, 8);
    std::memcpy(&total_fb, h + 64, 8);
    std::memcpy(&chunk_bytes, h + 80, 4);
    std::memcpy(&chunk_count, h + 84, 4);
    std::memcpy(tok_sha.data(), h + 88, 32);
    std::memcpy(sess_key_b.data(), h + 120, 32);
    std::memcpy(&hdr_tok_h, h + 184, 8);
    std::memcpy(&hdr_p64_h, h + 224, 8);
    std::memcpy(&sec_cnt, h + 240, 4);
    std::memcpy(&stored_hh, h + 248, 8);

    std::vector<uint8_t> hcheck = hdr_copy;
    std::memset(hcheck.data() + 248, 0, 8);
    if (session_hash64(hcheck.data(), kSessV2HeaderBytes, 0) != stored_hh) {
        error = "stream hydrate v2: header checksum mismatch";
        return false;
    }
    if (ver != 2u || hbytes != kSessV2HeaderBytes || n_stages == 0 || n_stages > 64 ||
        sec_cnt > kSessV2MaxSections || chunk_count > kSessV2MaxChunks ||
        chunk_bytes == 0 || (chunk_bytes % kSessV2AlignBytes) != 0 ||
        (padded_payload % kSessV2AlignBytes) != 0 || payload_bytes > padded_payload ||
        total_fb != f.file_size ||
        total_fb != uint64_t(kSessV2HeaderBytes) + padded_payload + uint64_t(kSessV2FooterBytes)) {
        error = "stream hydrate v2: invalid header geometry";
        return false;
    }
    if ((id.model != 0 && model_fp != id.model) || (id.config != 0 && cfg_fp != id.config)) {
        error = "stream hydrate v2: model/config identity mismatch";
        return false;
    }
    if (v2_options.expect_seq >= 0 && seq_len != static_cast<uint64_t>(v2_options.expect_seq)) {
        error = "stream hydrate v2: expect_seq mismatch";
        return false;
    }
    if (v2_options.is_base_clone) {
        if (v2_options.prompt_len >= 0 && seq_len > static_cast<uint64_t>(v2_options.prompt_len)) {
            error = "stream hydrate v2: base_clone seq_len > prompt_len";
            return false;
        }
        if (v2_options.expect_hash64 != 0 && hdr_tok_h != 0 && hdr_tok_h != v2_options.expect_hash64) {
            error = "stream hydrate v2: base_clone token hash mismatch";
            return false;
        }
    } else {
        if (v2_options.prompt_len >= 0 && v2_options.prompt_len < v2_options.min_hydrate_tokens) {
            error = "stream hydrate v2: prompt_len below min_hydrate_tokens";
            return false;
        }
    }
    if (v2_options.expect_prefix_hash64 != 0 && hdr_p64_h != 0 && hdr_p64_h != v2_options.expect_prefix_hash64) {
        error = "stream hydrate v2: prefix64 hash mismatch";
        return false;
    }
    if (!v2_options.expect_token_sha256_hex.empty()) {
        std::array<uint8_t, 32> exp_sha{};
        if (!hex_decode_32(v2_options.expect_token_sha256_hex, exp_sha) || exp_sha != tok_sha) {
            error = "stream hydrate v2: token_ids_sha256 mismatch";
            return false;
        }
    }

    // Read 4 KiB footer
    if (!f.pread_aligned(ring.slab(0), ring.slab_bytes(), kSessV2HeaderBytes + padded_payload,
                         kSessV2FooterBytes, lead, got, error)) return false;
    const uint8_t* ftr = ring.slab(0) + lead;
    uint64_t ftr_payload_hash = 0, ftr_seq = 0;
    std::array<uint8_t, 32> ftr_sess_key{};
    std::memcpy(&ftr_payload_hash, ftr + 0, 8);
    std::memcpy(&ftr_seq, ftr + 8, 8);
    std::memcpy(ftr_sess_key.data(), ftr + 16, 32);
    if (std::memcmp(ftr + 4088, kEndV2, 8) != 0 || ftr_seq != seq_len || ftr_sess_key != sess_key_b) {
        error = "stream hydrate v2: footer validation failed";
        return false;
    }

    std::vector<SessV2SectionEntry> sections(sec_cnt);
    if (sec_cnt > 0) std::memcpy(sections.data(), h + 256, sec_cnt * sizeof(SessV2SectionEntry));
    std::vector<uint64_t> chunk_hashes(chunk_count, 0);
    if (chunk_count > 0) std::memcpy(chunk_hashes.data(), h + 2304, chunk_count * sizeof(uint64_t));
    if (ftr_payload_hash != session_hash64(chunk_hashes.data(), chunk_hashes.size() * sizeof(uint64_t), payload_bytes)) {
        error = "stream hydrate v2: payload_hash64 mismatch";
        return false;
    }

    uint64_t tok_off = 0, tok_bytes = 0, meta_off = 0, meta_bytes = 0;
    bool have_tok = false, have_meta = false;
    for (const auto& s : sections) {
        if (s.offset > payload_bytes || s.bytes > payload_bytes - s.offset) {
            error = "stream hydrate v2: section out of bounds";
            return false;
        }
        if (s.kind == static_cast<uint32_t>(SessV2SectionKind::TokenIds)) {
            tok_off = s.offset; tok_bytes = s.bytes; have_tok = true;
        } else if (s.kind == static_cast<uint32_t>(SessV2SectionKind::StageMeta)) {
            meta_off = s.offset; meta_bytes = s.bytes; have_meta = true;
        }
    }
    if (!have_tok || !have_meta || tok_off != 0 || meta_off != tok_bytes) {
        error = "stream hydrate v2: missing or misordered TokenIds/StageMeta";
        return false;
    }
    const uint64_t header_meta_end = meta_off + meta_bytes;
    if (header_meta_end > (uint64_t(128) << 20)) {
        error = "stream hydrate v2: metadata section too large";
        return false;
    }

    // Incremental per-chunk streaming SessionHasher verifying 100% of chunk_hashes[0..chunk_count-1]
    // regardless of slab_bytes (< or >= chunk_bytes)!
    uint32_t hash_chunk_idx = 0;
    uint64_t hash_chunk_done = 0;
    SessionHasher chunk_hasher(0);
    auto feed_chunk_hash = [&](const uint8_t* ptr, size_t len) -> bool {
        size_t off = 0;
        while (off < len) {
            if (hash_chunk_idx >= chunk_count) { error = "stream hydrate v2: payload exceeds chunk count"; return false; }
            const uint64_t chunk_start = uint64_t(hash_chunk_idx) * chunk_bytes;
            const uint64_t chunk_valid = std::min<uint64_t>(chunk_bytes, payload_bytes - chunk_start);
            const size_t take = static_cast<size_t>(std::min<uint64_t>(len - off, chunk_valid - hash_chunk_done));
            chunk_hasher.update(ptr + off, take);
            hash_chunk_done += take;
            off += take;
            if (hash_chunk_done == chunk_valid) {
                if (chunk_hasher.digest() != chunk_hashes[hash_chunk_idx]) {
                    error = "stream hydrate v2: chunk " + std::to_string(hash_chunk_idx) + " checksum mismatch";
                    return false;
                }
                ++hash_chunk_idx;
                hash_chunk_done = 0;
                chunk_hasher = SessionHasher(0);
            }
        }
        return true;
    };

    // Step 1A: Stream TokenIds + StageMeta in <= (slab_bytes - 4096) chunks (never assume metadata fits in one 64 MiB slab)
    std::vector<uint8_t> meta_raw(static_cast<size_t>(header_meta_end));
    const size_t max_step = ring.slab_bytes() - 4096u;
    uint64_t pay_cur = 0;
    while (pay_cur < header_meta_end) {
        if (v2_options.cancel && v2_options.cancel->load(std::memory_order_acquire)) {
            error = "stream hydrate v2: cancelled";
            return false;
        }
        const size_t want = static_cast<size_t>(std::min<uint64_t>(max_step, header_meta_end - pay_cur));
        if (!f.pread_aligned(ring.slab(0), ring.slab_bytes(), kSessV2HeaderBytes + pay_cur, want, lead, got, error)) {
            return false;
        }
        const uint8_t* pdata = ring.slab(0) + lead;
        if (!feed_chunk_hash(pdata, got)) return false;
        std::memcpy(meta_raw.data() + pay_cur, pdata, got);
        pay_cur += got;
        summary.bytes_read += got;
        ++summary.slabs_streamed;
    }

    std::vector<int32_t> top_ids;
    {
        BufReader trd{meta_raw.data(), static_cast<size_t>(tok_bytes), 0, error};
        if (!trd.i32s(top_ids, limits.max_tokens) || trd.pos != tok_bytes) {
            if (error.empty()) error = "stream hydrate v2: invalid TokenIds";
            return false;
        }
        if (top_ids.size() != seq_len || session_tokens_sha256(top_ids) != tok_sha) {
            error = "stream hydrate v2: token_ids SHA-256 mismatch";
            return false;
        }
    }
    std::vector<StageMetaDesc> stage_descs;
    {
        BufReader mrd{meta_raw.data() + meta_off, static_cast<size_t>(meta_bytes), 0, error};
        if (!parse_stage_meta(mrd, stage_descs, limits, error) || mrd.pos != meta_bytes) {
            if (error.empty()) error = "stream hydrate v2: invalid StageMeta";
            return false;
        }
    }
    meta_raw.clear();
    meta_raw.shrink_to_fit();

    // Allocate lightweight stage_states (TailState + GdnState only; NO monolithic KV allocation in Direct-to-VRAM mode!)
    std::vector<SavedConversation> stage_states(stage_descs.size());
    for (size_t s = 0; s < stage_descs.size(); ++s) {
        const auto& sd = stage_descs[s];
        auto& stg = stage_states[s];
        stg.geometry = sd.geometry;
        stg.layer_lo = sd.layer_lo;
        stg.layer_hi = sd.layer_hi;
        stg.cvec = sd.cvec;
        auto alloc_cp = [](const StageMetaDesc::CpMeta& m, ConversationCheckpoint& cp) {
            cp.ids = m.ids;
            cp.imgs = m.imgs;
            cp.used = m.used;
            cp.pinned = m.pinned;
            cp.ple.resize(static_cast<size_t>(m.ple_sz));
            cp.tails.resize(static_cast<size_t>(m.tails_sz));
            cp.dead.resize(static_cast<size_t>(m.dead_sz));
            cp.block_pos.resize(static_cast<size_t>(m.block_pos_sz));
            cp.gdn.resize(static_cast<size_t>(m.gdn_sz));
        };
        alloc_cp(sd.live, stg.live);
        stg.checkpoints.resize(sd.checkpoints.size());
        for (size_t ci = 0; ci < sd.checkpoints.size(); ++ci) alloc_cp(sd.checkpoints[ci], stg.checkpoints[ci]);
    }
    if (cb.on_meta_ready && !cb.on_meta_ready(top_ids, stage_descs, stage_states, error)) return false;

    // Build exact ordered payload span map [header_meta_end .. payload_bytes) (already Stage-0-first!)
    std::vector<StreamSpan> spans;
    spans.reserve(stage_descs.size() * 64);
    uint64_t sp_off = header_meta_end;
    auto push_host = [&](uint32_t s, uint8_t* dst, uint64_t len, bool ends_state = false) {
        if (len == 0) return;
        spans.push_back(StreamSpan{sp_off, len, StreamSpanKind::HostVec, s, 0, 0, false, ends_state, dst});
        sp_off += len;
    };
    auto push_discard = [&](uint32_t s, uint64_t len) {
        if (len == 0) return;
        spans.push_back(StreamSpan{sp_off, len, StreamSpanKind::Discard, s, 0, 0, false, false, nullptr});
        sp_off += len;
    };
    auto push_kv = [&](uint32_t s, uint32_t l, uint32_t part, bool is_draft, uint64_t len) {
        if (len == 0) return;
        spans.push_back(StreamSpan{sp_off, len, StreamSpanKind::KvPart, s, l, part, is_draft, false, nullptr});
        sp_off += len;
    };

    std::vector<bool> stage_has_state_spans(stage_descs.size(), false);
    for (uint32_t s = 0; s < static_cast<uint32_t>(stage_descs.size()); ++s) {
        const auto& sd = stage_descs[s];
        auto& stg = stage_states[s];
        const size_t before_state = spans.size();
        auto add_tail = [&](ConversationCheckpoint& cp) {
            push_host(s, cp.ple.data(), cp.ple.size());
            push_host(s, cp.tails.data(), cp.tails.size());
            push_host(s, cp.dead.data(), cp.dead.size());
            push_host(s, cp.block_pos.data(), cp.block_pos.size());
        };
        add_tail(stg.live);
        for (auto& cp : stg.checkpoints) add_tail(cp);
        push_host(s, stg.live.gdn.data(), stg.live.gdn.size());
        for (auto& cp : stg.checkpoints) push_host(s, cp.gdn.data(), cp.gdn.size());
        if (spans.size() > before_state) {
            spans.back().ends_stage_state = true;
            stage_has_state_spans[s] = true;
        }

        // IdxFp16: dead_fp16 (recomputed/not needed by VRAM restore) + main kv pooled (part 4)
        push_discard(s, sd.live.dead_fp16_elems * sizeof(uint16_t));
        for (const auto& cm : sd.checkpoints) push_discard(s, cm.dead_fp16_elems * sizeof(uint16_t));
        for (uint32_t l = 0; l < static_cast<uint32_t>(sd.kv.size()); ++l) {
            if (!is_draft_kv_meta(sd, l)) push_kv(s, l, 4u, false, sd.kv[l].sizes[4]);
        }
        // QsaKv: main kv parts 0..3
        for (uint32_t l = 0; l < static_cast<uint32_t>(sd.kv.size()); ++l) {
            if (is_draft_kv_meta(sd, l)) continue;
            for (uint32_t part = 0; part < 4u; ++part) push_kv(s, l, part, false, sd.kv[l].sizes[part]);
        }
        // MtpDraft: draft kv parts 0..4
        for (uint32_t l = 0; l < static_cast<uint32_t>(sd.kv.size()); ++l) {
            if (!is_draft_kv_meta(sd, l)) continue;
            for (uint32_t part = 0; part < 5u; ++part) push_kv(s, l, part, true, sd.kv[l].sizes[part]);
        }
    }
    if (sp_off != payload_bytes) {
        error = "stream hydrate v2: payload layout mismatch";
        return false;
    }

    // Fire on_stage_state_ready immediately for any stage with 0 state bytes
    for (size_t s = 0; s < stage_descs.size(); ++s) {
        if (!stage_has_state_spans[s] && cb.on_stage_state_ready) {
            if (!cb.on_stage_state_ready(s, stage_states[s], error)) return false;
        }
    }

    // Step 1B + Step 2: Double-buffered <= slab_bytes Stage-0-first O_DIRECT streaming loop
    size_t span_idx = 0;
    int slab_idx = 0;
    while (pay_cur < payload_bytes) {
        if (v2_options.cancel && v2_options.cancel->load(std::memory_order_acquire)) {
            error = "stream hydrate v2: cancelled";
            return false;
        }
        // Fence ALL touched GPU restore streams BEFORE overwriting ring slab `slab_idx` (prevents host DMA overwrite while GPU reads slab)
        if (cb.on_before_reuse_slab && !cb.on_before_reuse_slab(slab_idx, error)) return false;

        const size_t want = static_cast<size_t>(std::min<uint64_t>(max_step, payload_bytes - pay_cur));
        if (!f.pread_aligned(ring.slab(slab_idx), ring.slab_bytes(), kSessV2HeaderBytes + pay_cur,
                             want, lead, got, error)) {
            return false;
        }
        const uint8_t* pdata = ring.slab(slab_idx) + lead;
        if (!feed_chunk_hash(pdata, got)) return false;

        const uint64_t slab_end = pay_cur + got;
        uint64_t cur = pay_cur;
        while (cur < slab_end && span_idx < spans.size()) {
            const StreamSpan& sp = spans[span_idx];
            const uint64_t sp_end = sp.pay_off + sp.len;
            if (cur >= sp_end) { ++span_idx; continue; }
            const uint64_t take = std::min(slab_end, sp_end) - cur;
            const uint64_t in_span = cur - sp.pay_off;
            const uint8_t* slice_ptr = pdata + (cur - pay_cur);
            if (sp.kind == StreamSpanKind::HostVec && sp.host_dst != nullptr) {
                std::memcpy(sp.host_dst + in_span, slice_ptr, static_cast<size_t>(take));
            } else if (sp.kind == StreamSpanKind::KvPart && cb.on_kv_slice) {
                if (!cb.on_kv_slice(slab_idx, sp.stage, sp.layer, sp.part, sp.is_draft,
                                    in_span, slice_ptr, static_cast<size_t>(take), error)) {
                    return false;
                }
            }
            cur += take;
            if (cur == sp_end) {
                if (sp.ends_stage_state && cb.on_stage_state_ready) {
                    if (!cb.on_stage_state_ready(sp.stage, stage_states[sp.stage], error)) return false;
                }
                ++span_idx;
            }
        }
        if (cb.on_slab_dispatched && !cb.on_slab_dispatched(slab_idx, error)) return false;
        pay_cur = slab_end;
        summary.bytes_read += got;
        ++summary.slabs_streamed;
        slab_idx ^= 1;
    }

    if (hash_chunk_idx != chunk_count || hash_chunk_done != 0) {
        error = "stream hydrate v2: incomplete chunk checksum verification";
        return false;
    }
    if (cb.on_finish && !cb.on_finish(error)) return false;
    summary.used_direct_io = f.used_direct;
    return true;
}

/// Host-cache streaming hydrate into a SavedConversation using the <= 64 MiB O_DIRECT slab ring.
inline bool stream_read_v2_to_conversation(const std::string& path,
                                           const SessionFileIdentity& id,
                                           SavedConversation& out,
                                           size_t& bytes_read,
                                           std::string& error,
                                           const SessionReadLimits& limits = {},
                                           const SessionV2ReadOptions& v2_options = {},
                                           size_t slab_bytes = StreamDirectSlabRing::kDefaultSlabBytes,
                                           StreamReadSummary* out_summary = nullptr) {
    bytes_read = 0;
    StreamDirectSlabRing ring(slab_bytes);
    SavedConversation parsed;
    std::vector<StageMetaDesc> metas;

    StreamReadCallbacks cb;
    cb.on_meta_ready = [&](const std::vector<int32_t>&,
                           const std::vector<StageMetaDesc>& stage_descs,
                           std::vector<SavedConversation>& stage_states,
                           std::string& err) -> bool {
        if (limits.admit) {
            uint64_t total_est = 0;
            for (const auto& sd : stage_descs) {
                total_est += sd.live.gdn_sz + sd.live.ple_sz + sd.live.tails_sz + sd.live.dead_sz + sd.live.block_pos_sz;
                for (const auto& cm : sd.checkpoints) {
                    total_est += cm.gdn_sz + cm.ple_sz + cm.tails_sz + cm.dead_sz + cm.block_pos_sz;
                }
                for (const auto& km : sd.kv) {
                    for (uint64_t sz : km.sizes) total_est += sz;
                }
            }
            std::string why;
            if (!limits.admit(session_read_peak_bytes(total_est), why)) {
                err = "stream hydrate v2: " + why;
                return false;
            }
        }
        metas = stage_descs;
        parsed = SavedConversation{};
        if (stage_descs.size() > 1) parsed.stage_images.resize(stage_descs.size() - 1);
        for (size_t s = 0; s < stage_descs.size(); ++s) {
            SavedConversation& dst = (s == 0) ? parsed : parsed.stage_images[s - 1];
            const auto& sd = stage_descs[s];
            dst.geometry = sd.geometry;
            dst.layer_lo = sd.layer_lo;
            dst.layer_hi = sd.layer_hi;
            dst.cvec = sd.cvec;
            dst.kv.resize(sd.kv.size());
            for (size_t l = 0; l < sd.kv.size(); ++l) {
                const auto& km = sd.kv[l];
                auto& k = dst.kv[l];
                k.format = static_cast<int>(km.format);
                k.cells = km.cells; k.heads = km.heads; k.head_dim = km.head_dim;
                k.page_size = km.page_size; k.pooled_rows = km.pooled_rows; k.idx_dim = km.idx_dim;
                k.k.resize_for_overwrite(static_cast<size_t>(km.sizes[0]));
                k.v.resize_for_overwrite(static_cast<size_t>(km.sizes[1]));
                k.k_scale.resize_for_overwrite(static_cast<size_t>(km.sizes[2]));
                k.v_scale.resize_for_overwrite(static_cast<size_t>(km.sizes[3]));
                k.pooled.resize_for_overwrite(static_cast<size_t>(km.sizes[4]));
            }
        }
        (void) stage_states;
        return true;
    };
    cb.on_stage_state_ready = [&](size_t s, SavedConversation& stg, std::string&) -> bool {
        SavedConversation& dst = (s == 0) ? parsed : parsed.stage_images[s - 1];
        dst.live = std::move(stg.live);
        dst.checkpoints = std::move(stg.checkpoints);
        return true;
    };
    cb.on_kv_slice = [&](int, uint32_t s, uint32_t l, uint32_t part, bool,
                         uint64_t logical_off, const uint8_t* ptr, size_t len, std::string& err) -> bool {
        SavedConversation& dst = (s == 0) ? parsed : parsed.stage_images[s - 1];
        if (l >= dst.kv.size()) { err = "stream hydrate v2: kv layer out of range"; return false; }
        ConversationKv& kv = dst.kv[l];
        ConversationBuffer* buf = nullptr;
        switch (part) {
            case 0: buf = &kv.k; break;
            case 1: buf = &kv.v; break;
            case 2: buf = &kv.k_scale; break;
            case 3: buf = &kv.v_scale; break;
            case 4: buf = &kv.pooled; break;
            default: err = "stream hydrate v2: invalid kv part"; return false;
        }
        size_t copied = 0;
        if (!buf->visit(static_cast<size_t>(logical_off), len, [&](uint8_t* dst_p, size_t n, size_t) {
                std::memcpy(dst_p, ptr + copied, n);
                copied += n;
                return true;
            })) {
            err = "stream hydrate v2: kv slice write out of bounds";
            return false;
        }
        return true;
    };

    StreamReadSummary summary;
    if (!stream_read_v2_staged(path, id, ring, limits, v2_options, cb, summary, error)) return false;
    std::string derr;
    if (!spill_v2_detail::decompress_conv_gdn_inplace(parsed, derr)) {
        error = derr;
        return false;
    }
    bytes_read = static_cast<size_t>(summary.bytes_read);
    if (out_summary) *out_summary = summary;
    out = std::move(parsed);
    return true;
}

}  // namespace stream_hydrate_detail

struct StreamHydrateStageTarget {
    SessionState* session = nullptr;
    const ModelGeometry* geom = nullptr;
    const QsaState* draft = nullptr;
    int device = 0;
};

struct StreamHydrateGpuStats {
    uint64_t bytes_read = 0;
    uint64_t slabs_streamed = 0;
    uint64_t scatter_launches = 0;
    uint64_t direct_h2d_calls = 0;
    uint64_t peak_ring_bytes = 0;
    bool used_direct_io = false;
    bool ring_cuda_pinned = false;
};

/// Direct-to-VRAM streaming 64 MiB O_DIRECT hydrate into 1..4 GPU SessionStates (implemented in conversation_snapshot.cpp).
/// Eliminates monolithic 3.59 GiB host staging RAM, overlaps Stage-0-first O_DIRECT pread with 4-GPU async H2D,
/// uses bulk H2D + GPU page-scatter kernel for fragmented SharedKvArena (>64 runs), and fences all 4 restore_streams
/// via cudaEventSynchronize before reusing either ring slab.
bool conversation_stream_hydrate_v2_to_sessions(
    const std::string& path,
    const SessionFileIdentity& id,
    const std::vector<StreamHydrateStageTarget>& targets,
    std::vector<int32_t>& out_tokens,
    std::vector<ConversationImageKey>& out_images,
    bool& out_cvec,
    std::string& error,
    const SessionReadLimits& limits = {},
    const SessionV2ReadOptions& v2_options = {},
    size_t slab_bytes = StreamDirectSlabRing::kDefaultSlabBytes,
    StreamHydrateGpuStats* stats = nullptr);
#endif

class NvmeIoManager {
public:
    using HydrateDoneCallback = std::function<void(const std::string& req_id, bool ok, size_t toks)>;

    struct PushedHydrate {
        std::string req_id;
        std::shared_ptr<SavedConversation> conv;
    };

    NvmeIoManager() = default;
    ~NvmeIoManager() { shutdown(); }
    NvmeIoManager(const NvmeIoManager&) = delete;
    NvmeIoManager& operator=(const NvmeIoManager&) = delete;

    void set_hydrate_done_callback(HydrateDoneCallback cb) {
        std::lock_guard<std::mutex> lk(mu_);
        on_hydrate_done_ = std::move(cb);
    }

    bool hydrate_push_enabled() const noexcept {
        return hydrate_push_on_.load(std::memory_order_acquire);
    }

    bool base_clone_cache_enabled() const noexcept {
        return base_clone_cache_on_.load(std::memory_order_acquire);
    }

    int hydrate_thread_count() const noexcept {
        return hydrate_thread_count_;
    }

    bool start(const std::filesystem::path& root, const SessionFileIdentity& id,
               std::array<int64_t, 4> layer_split, uint64_t min_free_bytes,
               std::string& error, size_t* cleaned_tmp = nullptr,
               const std::string& compat_key = {}) {
        shutdown();
        if (!store_.open(root, error, cleaned_tmp, compat_key, id.model, id.config)) return false;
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
#ifdef STRATA_Q4_OPT
        write_queue_max_bytes_atomic_.store(write_queue_max_bytes_, std::memory_order_release);
        spill_dropped_queue_full_.store(0, std::memory_order_release);
        tbw_gov_ = TbwWriteGovernor(TbwWriteGovernor::Config::from_env());
        const std::string gov_state_path = (store_.base_root() / "tbw_governor_state.json").string();
        tbw_gov_.set_state_path(gov_state_path);
        (void) tbw_gov_.load_state_file(gov_state_path);
#endif
        bool push_on = false;
        if (const char* hp = std::getenv("STRATA_NVME_HYDRATE_PUSH"); hp != nullptr && hp[0] != '\0') {
            push_on = (hp[0] != '0');
        }
        hydrate_push_on_.store(push_on, std::memory_order_release);

        const bool bdirect_on = base_clone_direct_enabled();
        base_clone_direct_on_.store(bdirect_on, std::memory_order_release);

        bool bcache_on = bdirect_on;
        if (const char* bc = std::getenv("STRATA_BASE_CLONE_CACHE"); bc != nullptr && bc[0] != '\0') {
            bcache_on = (bc[0] != '0');
        }
        base_clone_cache_on_.store(bcache_on, std::memory_order_release);

        int n_hyd = 1;
        if (const char* ht = std::getenv("STRATA_NVME_HYDRATE_THREADS"); ht != nullptr && ht[0] != '\0') {
            n_hyd = std::clamp(std::atoi(ht), 1, 4);
        }
        hydrate_thread_count_ = n_hyd;

        write_thread_ = std::thread([this] {
            spill_detail::lower_thread_priority();
            write_loop();
        });
        hydrate_threads_.clear();
        hydrate_threads_.reserve(static_cast<size_t>(hydrate_thread_count_));
        for (int i = 0; i < hydrate_thread_count_; ++i) {
            hydrate_threads_.emplace_back([this] { hydrate_loop(); });
        }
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
        uint64_t spill_write_bytes_base = 0;
        uint64_t spill_write_bytes_leaf = 0;
        uint64_t spill_read_bytes = 0;
        uint64_t spill_cancelled = 0;
#ifdef STRATA_Q4_OPT
        uint64_t spill_dropped_queue_full = 0;
        uint64_t tbw_used_bytes = 0;
        uint64_t tbw_budget_bytes = 0;
        uint64_t tbw_paused = 0;
#endif
    };
    Telemetry telemetry() const {
#ifdef STRATA_Q4_OPT
        uint64_t tbw_used = 0, tbw_budget = 0, tbw_paused = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            tbw_used = tbw_gov_.rolling_24h_bytes();
            tbw_budget = tbw_gov_.effective_daily_budget();
            tbw_paused = tbw_gov_.paused_count();
        }
#endif
        return Telemetry{
            evict_spills_.load(std::memory_order_relaxed),
            idle_flushes_.load(std::memory_order_relaxed),
            shutdown_flushes_.load(std::memory_order_relaxed),
            hydrates_total_.load(std::memory_order_relaxed),
            hydrate_skips_.load(std::memory_order_relaxed),
            queued_write_bytes_.load(std::memory_order_relaxed),
            spill_write_bytes_base_.load(std::memory_order_relaxed),
            spill_write_bytes_leaf_.load(std::memory_order_relaxed),
            spill_read_bytes_.load(std::memory_order_relaxed),
            spill_cancelled_.load(std::memory_order_relaxed),
#ifdef STRATA_Q4_OPT
            spill_dropped_queue_full_.load(std::memory_order_relaxed),
            tbw_used,
            tbw_budget,
            tbw_paused,
#endif
        };
    }
#ifdef STRATA_Q4_OPT
    uint64_t spill_dropped_queue_full() const noexcept {
        return spill_dropped_queue_full_.load(std::memory_order_relaxed);
    }
#endif
    void emit_metrics_log() const {
#ifdef STRATA_Q4_OPT
        std::fprintf(stderr,
                     "strata nvme: metrics write_base=%llu write_leaf=%llu read=%llu cancelled=%llu dropped_qfull=%llu\n",
                     (unsigned long long) spill_write_bytes_base_.load(std::memory_order_relaxed),
                     (unsigned long long) spill_write_bytes_leaf_.load(std::memory_order_relaxed),
                     (unsigned long long) spill_read_bytes_.load(std::memory_order_relaxed),
                     (unsigned long long) spill_cancelled_.load(std::memory_order_relaxed),
                     (unsigned long long) spill_dropped_queue_full_.load(std::memory_order_relaxed));
#else
        std::fprintf(stderr,
                     "strata nvme: metrics write_base=%llu write_leaf=%llu read=%llu cancelled=%llu\n",
                     (unsigned long long) spill_write_bytes_base_.load(std::memory_order_relaxed),
                     (unsigned long long) spill_write_bytes_leaf_.load(std::memory_order_relaxed),
                     (unsigned long long) spill_read_bytes_.load(std::memory_order_relaxed),
                     (unsigned long long) spill_cancelled_.load(std::memory_order_relaxed));
#endif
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
#ifdef STRATA_Q4_OPT
    static constexpr uint64_t kMaxSpeculativeBaseQueueBytes = uint64_t(2048) << 20;

    uint64_t write_queue_cap_for(bool is_base) const noexcept {
        const uint64_t max_b = write_queue_max_bytes_atomic_.load(std::memory_order_acquire);
        return is_base ? std::min<uint64_t>(max_b, kMaxSpeculativeBaseQueueBytes) : max_b;
    }

    void set_write_queue_max_bytes(uint64_t bytes) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            write_queue_max_bytes_ = bytes;
            write_queue_max_bytes_atomic_.store(bytes, std::memory_order_release);
        }
        refresh_bypass_preempt();
    }

    void set_host_mem_floor_bytes(uint64_t bytes) noexcept {
        host_mem_floor_bytes_.store(bytes, std::memory_order_release);
    }

    void set_test_host_avail_bytes(uint64_t bytes) noexcept {
        test_host_avail_bytes_.store(bytes, std::memory_order_release);
    }

    void record_tbw_write_for_test(uint64_t bytes, bool is_base) {
        std::lock_guard<std::mutex> lk(mu_);
        tbw_gov_.record_write(bytes, is_base);
    }

    void set_tbw_force_ram_only_path_for_test(const std::string& p) {
        std::lock_guard<std::mutex> lk(mu_);
        tbw_gov_.set_force_ram_only_path(p);
    }

    void set_tbw_config_for_test(const TbwWriteGovernor::Config& cfg) {
        std::lock_guard<std::mutex> lk(mu_);
        const std::string sp = store_.is_open() ? (store_.base_root() / "tbw_governor_state.json").string() : std::string();
        tbw_gov_ = TbwWriteGovernor(cfg);
        if (!sp.empty()) tbw_gov_.set_state_path(sp);
    }

    uint64_t tbw_rolling_24h_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return tbw_gov_.rolling_24h_bytes();
    }

    uint64_t tbw_reserved_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return tbw_gov_.reserved_bytes();
    }

    bool tbw_allows_idle_shadow() const {
        if (!active() || stop_.load(std::memory_order_acquire) || cancel_writes_.load(std::memory_order_acquire)) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        return tbw_gov_.allows_idle_shadow();
    }

    void persist_tbw_state() {
        std::string path;
        TbwWriteGovernor::PersistSnapshot snap;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!store_.is_open()) return;
            path = (store_.base_root() / "tbw_governor_state.json").string();
            snap = tbw_gov_.capture_snapshot();
        }
        (void) TbwWriteGovernor::write_snapshot_file(path, snap);
    }

    /// Drain pending background write_queue_ entries (releasing TBW reservations) and wait for any
    /// active write_thread_ job to finish before starting Phase 2 sequential shutdown flushing.
    bool drain_and_quiesce_writes_until(std::chrono::steady_clock::time_point deadline) {
        std::unique_lock<std::mutex> lk(mu_);
        for (const auto& q : write_queue_) tbw_gov_.release_reservation(q.reserved_tbw_bytes);
        write_queue_.clear();
        queued_write_bytes_.store(0, std::memory_order_release);
        cv_pause_.notify_all();
        return cv_write_.wait_until(lk, deadline, [&] {
            return (write_queue_.empty() && !write_busy_) || stop_.load(std::memory_order_acquire);
        });
    }

    bool host_memory_allows_base(uint64_t est_bytes) const noexcept {
        const uint64_t floor = host_mem_floor_bytes_.load(std::memory_order_acquire);
        const uint64_t ov = test_host_avail_bytes_.load(std::memory_order_acquire);
        std::optional<uint64_t> avail;
        if (ov != UINT64_MAX) {
            avail = ov;
        } else if (const auto mem = sample_host_memory()) {
            avail = mem->available;
        }
        if (!avail) return floor == 0;
        if (*avail < floor) return false;
        return est_bytes <= (*avail - floor);
    }

    // Fast lock-free pre-check before GPU sync / host buffer allocation.
    bool can_accept_write(uint64_t est_bytes, bool is_base) const noexcept {
        if (!active() || stop_.load(std::memory_order_acquire) ||
            cancel_writes_.load(std::memory_order_acquire)) {
            return false;
        }
        const uint64_t cap = write_queue_cap_for(is_base);
        const uint64_t queued = queued_write_bytes_.load(std::memory_order_acquire);
        if (est_bytes > cap || queued > cap - est_bytes) return false;
        if (is_base && !host_memory_allows_base(est_bytes)) return false;
        return true;
    }
#endif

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

    void set_unified_base_budget_bytes(uint64_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        unified_base_budget_bytes_ = bytes;
    }
    /// Phase 1A (STRATA_SEGPOOL_V2=1): score/pressure-driven base_cache_ eviction (never unconditional wipe).
    uint64_t evict_base_cache_for_pressure(uint64_t want_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        return evict_base_cache_for_pressure_locked(want_bytes);
    }
    void clear_base_cache() {
        std::lock_guard<std::mutex> lk(mu_);
        if (segpool_v2_enabled()) {
            // Under STRATA_SEGPOOL_V2=1, never unconditionally wipe base_cache_: evict lowest-score half.
            (void) evict_base_cache_for_pressure_locked(std::max<uint64_t>(base_cache_bytes_ / 2, uint64_t(256) << 20));
            return;
        }
        base_cache_.clear();
        base_cache_bytes_ = 0;
    }
    /// Phase 1A (#9521 cancel-on-resume): abort queued or in-flight NVMe spill for `raw_key` when session resumes.
    bool cancel_write_for_key(const std::string& raw_key) {
        const std::string k = NvmePersistStore::normalize_key(raw_key);
        if (k.empty()) return false;
        bool cancelled = false;
        std::shared_ptr<SavedConversation> active_img;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto it = write_queue_.begin(); it != write_queue_.end();) {
                if (it->key == k && !it->is_base) {
                    const uint64_t b = it->bytes;
                    const uint64_t cur = queued_write_bytes_.load(std::memory_order_acquire);
                    queued_write_bytes_.store(cur >= b ? cur - b : 0, std::memory_order_release);
#ifdef STRATA_Q4_OPT
                    tbw_gov_.release_reservation(it->reserved_tbw_bytes);
#endif
                    if (it->image) it->image->ensure_io_guard().io_cancel.store(true, std::memory_order_release);
                    it = write_queue_.erase(it);
                    cancelled = true;
                } else {
                    ++it;
                }
            }
            auto ifit = in_flight_writes_.find(k);
            if (ifit != in_flight_writes_.end() && ifit->second) {
                active_img = ifit->second;
                active_img->ensure_io_guard().io_cancel.store(true, std::memory_order_release);
                cancelled = true;
            }
            refresh_bypass_preempt();
        }
        if (cancelled) {
            spill_cancelled_.fetch_add(1, std::memory_order_relaxed);
            emit_metrics_log();
        }
        return cancelled;
    }
    uint16_t record_access(const std::string& raw_key, uint32_t saved_tok, uint64_t bytes, bool is_base) {
        const std::string k = NvmePersistStore::normalize_key(raw_key);
        if (k.empty()) return 0;
        std::lock_guard<std::mutex> lk(mu_);
        return flat_ring_.touch(FlatCacheRingTable::hash_key(k), saved_tok, static_cast<uint32_t>(std::max<uint64_t>(1, bytes >> 10)), is_base);
    }
    TbwWriteGovernor::Regime tbw_regime() const {
        std::lock_guard<std::mutex> lk(mu_);
        return tbw_gov_.regime();
    }

    size_t base_cache_size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return base_cache_.size();
    }

    bool base_clone_direct_active() const {
        return base_clone_direct_on_.load(std::memory_order_acquire);
    }

    std::shared_ptr<const SavedConversation> find_base_cache(
        const std::string& raw_bk,
        int64_t prompt_len = -1,
        int64_t expect_seq = -1,
        uint64_t expect_prefix_hash64 = 0,
        uint64_t expect_hash64 = 0,
        const std::string& expect_sha = {}) {
        if (raw_bk.empty() || !base_clone_cache_on_.load(std::memory_order_acquire)) return nullptr;
        const std::string bk = NvmePersistStore::normalize_key(raw_bk);
        if (bk.empty()) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_.load(std::memory_order_acquire)) return nullptr;
        const BaseCacheEntry* ce = find_base_cache_locked(bk);
        if (!ce || !ce->image) return nullptr;
        if (!validate_base_meta(ce->seq_len, ce->token_hash64, ce->prefix64_hash64, ce->token_sha256_hex,
                                prompt_len, expect_seq, expect_prefix_hash64, expect_hash64, expect_sha)) {
            return nullptr;
        }
        return ce->image;
    }

#ifdef STRATA_Q4_OPT
    struct PendingBaseCapture {
        int64_t seq_len = 0;
        uint64_t token_hash64 = 0;
        uint64_t start_ms = 0;
    };

    void mark_base_capture_pending(const std::string& raw_bk, int64_t seq_len, uint64_t tok_hash64) {
        const std::string bk = NvmePersistStore::normalize_key(raw_bk);
        if (bk.empty()) return;
        std::lock_guard<std::mutex> lk(mu_);
        pending_base_captures_[bk] = PendingBaseCapture{seq_len, tok_hash64, SavedConversation::steady_ms_now()};
    }

    void finish_base_capture_pending(const std::string& raw_bk) {
        const std::string bk = NvmePersistStore::normalize_key(raw_bk);
        if (bk.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            pending_base_captures_.erase(bk);
        }
        pending_base_cv_.notify_all();
    }

    bool is_base_capture_pending(const std::string& raw_bk) const {
        const std::string bk = NvmePersistStore::normalize_key(raw_bk);
        if (bk.empty()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        return pending_base_captures_.find(bk) != pending_base_captures_.end();
    }

    std::shared_ptr<const SavedConversation> wait_pending_base_cache(
        const std::string& raw_bk,
        int timeout_ms = 250,
        int64_t prompt_len = -1,
        int64_t expect_seq = -1,
        uint64_t expect_prefix_hash64 = 0,
        uint64_t expect_hash64 = 0,
        const std::string& expect_sha = {}) {
        const std::string bk = NvmePersistStore::normalize_key(raw_bk);
        if (bk.empty()) return nullptr;
        std::unique_lock<std::mutex> lk(mu_);
        if (stop_.load(std::memory_order_acquire)) return nullptr;
        if (pending_base_captures_.find(bk) != pending_base_captures_.end()) {
            const auto deadline = std::chrono::steady_clock::now() +
                                  std::chrono::milliseconds(std::max(0, timeout_ms));
            pending_base_cv_.wait_until(lk, deadline, [&] {
                return stop_.load(std::memory_order_acquire) ||
                       pending_base_captures_.find(bk) == pending_base_captures_.end();
            });
        }
        if (stop_.load(std::memory_order_acquire)) return nullptr;
        if (!base_clone_cache_on_.load(std::memory_order_acquire)) return nullptr;
        const BaseCacheEntry* ce = find_base_cache_locked(bk);
        if (!ce || !ce->image) return nullptr;
        if (!validate_base_meta(ce->seq_len, ce->token_hash64, ce->prefix64_hash64, ce->token_sha256_hex,
                                prompt_len, expect_seq, expect_prefix_hash64, expect_hash64, expect_sha)) {
            return nullptr;
        }
        return ce->image;
    }
#endif

    void take_pushed_ready(std::vector<PushedHydrate>& out) {
        out.clear();
        std::lock_guard<std::mutex> lk(mu_);
        if (pushed_ready_.empty()) return;
        out.swap(pushed_ready_);
        for (const auto& item : out) {
            auto tit = tasks_.find(item.req_id);
            if (tit != tasks_.end() && tit->second) {
                tit->second->installed_in_cache = true;
                tit->second->result.reset();
            }
        }
        prune_stale_tasks_locked();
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

    // Deep-copy an immutable base SavedConversation into a fresh independent SavedConversation over SegmentPool
    // (100% Zero-Radix compliant: zero shared mutable KV or checkpoint tags across sessions).
    static std::shared_ptr<SavedConversation> clone_saved_conversation_deep(const SavedConversation& src) {
        auto dst = std::make_shared<SavedConversation>();
        dst->geometry = src.geometry;
        dst->layer_lo = src.layer_lo;
        dst->layer_hi = src.layer_hi;
        dst->live = clone_checkpoint_deep(src.live);
        dst->checkpoints.reserve(src.checkpoints.size());
        for (const auto& cp : src.checkpoints) dst->checkpoints.push_back(clone_checkpoint_deep(cp));
        dst->kv.reserve(src.kv.size());
        for (const auto& kv : src.kv) dst->kv.push_back(clone_kv_deep(kv));
        dst->cvec = src.cvec;
        dst->stage_images.reserve(src.stage_images.size());
        for (const auto& stg : src.stage_images) {
            auto sp = clone_saved_conversation_deep(stg);
            dst->stage_images.push_back(std::move(*sp));
        }
        dst->is_immutable_base = false;
        dst->from_nvme = true;
        return dst;
    }

#ifdef STRATA_Q4_OPT
    /// Zero-copy QSA KV prefix sharing from immutable const base while keeping 100% private GDN/tail/checkpoint states!
    static std::shared_ptr<SavedConversation> clone_saved_conversation_dedup(
        const std::shared_ptr<const SavedConversation>& src) {
        auto dst = std::make_shared<SavedConversation>();
        auto clone_stage = [&](SavedConversation& out_stg, const SavedConversation& in_stg) {
            out_stg.geometry = in_stg.geometry;
            out_stg.layer_lo = in_stg.layer_lo;
            out_stg.layer_hi = in_stg.layer_hi;
            // Strictly private GDN + conv4 + tail + dead + ple + block_pos per agent (never shared!)
            out_stg.live = clone_checkpoint_deep(in_stg.live);
            out_stg.checkpoints.reserve(in_stg.checkpoints.size());
            for (const auto& cp : in_stg.checkpoints) out_stg.checkpoints.push_back(clone_checkpoint_deep(cp));
            out_stg.cvec = in_stg.cvec;
            out_stg.kv.resize(in_stg.kv.size());
            for (size_t l = 0; l < in_stg.kv.size(); ++l) {
                const ConversationKv& bkv = in_stg.kv[l];
                ConversationKv& dkv = out_stg.kv[l];
                dkv.format = bkv.format;
                dkv.cells = bkv.cells;
                dkv.heads = bkv.heads;
                dkv.head_dim = bkv.head_dim;
                dkv.page_size = bkv.page_size;
                dkv.pooled_rows = bkv.pooled_rows;
                dkv.idx_dim = bkv.idx_dim;
                dkv.dev_tag = 0;
                auto share_buf = [&](ConversationBuffer& d, const ConversationBuffer& b) {
                    if (b.empty()) return;
                    std::shared_ptr<const ConversationBuffer> alias(src, &b);
                    (void) d.attach_shared_prefix(std::move(alias), b.size(), b.size());
                };
                share_buf(dkv.k, bkv.k);
                share_buf(dkv.v, bkv.v);
                share_buf(dkv.k_scale, bkv.k_scale);
                share_buf(dkv.v_scale, bkv.v_scale);
                share_buf(dkv.pooled, bkv.pooled);
            }
        };
        clone_stage(*dst, *src);
        dst->stage_images.resize(src->stage_images.size());
        for (size_t s = 0; s < src->stage_images.size(); ++s) {
            clone_stage(dst->stage_images[s], src->stage_images[s]);
        }
        dst->base_ref = src;
        dst->base_tokens = static_cast<int64_t>(src->live.ids.size());
        dst->is_immutable_base = false;
        dst->from_nvme = true;
        return dst;
    }
#endif

    // Queue coalesced async write-behind (session or immutable base).
#ifdef STRATA_Q4_OPT
    bool enqueue_write(std::shared_ptr<SavedConversation> img, const std::string& raw_key,
                       bool is_base = false, const std::string& parent_base_key = {},
                       bool speculative_base = false, bool is_eviction = false,
                       NvmeWriteReason reason_override = NvmeWriteReason::Auto) {
        if (!active() || !img || cancel_writes_.load(std::memory_order_acquire)) return false;
        const std::string k = NvmePersistStore::normalize_key(raw_key);
        if (k.empty()) return false;
        // Drain all async GPU->host DMA copies once BEFORE locking mu_ or publishing img to base_cache_/write_queue_.
        img->wait_all_pending();
        const uint64_t seq = img->live.ids.size();
        const uint64_t img_bytes = img->bytes();
        const NvmeWriteReason reason = (reason_override != NvmeWriteReason::Auto)
            ? reason_override
            : (is_base ? NvmeWriteReason::Base
                       : ((is_eviction || img->evicted_from_ram) ? NvmeWriteReason::Eviction : NvmeWriteReason::IdleShadow));
        const bool is_shutdown = (reason == NvmeWriteReason::Shutdown);
        const bool evicting = (reason == NvmeWriteReason::Eviction) || is_eviction || img->evicted_from_ram;
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_.load(std::memory_order_acquire)) return false;
        if (is_base && store_.file_exists(store_.base_path(k))) {
            if (base_clone_cache_on_.load(std::memory_order_relaxed) && host_memory_allows_base(img_bytes)) {
                put_base_cache_locked(k, img);
            }
            return true; // write-once immutable base already persisted
        }
        if (!is_base) {
            auto it = committed_seq_.find(k);
            if (it != committed_seq_.end()) {
                if (it->second >= seq) return true;
                const uint64_t min_delta = nvme_flush_min_delta_tokens();
                if (!evicting && !is_shutdown && min_delta > 0 && it->second > 0 && (seq - it->second) < min_delta) {
                    return false;
                }
            }
        }
        const uint64_t kh = FlatCacheRingTable::hash_key(k);
        const uint16_t hits = flat_ring_.touch(kh, static_cast<uint32_t>(seq),
                                               static_cast<uint32_t>(std::max<uint64_t>(1, img_bytes >> 10)), is_base);
        const uint64_t cap = write_queue_cap_for(is_base);
        for (auto& q : write_queue_) {
            if (q.key == k && q.is_base == is_base) {
                if (q.image->live.ids.size() <= seq) {
                    const uint64_t cur = queued_write_bytes_.load(std::memory_order_acquire);
                    const uint64_t base_cur = cur >= q.bytes ? cur - q.bytes : 0;
                    if (!is_shutdown &&
                        (img_bytes > cap || base_cur > cap - img_bytes ||
                         (is_base && !host_memory_allows_base(img_bytes)))) {
                        spill_dropped_queue_full_.fetch_add(1, std::memory_order_relaxed);
                        return false;
                    }
                    const uint64_t old_res = q.reserved_tbw_bytes;
                    tbw_gov_.release_reservation(old_res);
                    if (!tbw_gov_.try_reserve(reason, img_bytes, seq, hits, nvme_delta_v2_enabled(), speculative_base)) {
                        tbw_gov_.restore_reservation(old_res);
                        return false;
                    }
                    if (is_base && base_clone_cache_on_.load(std::memory_order_relaxed)) {
                        put_base_cache_locked(k, img);
                    } else if (!is_base) {
                        auto ifit = in_flight_writes_.find(k);
                        if (ifit == in_flight_writes_.end() || !ifit->second || ifit->second->live.ids.size() <= seq) {
                            in_flight_writes_[k] = img;
                        }
                    }
                    queued_write_bytes_.store(base_cur + img_bytes, std::memory_order_release);
                    q.image = std::move(img);
                    q.parent_base_key = parent_base_key;
                    q.bytes = img_bytes;
                    q.reason = reason;
                    q.reserved_tbw_bytes = img_bytes;
                    refresh_bypass_preempt();
                }
                return true;
            }
        }
        const uint64_t cur = queued_write_bytes_.load(std::memory_order_acquire);
        if (!is_shutdown &&
            (img_bytes > cap || cur > cap - img_bytes ||
             (is_base && !host_memory_allows_base(img_bytes)))) {
            spill_dropped_queue_full_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        if (!tbw_gov_.try_reserve(reason, img_bytes, seq, hits, nvme_delta_v2_enabled(), speculative_base)) {
            return false;
        }
        if (is_base && base_clone_cache_on_.load(std::memory_order_relaxed)) {
            put_base_cache_locked(k, img);
        } else if (!is_base) {
            auto ifit = in_flight_writes_.find(k);
            if (ifit == in_flight_writes_.end() || !ifit->second || ifit->second->live.ids.size() <= seq) {
                in_flight_writes_[k] = img;
            }
        }
        queued_write_bytes_.fetch_add(img_bytes, std::memory_order_acq_rel);
        write_queue_.push_back(WriteJob{std::move(img), k, parent_base_key, is_base, img_bytes, reason, img_bytes});
        refresh_bypass_preempt();
        cv_write_.notify_one();
        return true;
    }

    /// Synchronous 1-at-a-time shutdown flush for NVME_FLUSH_ALL / graceful QUIT:
    /// bypasses 4 GiB write_queue_max_bytes_ and TBW Soft/Hard pauses (still debits actual bytes written),
    /// skips already-clean entries idempotently, and respects `deadline`.
    bool flush_entry_blocking_shutdown(
        const std::shared_ptr<SavedConversation>& img,
        const std::string& raw_key,
        const std::string& parent_base_key,
        std::chrono::steady_clock::time_point deadline,
        size_t* bytes_written_out = nullptr,
        bool* skipped_clean_out = nullptr,
        std::string* err_out = nullptr) {
        if (bytes_written_out) *bytes_written_out = 0;
        if (skipped_clean_out) *skipped_clean_out = false;
        if (err_out) err_out->clear();
        if (!active() || !img || stop_.load(std::memory_order_acquire) ||
            cancel_writes_.load(std::memory_order_acquire)) {
            if (err_out) *err_out = cancel_writes_.load(std::memory_order_acquire)
                ? "shutdown flush cancelled" : "nvme manager inactive";
            return false;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            if (err_out) *err_out = "shutdown flush deadline exceeded";
            return false;
        }
        const int64_t deadline_ns = deadline.time_since_epoch().count();
        struct ShutdownBusyGuard {
            std::atomic<bool>& flag;
            std::mutex& mu;
            std::condition_variable& cv;
            ShutdownBusyGuard(std::atomic<bool>& f, std::mutex& m, std::condition_variable& c)
                : flag(f), mu(m), cv(c) {
                flag.store(true, std::memory_order_release);
            }
            ~ShutdownBusyGuard() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    flag.store(false, std::memory_order_release);
                }
                cv.notify_all();
            }
        } busy_guard(shutdown_flush_busy_, mu_, cv_write_);
        const std::string k = NvmePersistStore::normalize_key(raw_key);
        if (k.empty()) {
            if (err_out) *err_out = "invalid session key";
            return false;
        }
        img->wait_all_pending();
        const uint64_t seq = img->live.ids.size();
        if (seq == 0) {
            if (skipped_clean_out) *skipped_clean_out = true;
            return true;
        }

        SessionFileIdentity id;
        spill_v2_detail::DeltaSessionState dst_state{};
        const bool use_delta = nvme_delta_v2_enabled();
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_.load(std::memory_order_acquire)) {
                if (err_out) *err_out = "stopped";
                return false;
            }
            if (tbw_gov_.force_ram_only_active() && TbwWriteGovernor::shutdown_respects_force_ram_only()) {
                if (err_out) *err_out = "force_ram_only active";
                return false;
            }
            const uint64_t clean_seq = img->io_guard
                ? img->io_guard->nvme_clean_seq.load(std::memory_order_acquire) : 0ULL;
            auto cit = committed_seq_.find(k);
            const uint64_t comm_seq = (cit != committed_seq_.end()) ? cit->second : 0ULL;
            if (clean_seq >= seq || comm_seq >= seq) {
                if (skipped_clean_out) *skipped_clean_out = true;
                return true;
            }
            id = id_;
            if (use_delta) {
                auto dit = delta_sessions_.find(k);
                if (dit != delta_sessions_.end()) dst_state = dit->second;
            }
        }

        SavedConversation::IoPin pin(*img);
        img->wait_all_pending();

        std::string err;
        const std::filesystem::path dst = store_.session_path(k);
        const std::filesystem::path lock_p = store_.session_shard_lock(k);
        if (dst.empty() || !store_.ensure_session_shard(k, err)) {
            if (err_out) *err_out = err.empty() ? "ensure_session_shard failed" : err;
            return false;
        }

        std::vector<SegmentPool::IoExtentPin> ext_pins;
        if (SegmentPool* sp = segment_pool(); sp != nullptr) {
            auto pin_buf = [&](const ConversationBuffer& buf) {
                buf.visit_all_backing_allocations([&](const uint8_t* ptr, size_t cap, size_t) {
                    if (ptr && cap && sp->contains(ptr)) ext_pins.emplace_back(sp, ptr, cap);
                    return true;
                });
            };
            auto pin_conv = [&](const SavedConversation& sc) {
                for (const auto& kv : sc.kv) {
                    pin_buf(kv.k); pin_buf(kv.v); pin_buf(kv.k_scale); pin_buf(kv.v_scale); pin_buf(kv.pooled);
                }
            };
            pin_conv(*img);
            for (const auto& stg : img->stage_images) pin_conv(stg);
        }

        size_t written = 0;
        bool write_ok = false;
        if (use_delta) {
            write_ok = spill_v2_detail::write_conversation_delta_v2(
                dst.string(), lock_p.string(), *img, id, k, parent_base_key,
                dst_state, &cancel_writes_, &stop_, written, err, deadline_ns);
        } else {
            SessionV2WriteOptions wo;
            wo.min_free_bytes = min_free_bytes_;
            wo.durable = true;
            wo.sync_parent_dir = false;
            wo.is_immutable_base = false;
            wo.session_key = k;
            wo.parent_base_key = parent_base_key;
            wo.layer_split = layer_split_;
            wo.tmp_dir = store_.tmp_dir().string();
            wo.shard_lock_path = lock_p.string();
            wo.cancel = &cancel_writes_;
            wo.cancel2 = &stop_;
            wo.deadline_steady_ns = deadline_ns;
            wo.preempt_readers = nullptr;
            wo.bypass_preempt = nullptr;
            wo.is_background = false;
            if (gdn_park_compress_mode() != GdnCompressMode::None) {
                const GdnCompressMode gmode = gdn_park_compress_mode();
                const uint64_t shash = FlatCacheRingTable::hash_key(k);
                const size_t n_stages = 1 + img->stage_images.size();
                std::vector<std::vector<uint8_t>> gdn_overrides(n_stages);
                auto compress_one = [&](const SavedConversation& sc, size_t sidx, uint32_t loff) {
                    if (!sc.live.gdn.empty()) {
                        std::vector<uint8_t> cblob;
                        GdnCompressMode amode = GdnCompressMode::None;
                        std::string cerr;
                        if (spill_v2_detail::compress_gdn_bytes(
                                sc, sc.live.gdn, gmode, false, shash, seq, loff, 0, cblob, amode, cerr) &&
                            cblob.size() < sc.live.gdn.size()) {
                            gdn_overrides[sidx] = std::move(cblob);
                        }
                    }
                };
                compress_one(*img, 0, 0);
                for (size_t si = 0; si < img->stage_images.size(); ++si) {
                    compress_one(img->stage_images[si], si + 1, static_cast<uint32_t>((si + 1) * 16));
                }
                wo.stage_live_gdn_overrides = &gdn_overrides;
                write_ok = session_file_write_v2(dst.string(), *img, id, written, err, wo);
                wo.stage_live_gdn_overrides = nullptr;
            } else {
                write_ok = session_file_write_v2(dst.string(), *img, id, written, err, wo);
            }
        }
        ext_pins.clear();

        if (!write_ok) {
            if (std::chrono::steady_clock::now() >= deadline && err.find("deadline") == std::string::npos) {
                err = "shutdown flush deadline exceeded (" + err + ")";
            }
            if (err_out) *err_out = err;
            return false;
        }
        img->ensure_io_guard().nvme_clean_seq.store(seq, std::memory_order_release);
        spill_write_bytes_leaf_.fetch_add(written, std::memory_order_relaxed);
        shutdown_flushes_.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            dirty_dirs_.insert(dst.parent_path().string());
            tbw_gov_.record_write(written, false);
            auto& prev = committed_seq_[k];
            if (seq > prev) prev = seq;
            if (use_delta) delta_sessions_[k] = dst_state;
        }
        if (bytes_written_out) *bytes_written_out = written;
        return true;
    }
#else
    bool enqueue_write(std::shared_ptr<SavedConversation> img, const std::string& raw_key,
                       bool is_base = false, const std::string& parent_base_key = {}) {
        if (!active() || !img || cancel_writes_.load(std::memory_order_acquire)) return false;
        const std::string k = NvmePersistStore::normalize_key(raw_key);
        if (k.empty()) return false;
        // Drain all async GPU->host DMA copies once BEFORE locking mu_ or publishing img to base_cache_/write_queue_.
        img->wait_all_pending();
        const uint64_t seq = img->live.ids.size();
        const uint64_t img_bytes = img->bytes();
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_.load(std::memory_order_acquire)) return false;
        if (is_base && base_clone_cache_on_.load(std::memory_order_relaxed)) {
            put_base_cache_locked(k, img);
        }
        if (is_base && store_.file_exists(store_.base_path(k))) {
            return true; // write-once immutable base already persisted
        }
        if (nvme_delta_v2_enabled()) {
            const uint64_t kh = FlatCacheRingTable::hash_key(k);
            const uint16_t hits = flat_ring_.touch(kh, static_cast<uint32_t>(seq),
                                                   static_cast<uint32_t>(std::max<uint64_t>(1, img_bytes >> 10)), is_base);
            if (!tbw_gov_.allow_write(is_base, seq, hits, img_bytes)) {
                return false;
            }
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
#endif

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

        const bool bcache_on = base_clone_cache_on_.load(std::memory_order_acquire);
        const bool bdirect_on = base_clone_direct_on_.load(std::memory_order_acquire);

        // Fast-path 1: If this is a BaseClone (or session missing on disk falling back to bk) and bk is already
        // in the bounded immutable base_cache_, validate in RAM (0 disk syscalls). Under STRATA_BASE_CLONE_DIRECT=1,
        // return HIT_RAM directly with zero DDR4 deep-copy; otherwise queue a DDR4 deep-copy task.
        if (bcache_on && is_base_clone && !bk.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_.load(std::memory_order_acquire)) return "MISS";
            if (const BaseCacheEntry* ce = find_base_cache_locked(bk)) {
                if (!validate_base_meta(ce->seq_len, ce->token_hash64, ce->prefix64_hash64, ce->token_sha256_hex,
                                        prompt_len, expect_seq, expect_prefix_hash64, expect_hash64, expect_sha)) {
                    hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                    return "MISS";
                }
                if (bdirect_on) {
                    return "HIT_RAM " + std::to_string(ce->seq_len);
                }
                auto task = std::make_shared<HydrateTask>();
                task->req_id = req_id;
                task->session_key = k;
                task->parent_base_key = bk;
                task->file_bytes = 0;
                task->is_base_clone = true;
                task->expect_seq = expect_seq;
                task->prompt_len = prompt_len;
                task->expect_prefix_hash64 = expect_prefix_hash64;
                task->expect_hash64 = expect_hash64;
                task->expect_sha = expect_sha;
                task->limits = limits;
                task->cached_base = ce->image;
                tasks_[req_id] = task;
                hydrates_in_flight_.fetch_add(1, std::memory_order_acq_rel);
                hydrates_total_.fetch_add(1, std::memory_order_relaxed);
                hydrate_queue_.push_front(task);
                cv_hydrate_.notify_one();
                return "QUEUED " + req_id;
            }
        }

        std::filesystem::path target;
        uint64_t fbytes = 0;
        bool using_base = false;
        bool found_delta_v2 = false;
        std::string delta_lock_path;
        if (is_base_clone) {
            if (bk.empty()) return "MISS";
            target = store_.base_path(bk);
            if (!store_.file_exists(target, &fbytes)) return "MISS";
            using_base = true;
        } else {
            if (!k.empty()) {
                target = store_.session_path(k);
#ifdef STRATA_Q4_OPT
                if (nvme_delta_v2_enabled()) {
                    const std::filesystem::path gdn_p = target.string() + ".gdn.slots";
                    uint64_t gbytes = 0;
                    if (store_.file_exists(gdn_p, &gbytes)) {
                        found_delta_v2 = true;
                        fbytes = gbytes;
                        delta_lock_path = store_.session_shard_lock(k).string();
                    }
                }
#endif
                if (!found_delta_v2 && !store_.file_exists(target, &fbytes)) target.clear();
            }
            if (target.empty() && !bk.empty()) {
                if (bcache_on) {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (!stop_.load(std::memory_order_acquire)) {
                        if (const BaseCacheEntry* ce = find_base_cache_locked(bk)) {
                            if (!validate_base_meta(ce->seq_len, ce->token_hash64, ce->prefix64_hash64, ce->token_sha256_hex,
                                                    prompt_len, expect_seq, expect_prefix_hash64, expect_hash64, expect_sha)) {
                                hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                                return "MISS";
                            }
                            if (bdirect_on) {
                                return "HIT_RAM " + std::to_string(ce->seq_len);
                            }
                            auto task = std::make_shared<HydrateTask>();
                            task->req_id = req_id;
                            task->session_key = k;
                            task->parent_base_key = bk;
                            task->file_bytes = 0;
                            task->is_base_clone = true;
                            task->expect_seq = expect_seq;
                            task->prompt_len = prompt_len;
                            task->expect_prefix_hash64 = expect_prefix_hash64;
                            task->expect_hash64 = expect_hash64;
                            task->expect_sha = expect_sha;
                            task->limits = limits;
                            task->cached_base = ce->image;
                            tasks_[req_id] = task;
                            hydrates_in_flight_.fetch_add(1, std::memory_order_acq_rel);
                            hydrates_total_.fetch_add(1, std::memory_order_relaxed);
                            hydrate_queue_.push_front(task);
                            cv_hydrate_.notify_one();
                            return "QUEUED " + req_id;
                        }
                    }
                }
                target = store_.base_path(bk);
                if (store_.file_exists(target, &fbytes)) using_base = true;
                else target.clear();
            }
            if (target.empty()) return "MISS";
        }

        const bool strict_base = is_base_clone || using_base;
        SessionV2HeaderInfo hinfo{};
        bool got_hinfo = false;

        // Reuse cached in-flight header when another follower is already probing/reading the same base_key.
        if (bcache_on && strict_base && !bk.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            auto bit = inflight_base_reads_.find(bk);
            if (bit != inflight_base_reads_.end() && bit->second.has_header) {
                hinfo = bit->second.hinfo;
                got_hinfo = true;
            }
        }

#ifdef STRATA_Q4_OPT
        if (found_delta_v2 && !strict_base) {
            PingPongGdnSlotHeader dhdr{};
            std::string perr;
            const auto skey32 = spill_v2_detail::key_to_bytes32(k);
            SessionFileIdentity cur_id;
            { std::lock_guard<std::mutex> lk(mu_); cur_id = id_; }
            bool compat_mismatch = false;
            if (!nvme_delta_v2_probe(target.string(), cur_id.model, cur_id.config, &skey32, dhdr, perr,
                                     nvme_delta_slot_bytes_default(), delta_lock_path, &compat_mismatch)) {
                if (!compat_mismatch &&
                    (perr.find("no valid slot header") != std::string::npos ||
                     perr.find("too small") != std::string::npos)) {
                    try_quarantine_corrupt_delta(target, k, delta_lock_path, cur_id, skey32);
                }
                hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                return "MISS";
            }
            if (expect_seq >= 0 && static_cast<int64_t>(dhdr.t_leaf) != expect_seq) {
                hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                return "MISS";
            }
            if (expect_prefix_hash64 != 0 && dhdr.version >= 3u && dhdr.prefix64_hash64 != 0 &&
                dhdr.prefix64_hash64 != expect_prefix_hash64) {
                hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                return "MISS";
            }
            if (prompt_len >= 0 && prompt_len < 64) {
                hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                return "MISS";
            }
        } else {
            // Fast fail-closed 12 KiB header check: verifies integrity + model_fp/config_fp provenance
            // before allocating SegmentPool slabs or queueing I/O. Compat mismatches leave files untouched -> MISS;
            // genuine header/size corruption is quarantined into <ns>/tmp/corrupt_* -> MISS.
            if (!got_hinfo) {
                std::string perr;
                if (!session_file_probe_v2(target.string(), hinfo, perr)) {
                    const bool is_corrupt =
                        perr.find("invalid v2 file size") != std::string::npos ||
                        perr.find("not STRSESS v2") != std::string::npos ||
                        perr.find("header checksum mismatch") != std::string::npos ||
                        perr.find("unsupported v2 header") != std::string::npos ||
                        (perr.empty() && hinfo.total_file_bytes != 0);
                    if (is_corrupt) {
                        const std::string lock_p = strict_base
                            ? store_.base_shard_lock().string()
                            : store_.session_shard_lock(k).string();
                        try_quarantine_corrupt_v2(target, k, strict_base, lock_p);
                    }
                    hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                    return "MISS";
                }
                got_hinfo = true;
            }
            SessionFileIdentity cur_id;
            { std::lock_guard<std::mutex> lk(mu_); cur_id = id_; }
            if ((cur_id.model != 0 && hinfo.model_fp != cur_id.model) ||
                (cur_id.config != 0 && hinfo.config_fp != cur_id.config)) {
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
            if (strict_base) {
                if (prompt_len >= 0 && static_cast<int64_t>(hinfo.seq_len) > prompt_len) {
                    hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                    return "MISS";
                }
                if (expect_hash64 != 0 && hinfo.token_hash64 != 0 &&
                    hinfo.token_hash64 != expect_hash64) {
                    hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                    return "MISS";
                }
            } else {
                // H2: non-base session hydrate gates on prefix64_hash64 + minimum prompt tokens,
                // allowing <think>-stripped Turn-2 prompts (where seq_len > prompt_len) to rewind via checkpoints.
                if (prompt_len >= 0 && prompt_len < 64) {
                    hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                    return "MISS";
                }
            }
        }
#else
        // Fast fail-closed 12 KiB header check before allocating SegmentPool slabs or queueing I/O.
        if (prompt_len >= 0 || expect_seq >= 0 || expect_prefix_hash64 != 0 || expect_hash64 != 0) {
            if (!got_hinfo) {
                std::string perr;
                if (!session_file_probe_v2(target.string(), hinfo, perr)) {
                    hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                    return "MISS";
                }
                got_hinfo = true;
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
            if (strict_base) {
                if (prompt_len >= 0 && static_cast<int64_t>(hinfo.seq_len) > prompt_len) {
                    hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                    return "MISS";
                }
                if (expect_hash64 != 0 && hinfo.token_hash64 != 0 &&
                    hinfo.token_hash64 != expect_hash64) {
                    hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                    return "MISS";
                }
            } else {
                // H2: non-base session hydrate gates on prefix64_hash64 + minimum prompt tokens,
                // allowing <think>-stripped Turn-2 prompts (where seq_len > prompt_len) to rewind via checkpoints.
                if (prompt_len >= 0 && prompt_len < 64) {
                    hydrate_skips_.fetch_add(1, std::memory_order_relaxed);
                    return "MISS";
                }
            }
        }
#endif

        auto task = std::make_shared<HydrateTask>();
        task->req_id = req_id;
        task->session_key = k;
        task->parent_base_key = bk;
        task->path = target;
        task->file_bytes = fbytes;
        task->is_base_clone = strict_base;
#ifdef STRATA_Q4_OPT
        task->use_delta_v2 = (!strict_base && found_delta_v2);
        if (task->use_delta_v2) task->shard_lock_path = delta_lock_path;
#endif
        task->expect_seq = expect_seq;
        task->prompt_len = prompt_len;
        task->expect_prefix_hash64 = expect_prefix_hash64;
        task->expect_hash64 = expect_hash64;
        task->expect_sha = expect_sha;
        task->limits = limits;

        bool wake_one = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_.load(std::memory_order_acquire)) return "MISS";
            tasks_[req_id] = task;
            hydrates_in_flight_.fetch_add(1, std::memory_order_acq_rel);
            hydrates_total_.fetch_add(1, std::memory_order_relaxed);

            if (bcache_on && strict_base && !bk.empty()) {
                if (const BaseCacheEntry* ce = find_base_cache_locked(bk)) {
                    task->cached_base = ce->image;
                    task->file_bytes = 0;
                    hydrate_queue_.push_front(task);
                    wake_one = true;
                } else if (auto it = inflight_base_reads_.find(bk); it != inflight_base_reads_.end()) {
                    if (got_hinfo && !it->second.has_header) {
                        it->second.hinfo = hinfo;
                        it->second.has_header = true;
                    }
                    it->second.waiters.push_back(task);
                } else {
                    InflightBaseRead grp;
                    grp.has_header = got_hinfo;
                    grp.hinfo = hinfo;
                    inflight_base_reads_.emplace(bk, std::move(grp));
                    task->is_base_leader = true;
                    hydrate_queue_.push_back(task);
                    std::stable_sort(hydrate_queue_.begin(), hydrate_queue_.end(),
                                     [](const std::shared_ptr<HydrateTask>& a, const std::shared_ptr<HydrateTask>& b) {
                                         return a->file_bytes < b->file_bytes;
                                     });
                    wake_one = true;
                }
            } else {
                hydrate_queue_.push_back(task);
                std::stable_sort(hydrate_queue_.begin(), hydrate_queue_.end(),
                                 [](const std::shared_ptr<HydrateTask>& a, const std::shared_ptr<HydrateTask>& b) {
                                     return a->file_bytes < b->file_bytes;
                                 });
                wake_one = true;
            }
        }
        if (wake_one) cv_hydrate_.notify_one();
        return "QUEUED " + req_id;
    }

    HydratePollState poll_hydrate(const std::string& req_id, std::shared_ptr<SavedConversation>& out_conv,
                                  size_t& out_tokens, std::string& out_err, bool* already_installed = nullptr) {
        if (already_installed) *already_installed = false;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = tasks_.find(req_id);
        if (it == tasks_.end()) return HydratePollState::NotFound;
        auto task = it->second;
        if (task->state == HydratePollState::Pending) return HydratePollState::Pending;
        const HydratePollState st = task->state;
        if (already_installed) *already_installed = task->installed_in_cache;
        out_conv = std::move(task->result);
        out_tokens = out_conv ? out_conv->live.ids.size() : task->out_tokens;
        out_err = task->error;
        if (!pushed_ready_.empty()) {
            pushed_ready_.erase(
                std::remove_if(pushed_ready_.begin(), pushed_ready_.end(),
                               [&](const PushedHydrate& p) { return p.req_id == req_id; }),
                pushed_ready_.end());
        }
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
            return (write_queue_.empty() && !write_busy_ &&
                    !shutdown_flush_busy_.load(std::memory_order_acquire)) ||
                   stop_.load();
        });
    }

    void cancel_and_drain_writes() {
        cancel_writes_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
#ifdef STRATA_Q4_OPT
            for (const auto& q : write_queue_) tbw_gov_.release_reservation(q.reserved_tbw_bytes);
#endif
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
#ifdef STRATA_Q4_OPT
            for (const auto& q : write_queue_) tbw_gov_.release_reservation(q.reserved_tbw_bytes);
#endif
            write_queue_.clear();
            in_flight_writes_.clear();
            hydrate_queue_.clear();
            inflight_base_reads_.clear();
            pushed_ready_.clear();
            tasks_.clear();
            base_cache_.clear();
            base_cache_bytes_ = 0;
#ifdef STRATA_Q4_OPT
            pending_base_captures_.clear();
#endif
            queued_write_bytes_.store(0, std::memory_order_release);
        }
        cv_write_.notify_all();
        cv_hydrate_.notify_all();
        cv_pause_.notify_all();
#ifdef STRATA_Q4_OPT
        pending_base_cv_.notify_all();
#endif
        for (auto& th : hydrate_threads_) {
            if (th.joinable()) th.join();
        }
        hydrate_threads_.clear();
        if (write_thread_.joinable()) write_thread_.join();
#ifdef STRATA_Q4_OPT
        if (store_.is_open()) {
            (void) tbw_gov_.save_state_file((store_.base_root() / "tbw_governor_state.json").string());
        }
#endif
        flush_dirty_dirs();
        store_.close();
        started_ = false;
    }

private:
    static constexpr size_t kMaxBaseCacheEntries = 2;
    static constexpr uint64_t kMaxBaseCacheBytes = uint64_t(2048) << 20;

#ifdef STRATA_Q4_OPT
    static bool is_genuine_v2_corruption(const std::string& perr, const SessionV2HeaderInfo& hinfo) noexcept {
        return perr.find("invalid v2 file size") != std::string::npos ||
               perr.find("not STRSESS v2") != std::string::npos ||
               perr.find("header checksum mismatch") != std::string::npos ||
               perr.find("unsupported v2 header") != std::string::npos ||
               (perr.empty() && hinfo.total_file_bytes != 0);
    }

    void quarantine_path_unlocked(const std::filesystem::path& p) const noexcept {
        if (p.empty() || !store_.is_open()) return;
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec)) return;
        const uint64_t ts = static_cast<uint64_t>(std::max<std::time_t>(0, std::time(nullptr)));
        // Suffix .tmp so NvmePersistStore::open() automatically sweeps quarantined files on restart.
        const std::filesystem::path dst = store_.tmp_dir() /
            ("corrupt_" + p.filename().string() + "_" + std::to_string(ts) + ".tmp");
        std::filesystem::rename(p, dst, ec);
    }

    void try_quarantine_corrupt_delta(const std::filesystem::path& base_prefix,
                                      const std::string& norm_key,
                                      const std::string& lock_path,
                                      const SessionFileIdentity& cur_id,
                                      const std::array<uint8_t, 32>& skey32) const noexcept {
        if (base_prefix.empty() || !store_.is_open()) return;
#if !defined(_WIN32)
        delta_v2_detail::ScopedShardLock shard_lk(lock_path, false);
#else
        (void) lock_path;
#endif
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!norm_key.empty() && in_flight_writes_.find(norm_key) != in_flight_writes_.end()) return;
        }
        PingPongGdnSlotHeader dhdr2{};
        std::string perr2;
        bool compat_mismatch2 = false;
        // Lock already held exclusively; re-probe with empty shard_lock_path to prevent TOCTOU race.
        if (nvme_delta_v2_probe(base_prefix.string(), cur_id.model, cur_id.config, &skey32, dhdr2, perr2,
                                nvme_delta_slot_bytes_default(), "", &compat_mismatch2)) {
            return;
        }
        if (compat_mismatch2) return;
        if (perr2.find("no valid slot header") == std::string::npos &&
            perr2.find("too small") == std::string::npos) {
            return;
        }
        quarantine_path_unlocked(std::filesystem::path(base_prefix.string() + ".gdn.slots"));
        quarantine_path_unlocked(std::filesystem::path(base_prefix.string() + ".qsa.delta"));
    }

    void try_quarantine_corrupt_v2(const std::filesystem::path& target,
                                   const std::string& norm_key,
                                   bool strict_base,
                                   const std::string& lock_path) const noexcept {
        if (target.empty() || !store_.is_open()) return;
#if !defined(_WIN32)
        delta_v2_detail::ScopedShardLock shard_lk(lock_path, false);
#else
        (void) lock_path;
#endif
        if (!strict_base && !norm_key.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            if (in_flight_writes_.find(norm_key) != in_flight_writes_.end()) return;
        }
        SessionV2HeaderInfo hinfo2{};
        std::string perr2;
        if (session_file_probe_v2(target.string(), hinfo2, perr2)) return;
        if (!is_genuine_v2_corruption(perr2, hinfo2)) return;
        quarantine_path_unlocked(target);
    }
#endif

    struct WriteJob {
        std::shared_ptr<SavedConversation> image;
        std::string key;
        std::string parent_base_key;
        bool is_base = false;
        uint64_t bytes = 0;
#ifdef STRATA_Q4_OPT
        NvmeWriteReason reason = NvmeWriteReason::Eviction;
        uint64_t reserved_tbw_bytes = 0;
#endif
    };

    struct HydrateTask {
        std::string req_id;
        std::string session_key;
        std::string parent_base_key;
        std::filesystem::path path;
        uint64_t file_bytes = 0;
        bool is_base_clone = false;
        bool is_base_leader = false;
        bool use_delta_v2 = false;
        std::string shard_lock_path;
        int64_t expect_seq = -1;
        int64_t prompt_len = -1;
        uint64_t expect_prefix_hash64 = 0;
        uint64_t expect_hash64 = 0;
        std::string expect_sha;
        SessionReadLimits limits;
        std::shared_ptr<const SavedConversation> cached_base;
        HydratePollState state = HydratePollState::Pending;
        bool installed_in_cache = false;
        size_t out_tokens = 0;
        uint64_t completed_ms = 0;
        std::string error;
        std::shared_ptr<SavedConversation> result;
    };

    struct BaseCacheEntry {
        std::string base_key;
        std::shared_ptr<const SavedConversation> image;
        uint64_t bytes = 0;
        uint64_t seq_len = 0;
        uint64_t token_hash64 = 0;
        uint64_t prefix64_hash64 = 0;
        std::string token_sha256_hex;
        uint64_t lru_tick = 0;
        uint32_t last_seen_s = 0;
        uint16_t hits = 1;
    };

    struct InflightBaseRead {
        bool has_header = false;
        SessionV2HeaderInfo hinfo{};
        std::vector<std::shared_ptr<HydrateTask>> waiters;
    };

    static void clone_buffer_over_segpool(const ConversationBuffer& src, ConversationBuffer& dst) {
        const size_t sz = src.size();
        dst.resize_for_overwrite(sz);
        if (sz == 0) return;
        (void) src.visit(0, sz, [&](const uint8_t* sp, size_t n, size_t at) {
            return dst.visit(at, n, [&](uint8_t* dp, size_t dn, size_t dat) {
                std::memcpy(dp, sp + (dat - at), dn);
                return true;
            });
        });
        progress_beat();
    }

    static ConversationCheckpoint clone_checkpoint_deep(const ConversationCheckpoint& c) {
#ifdef STRATA_Q4_OPT
        if (c.is_shared()) {
            ConversationCheckpoint o = c;
            o.pinned = false;
            return o;
        }
#endif
        ConversationCheckpoint o;
        o.ids = c.ids;
        o.imgs = c.imgs;
        o.gdn = c.gdn;
        o.ple = c.ple;
        o.tails = c.tails;
        o.dead = c.dead;
        o.block_pos = c.block_pos;
        o.dead_fp16 = c.dead_fp16;
        o.used = c.used;
        o.dev_tag = 0;
        o.pinned = false;
        o.plan = c.plan;
        o.stage_parts.reserve(c.stage_parts.size());
        for (const auto& p : c.stage_parts) o.stage_parts.push_back(clone_checkpoint_deep(p));
        return o;
    }

    static ConversationKv clone_kv_deep(const ConversationKv& src) {
        ConversationKv dst;
        dst.format = src.format;
        dst.cells = src.cells;
        dst.heads = src.heads;
        dst.head_dim = src.head_dim;
        dst.page_size = src.page_size;
        dst.pooled_rows = src.pooled_rows;
        dst.idx_dim = src.idx_dim;
        dst.dev_tag = 0;
        clone_buffer_over_segpool(src.k, dst.k);
        clone_buffer_over_segpool(src.v, dst.v);
        clone_buffer_over_segpool(src.k_scale, dst.k_scale);
        clone_buffer_over_segpool(src.v_scale, dst.v_scale);
        clone_buffer_over_segpool(src.pooled, dst.pooled);
        return dst;
    }

    static bool validate_base_meta(uint64_t seq_len, uint64_t tok_h64, uint64_t p64_h64,
                                   const std::string& tok_sha_hex,
                                   int64_t prompt_len, int64_t expect_seq,
                                   uint64_t expect_prefix_hash64, uint64_t expect_hash64,
                                   const std::string& expect_sha) {
        if (prompt_len >= 0 && static_cast<int64_t>(seq_len) > prompt_len) return false;
        if (expect_seq >= 0 && static_cast<int64_t>(seq_len) != expect_seq) return false;
        if (expect_prefix_hash64 != 0 && p64_h64 != 0 && p64_h64 != expect_prefix_hash64) return false;
        if (expect_hash64 != 0 && tok_h64 != 0 && tok_h64 != expect_hash64) return false;
        if (!expect_sha.empty() && !tok_sha_hex.empty() && expect_sha != tok_sha_hex) return false;
        return true;
    }

    const BaseCacheEntry* find_base_cache_locked(const std::string& bk) {
        const uint32_t now_s = FlatCacheRingTable::steady_seconds_now();
        for (auto& e : base_cache_) {
            if (e.base_key == bk) {
                e.lru_tick = ++base_lru_clock_;
                e.last_seen_s = now_s;
                if (e.hits < UINT16_MAX) ++e.hits;
                if (segpool_v2_enabled()) {
                    flat_ring_.touch(FlatCacheRingTable::hash_key(bk), static_cast<uint32_t>(e.seq_len),
                                     static_cast<uint32_t>(std::max<uint64_t>(1, e.bytes >> 10)), true, now_s);
                }
                return &e;
            }
        }
        return nullptr;
    }

    uint64_t evict_base_cache_for_pressure_locked(uint64_t want_bytes) {
        uint64_t freed = 0;
        const uint32_t now_s = FlatCacheRingTable::steady_seconds_now();
        while (!base_cache_.empty() && freed < want_bytes) {
            auto victim = std::min_element(base_cache_.begin(), base_cache_.end(),
                                           [now_s](const BaseCacheEntry& a, const BaseCacheEntry& c) {
                                               const uint64_t sa = FlatCacheRingTable::decay_score(
                                                   a.hits, static_cast<uint32_t>(a.seq_len), a.bytes, true, a.last_seen_s, now_s);
                                               const uint64_t sc = FlatCacheRingTable::decay_score(
                                                   c.hits, static_cast<uint32_t>(c.seq_len), c.bytes, true, c.last_seen_s, now_s);
                                               return sa != sc ? sa < sc : a.lru_tick < c.lru_tick;
                                           });
            freed += victim->bytes;
            base_cache_bytes_ -= std::min(base_cache_bytes_, victim->bytes);
            base_cache_.erase(victim);
        }
        return freed;
    }

    void put_base_cache_locked(const std::string& bk, std::shared_ptr<const SavedConversation> img) {
        if (bk.empty() || !img) return;
        const uint64_t b = img->bytes();
        const bool v2 = segpool_v2_enabled();
        const uint64_t byte_cap = v2 ? unified_base_budget_bytes_ : kMaxBaseCacheBytes;
        const uint32_t now_s = FlatCacheRingTable::steady_seconds_now();
        if (b > byte_cap) return;
        for (auto& e : base_cache_) {
            if (e.base_key == bk) {
                e.lru_tick = ++base_lru_clock_;
                e.last_seen_s = now_s;
                if (e.hits < UINT16_MAX) ++e.hits;
                return;
            }
        }
        if (v2) {
            // Phase 1A (STRATA_SEGPOOL_V2=1): uncapped entry count; unified byte budget + integer decay eviction.
            if (base_cache_bytes_ + b > byte_cap) {
                (void) evict_base_cache_for_pressure_locked((base_cache_bytes_ + b) - byte_cap);
            }
        } else {
            while (!base_cache_.empty() &&
                   (base_cache_.size() >= kMaxBaseCacheEntries || base_cache_bytes_ + b > kMaxBaseCacheBytes)) {
                auto victim = std::min_element(base_cache_.begin(), base_cache_.end(),
                                               [](const BaseCacheEntry& a, const BaseCacheEntry& c) {
                                                   return a.lru_tick < c.lru_tick;
                                               });
                base_cache_bytes_ -= std::min(base_cache_bytes_, victim->bytes);
                base_cache_.erase(victim);
            }
        }
        BaseCacheEntry entry;
        entry.base_key = bk;
        entry.image = std::move(img);
        entry.bytes = b;
        entry.seq_len = entry.image->live.ids.size();
        entry.token_hash64 = session_hash64(entry.image->live.ids.data(), entry.seq_len * sizeof(int32_t), 0);
        entry.prefix64_hash64 = session_hash64(
            entry.image->live.ids.data(), std::min<size_t>(64, entry.seq_len) * sizeof(int32_t), 0);
        entry.token_sha256_hex = session_tokens_sha256_hex(entry.image->live.ids);
        entry.lru_tick = ++base_lru_clock_;
        entry.last_seen_s = now_s;
        entry.hits = v2 ? flat_ring_.touch(FlatCacheRingTable::hash_key(bk), static_cast<uint32_t>(entry.seq_len),
                                           static_cast<uint32_t>(std::max<uint64_t>(1, b >> 10)), true, now_s) : 1;
        base_cache_bytes_ += b;
        base_cache_.push_back(std::move(entry));
    }

    void prune_stale_tasks_locked() {
        if (tasks_.size() <= 32) return;
        const uint64_t now = SavedConversation::steady_ms_now();
        for (auto it = tasks_.begin(); it != tasks_.end();) {
            const auto& t = it->second;
            if (t && t->state != HydratePollState::Pending &&
                t->completed_ms != 0 && now > t->completed_ms + 30000ULL) {
                it = tasks_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void finish_hydrate_task(const std::shared_ptr<HydrateTask>& task, bool ok,
                             std::shared_ptr<SavedConversation> conv, const std::string& err) {
        const size_t toks = (ok && conv) ? conv->live.ids.size() : 0;
        HydrateDoneCallback cb;
        {
            std::lock_guard<std::mutex> lk(mu_);
            task->completed_ms = SavedConversation::steady_ms_now();
            task->out_tokens = toks;
            if (ok && conv) {
                task->result = conv;
                if (hydrate_push_on_.load(std::memory_order_relaxed)) {
                    pushed_ready_.push_back(PushedHydrate{task->req_id, conv});
                }
                task->state = HydratePollState::Ready;
            } else {
                task->error = err.empty() ? "hydrate failed" : err;
                task->state = HydratePollState::Failed;
            }
            prune_stale_tasks_locked();
            if (hydrate_push_on_.load(std::memory_order_relaxed) && on_hydrate_done_) {
                cb = on_hydrate_done_;
            }
        }
        hydrates_in_flight_.fetch_sub(1, std::memory_order_acq_rel);
        if (cb) {
            cb(task->req_id, ok && toks > 0, toks);
        }
    }

    void finish_base_direct_task(const std::shared_ptr<HydrateTask>& task, bool ok, size_t toks, const std::string& err) {
        const size_t n_tok = ok ? toks : 0;
        HydrateDoneCallback cb;
        {
            std::lock_guard<std::mutex> lk(mu_);
            task->completed_ms = SavedConversation::steady_ms_now();
            task->out_tokens = n_tok;
            if (ok && n_tok > 0) {
                task->installed_in_cache = true;
                task->state = HydratePollState::Ready;
            } else {
                task->error = err.empty() ? "hydrate failed" : err;
                task->state = HydratePollState::Failed;
            }
            prune_stale_tasks_locked();
            if (hydrate_push_on_.load(std::memory_order_relaxed) && on_hydrate_done_) {
                cb = on_hydrate_done_;
            }
        }
        hydrates_in_flight_.fetch_sub(1, std::memory_order_acq_rel);
        if (cb) {
            cb(task->req_id, ok && n_tok > 0, n_tok);
        }
    }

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

#ifdef STRATA_Q4_OPT
            bool committed_tbw_res = false;
            bool force_ram_now = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                force_ram_now = tbw_gov_.force_ram_only_active() &&
                                (job.reason != NvmeWriteReason::Shutdown ||
                                 TbwWriteGovernor::shutdown_respects_force_ram_only());
            }
            if (!stop_.load(std::memory_order_acquire) && !cancel_writes_.load(std::memory_order_acquire) &&
                !force_ram_now && job.image) {
#else
            if (!stop_.load(std::memory_order_acquire) && !cancel_writes_.load(std::memory_order_acquire) && job.image) {
#endif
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

                    // Phase 1A: Pin all SegPool extents backing this image so MADV_DONTNEED never fires during O_DIRECT.
                    std::vector<SegmentPool::IoExtentPin> ext_pins;
                    if (SegmentPool* sp = segment_pool(); sp != nullptr) {
                        auto pin_buf = [&](const ConversationBuffer& buf) {
#ifdef STRATA_Q4_OPT
                            buf.visit_all_backing_allocations([&](const uint8_t* ptr, size_t cap, size_t) {
                                if (ptr && cap && sp->contains(ptr)) ext_pins.emplace_back(sp, ptr, cap);
                                return true;
                            });
#else
                            buf.visit_allocations([&](const uint8_t* ptr, size_t cap, size_t) {
                                if (ptr && cap && sp->contains(ptr)) ext_pins.emplace_back(sp, ptr, cap);
                                return true;
                            });
#endif
                        };
                        auto pin_conv = [&](const SavedConversation& sc) {
                            for (const auto& kv : sc.kv) {
                                pin_buf(kv.k); pin_buf(kv.v); pin_buf(kv.k_scale); pin_buf(kv.v_scale); pin_buf(kv.pooled);
                            }
                        };
                        pin_conv(*job.image);
                        for (const auto& stg : job.image->stage_images) pin_conv(stg);
                    }
                    size_t written = 0;
                    bool write_ok = false;
#ifdef STRATA_Q4_OPT
                    if (!job.is_base && nvme_delta_v2_enabled()) {
                        spill_v2_detail::DeltaSessionState dst_state{};
                        {
                            std::lock_guard<std::mutex> lk(mu_);
                            auto it = delta_sessions_.find(job.key);
                            if (it != delta_sessions_.end()) dst_state = it->second;
                        }
                        write_ok = spill_v2_detail::write_conversation_delta_v2(
                            dst.string(), lock_p.string(), *job.image, id, job.key, job.parent_base_key,
                            dst_state, &cancel_writes_, &job.image->ensure_io_guard().io_cancel, written, err);
                        if (write_ok) {
                            std::lock_guard<std::mutex> lk(mu_);
                            delta_sessions_[job.key] = dst_state;
                        }
                    } else if (gdn_park_compress_mode() != GdnCompressMode::None) {
                        const GdnCompressMode gmode = gdn_park_compress_mode();
                        const uint64_t shash = FlatCacheRingTable::hash_key(job.key);
                        const uint64_t tseq = job.image->live.ids.size();
                        const size_t n_stages = 1 + job.image->stage_images.size();
                        std::vector<std::vector<uint8_t>> gdn_overrides(n_stages);
                        auto compress_one = [&](const SavedConversation& sc, size_t sidx, uint32_t loff) {
                            if (!sc.live.gdn.empty()) {
                                std::vector<uint8_t> cblob;
                                GdnCompressMode amode = GdnCompressMode::None;
                                std::string cerr;
                                if (spill_v2_detail::compress_gdn_bytes(
                                        sc, sc.live.gdn, gmode, job.is_base, shash, tseq, loff, 0, cblob, amode, cerr) &&
                                    cblob.size() < sc.live.gdn.size()) {
                                    gdn_overrides[sidx] = std::move(cblob);
                                }
                            }
                        };
                        compress_one(*job.image, 0, 0);
                        for (size_t si = 0; si < job.image->stage_images.size(); ++si) {
                            compress_one(job.image->stage_images[si], si + 1, static_cast<uint32_t>((si + 1) * 16));
                        }
                        wo.stage_live_gdn_overrides = &gdn_overrides;
                        write_ok = session_file_write_v2(dst.string(), *job.image, id, written, err, wo);
                        wo.stage_live_gdn_overrides = nullptr;
                    } else
#endif
                    {
                        write_ok = session_file_write_v2(dst.string(), *job.image, id, written, err, wo);
                    }
                    ext_pins.clear();
                    if (write_ok) {
                        const uint64_t seq = job.image->live.ids.size();
                        job.image->ensure_io_guard().nvme_clean_seq.store(seq, std::memory_order_release);
                        if (job.is_base) spill_write_bytes_base_.fetch_add(written, std::memory_order_relaxed);
                        else spill_write_bytes_leaf_.fetch_add(written, std::memory_order_relaxed);
                        uint64_t pace_ms = 0;
#ifdef STRATA_Q4_OPT
                        std::string tbw_persist_path;
                        TbwWriteGovernor::PersistSnapshot tbw_persist_snap;
                        bool do_tbw_persist = false;
#endif
                        {
                            std::lock_guard<std::mutex> lk(mu_);
                            dirty_dirs_.insert(dst.parent_path().string());
#ifdef STRATA_Q4_OPT
                            tbw_gov_.commit_reservation(job.reserved_tbw_bytes, written, job.is_base);
                            committed_tbw_res = true;
                            do_tbw_persist = tbw_gov_.prepare_periodic_persist(tbw_persist_path, tbw_persist_snap);
                            tbw_gov_.maybe_log_regime_transition(tbw_gov_.regime());
                            pace_ms = tbw_gov_.soft_pace_delay_ms(job.is_base, written);
#else
                            tbw_gov_.record_write(written, job.is_base);
                            if (nvme_delta_v2_enabled()) pace_ms = tbw_gov_.soft_pace_delay_ms(job.is_base, written);
#endif
                            if (!job.is_base) {
                                auto& prev = committed_seq_[job.key];
                                if (seq > prev) prev = seq;
                            }
                        }
#ifdef STRATA_Q4_OPT
                        if (do_tbw_persist) {
                            (void) TbwWriteGovernor::write_snapshot_file(tbw_persist_path, tbw_persist_snap);
                        }
#endif
                        emit_metrics_log();
                        if (pace_ms > 0) {
                            std::unique_lock<std::mutex> plk(mu_);
                            cv_pause_.wait_for(plk, std::chrono::milliseconds(std::min<uint64_t>(pace_ms, 5000ULL)),
                                               [&] { return stop_.load(std::memory_order_acquire) || cancel_writes_.load(std::memory_order_acquire); });
                        }
                    } else if (job.image->ensure_io_guard().io_cancel.load(std::memory_order_acquire)) {
                        spill_cancelled_.fetch_add(1, std::memory_order_relaxed);
                        emit_metrics_log();
                    }
                }
            }

            bool queue_drained = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
#ifdef STRATA_Q4_OPT
                if (!committed_tbw_res) tbw_gov_.release_reservation(job.reserved_tbw_bytes);
#endif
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

            // Case 1: Deep-copy from immutable base_cache_ in DDR4 over SegmentPool (0 NVMe reads),
            // or zero-copy completion under STRATA_BASE_CLONE_DIRECT=1 when cached in base_cache_.
            if (task->cached_base) {
                if (base_clone_direct_on_.load(std::memory_order_acquire) &&
                    find_base_cache(task->parent_base_key) != nullptr) {
                    const size_t btoks = task->cached_base->live.ids.size();
                    task->cached_base.reset();
                    finish_base_direct_task(task, true, btoks, "");
                    continue;
                }
                std::string cerr;
                std::shared_ptr<SavedConversation> conv;
                bool ok = true;
                if (task->limits.admit) {
                    const uint64_t need = session_read_peak_bytes(task->cached_base->bytes());
                    if (!task->limits.admit(need, cerr)) ok = false;
                }
                if (ok) {
                    try {
#ifdef STRATA_Q4_OPT
                        conv = conv_ram_base_dedup_enabled()
                            ? clone_saved_conversation_dedup(task->cached_base)
                            : clone_saved_conversation_deep(*task->cached_base);
#else
                        conv = clone_saved_conversation_deep(*task->cached_base);
#endif
                        if (!task->session_key.empty()) conv->nvme_key = task->session_key;
                        conv->is_immutable_base = false;
                        conv->parent_base_key = task->parent_base_key;
                        conv->from_nvme = true;
                    } catch (const std::bad_alloc&) {
                        ok = false;
                        cerr = "base clone host allocation failed";
                    }
                }
                task->cached_base.reset();
                finish_hydrate_task(task, ok, std::move(conv), cerr);
                continue;
            }

            active_readers_.fetch_add(1, std::memory_order_acq_rel);
            refresh_foreground_busy();

            auto loaded = std::make_shared<SavedConversation>();
            size_t read_bytes = 0;
            std::string err;
            SessionV2ReadOptions ro;
            ro.expect_seq = task->expect_seq;
            ro.prompt_len = task->prompt_len;
            ro.expect_prefix_hash64 = task->expect_prefix_hash64;
            ro.expect_hash64 = task->expect_hash64;
            ro.expect_token_sha256_hex = task->expect_sha;
            ro.is_base_clone = task->is_base_clone;
            ro.touch_mtime = false; // deferred after Ready so utimensat stays off TTFT critical path
            ro.cancel = &stop_;
            ro.active_readers = nullptr; // already counted above

            bool ok = false;
            try {
#ifdef STRATA_Q4_OPT
                if (task->use_delta_v2) {
                    spill_v2_detail::DeltaSessionState restored_st{};
                    ok = spill_v2_detail::read_conversation_delta_v2(
                        task->path.string(), task->shard_lock_path, id, task->session_key, ro, *loaded, read_bytes, err,
                        &restored_st);
                    if (ok && !task->session_key.empty()) {
                        std::lock_guard<std::mutex> lk(mu_);
                        auto& cur = delta_sessions_[task->session_key];
                        if (restored_st.commit_seq >= cur.commit_seq) {
                            cur = restored_st;
                        }
                    }
                } else
#endif
                {
#ifdef STRATA_Q4_OPT
                    if (nvme_stream_hydrate_enabled()) {
                        ok = stream_hydrate_detail::stream_read_v2_to_conversation(
                            task->path.string(), id, *loaded, read_bytes, err, task->limits, ro);
                    } else {
                        ok = session_file_read_v2(task->path.string(), id, *loaded, read_bytes, err, task->limits, ro);
                        if (ok) {
                            std::string derr;
                            if (!spill_v2_detail::decompress_conv_gdn_inplace(*loaded, derr)) {
                                ok = false;
                                err = derr;
                            }
                        }
                    }
#else
                    ok = session_file_read_v2(task->path.string(), id, *loaded, read_bytes, err, task->limits, ro);
#endif
                }
            } catch (const std::bad_alloc&) {
                ok = false;
                err = "hydrate host allocation failed";
            }

            if (ok) {
                spill_read_bytes_.fetch_add(read_bytes, std::memory_order_relaxed);
                emit_metrics_log();
#ifndef _WIN32
                if (task->use_delta_v2) {
                    const std::string gdn_p = task->path.string() + ".gdn.slots";
                    (void) ::utimensat(AT_FDCWD, gdn_p.c_str(), nullptr, AT_SYMLINK_NOFOLLOW);
                } else {
                    (void) ::utimensat(AT_FDCWD, task->path.c_str(), nullptr, AT_SYMLINK_NOFOLLOW);
                }
#endif
            }

            active_readers_.fetch_sub(1, std::memory_order_acq_rel);
            refresh_foreground_busy();

            // Case 2: Single-flight BaseClone leader — populate immutable base_cache_, release waiters for
            // parallel DDR4 deep-copy, and deep-copy leader's own independent SavedConversation.
            if (task->is_base_leader) {
                std::vector<std::shared_ptr<HydrateTask>> waiters;
                std::shared_ptr<const SavedConversation> const_base;
                if (ok) {
                    loaded->is_immutable_base = true;
                    loaded->nvme_key = task->parent_base_key;
                    loaded->from_nvme = true;
                    const_base = loaded;
                }
                bool direct_cached = false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (ok && const_base && base_clone_cache_on_.load(std::memory_order_relaxed)) {
                        put_base_cache_locked(task->parent_base_key, const_base);
                        if (base_clone_direct_on_.load(std::memory_order_relaxed) &&
                            find_base_cache_locked(task->parent_base_key) != nullptr) {
                            direct_cached = true;
                        }
                    }
                    auto bit = inflight_base_reads_.find(task->parent_base_key);
                    if (bit != inflight_base_reads_.end()) {
                        waiters = std::move(bit->second.waiters);
                        inflight_base_reads_.erase(bit);
                    }
                    if (ok && const_base && !waiters.empty() && !direct_cached) {
                        for (auto it = waiters.rbegin(); it != waiters.rend(); ++it) {
                            (*it)->cached_base = const_base;
                            (*it)->file_bytes = 0;
                            hydrate_queue_.push_front(*it);
                        }
                    }
                }
                if (ok && const_base) {
                    if (direct_cached) {
                        std::string cerr;
                        bool admit_ok = true;
                        if (task->limits.admit) {
                            const uint64_t need = session_read_peak_bytes(const_base->bytes());
                            if (!task->limits.admit(need, cerr)) {
                                admit_ok = false;
                                if (segpool_v2_enabled()) (void) evict_base_cache_for_pressure(need);
                                else clear_base_cache();
                            }
                        }
                        const size_t btoks = const_base->live.ids.size();
                        finish_base_direct_task(task, admit_ok, btoks, cerr);
                        for (const auto& w : waiters) {
                            finish_base_direct_task(w, admit_ok, btoks, cerr);
                        }
                    } else {
                        if (!waiters.empty()) cv_hydrate_.notify_all();
                        std::shared_ptr<SavedConversation> conv;
                        std::string cerr;
                        bool clone_ok = true;
                        if (task->limits.admit) {
                            const uint64_t need = session_read_peak_bytes(const_base->bytes());
                            if (!task->limits.admit(need, cerr)) clone_ok = false;
                        }
                        if (clone_ok) {
                            try {
#ifdef STRATA_Q4_OPT
                                conv = conv_ram_base_dedup_enabled()
                                    ? clone_saved_conversation_dedup(const_base)
                                    : clone_saved_conversation_deep(*const_base);
#else
                                conv = clone_saved_conversation_deep(*const_base);
#endif
                                if (!task->session_key.empty()) conv->nvme_key = task->session_key;
                                conv->is_immutable_base = false;
                                conv->parent_base_key = task->parent_base_key;
                                conv->from_nvme = true;
                            } catch (const std::bad_alloc&) {
                                clone_ok = false;
                                cerr = "base clone host allocation failed";
                            }
                        }
                        finish_hydrate_task(task, clone_ok, std::move(conv), cerr);
                    }
                } else {
                    finish_hydrate_task(task, false, nullptr, err);
                    for (const auto& w : waiters) {
                        finish_hydrate_task(w, false, nullptr, err);
                    }
                }
                continue;
            }

            // Case 3: Normal session hydrate (or BaseClone when STRATA_BASE_CLONE_CACHE=0).
            if (ok) {
                if (!task->session_key.empty()) loaded->nvme_key = task->session_key;
                if (task->is_base_clone) {
                    loaded->is_immutable_base = false;
                    loaded->parent_base_key = task->parent_base_key;
                }
                loaded->from_nvme = true;
            }
            finish_hydrate_task(task, ok, ok ? std::move(loaded) : nullptr, err);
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
#ifdef STRATA_Q4_OPT
    std::unordered_map<std::string, spill_v2_detail::DeltaSessionState> delta_sessions_;
    std::unordered_map<std::string, PendingBaseCapture> pending_base_captures_;
    std::condition_variable pending_base_cv_;
#endif
    std::unordered_map<std::string, std::shared_ptr<SavedConversation>> in_flight_writes_;
    std::unordered_map<std::string, InflightBaseRead> inflight_base_reads_;
    std::vector<BaseCacheEntry> base_cache_;
    uint64_t base_cache_bytes_ = 0;
    uint64_t base_lru_clock_ = 0;
    std::vector<PushedHydrate> pushed_ready_;
    HydrateDoneCallback on_hydrate_done_;
    std::unordered_set<std::string> dirty_dirs_;
    std::atomic<int> active_readers_{0};
    std::atomic<int> hydrates_in_flight_{0};
    std::atomic<int> foreground_busy_{0};
    std::atomic<bool> cancel_writes_{false};
    std::atomic<bool> shutdown_flush_busy_{false};
    std::atomic<bool> stop_{false};
    std::atomic<bool> gpu_busy_{false};
    std::atomic<bool> shutdown_bypass_{false};
    std::atomic<bool> bypass_preempt_{false};
    std::atomic<bool> hydrate_push_on_{false};
    std::atomic<bool> base_clone_cache_on_{false};
    std::atomic<bool> base_clone_direct_on_{false};
    std::atomic<uint64_t> queued_write_bytes_{0};
    std::atomic<uint64_t> evict_spills_{0};
    std::atomic<uint64_t> idle_flushes_{0};
    std::atomic<uint64_t> shutdown_flushes_{0};
    std::atomic<uint64_t> hydrates_total_{0};
    std::atomic<uint64_t> hydrate_skips_{0};
    std::atomic<uint64_t> spill_write_bytes_base_{0};
    std::atomic<uint64_t> spill_write_bytes_leaf_{0};
    std::atomic<uint64_t> spill_read_bytes_{0};
    std::atomic<uint64_t> spill_cancelled_{0};
#ifdef STRATA_Q4_OPT
    std::atomic<uint64_t> spill_dropped_queue_full_{0};
    std::atomic<uint64_t> write_queue_max_bytes_atomic_{uint64_t(4096) << 20};
    std::atomic<uint64_t> host_mem_floor_bytes_{0};
    std::atomic<uint64_t> test_host_avail_bytes_{UINT64_MAX};
#endif
    uint64_t unified_base_budget_bytes_ = uint64_t(24576) << 20;  // 24 GiB inside 32 GiB SegPool V2
    FlatCacheRingTable flat_ring_;
    TbwWriteGovernor tbw_gov_;
    uint64_t write_queue_max_bytes_ = uint64_t(4096) << 20;
    int hydrate_thread_count_ = 1;
    bool write_busy_ = false;
    bool started_ = false;
    std::thread write_thread_;
    std::vector<std::thread> hydrate_threads_;
};

}  // namespace strata::core
