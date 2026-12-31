// src/agx/core/shm_grammar_mask_agx.cpp - Atomic shared-memory grammar bitmask pool (mutex-guarded attach/detach lifecycle).

#include "strata/agx/shm_grammar_mask.hpp"
#include "strata/agx/env.hpp"
#include "strata/core/token_mask.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#endif

namespace strata::agx {
namespace {

bool valid_posix_shm_name(const std::string& name) noexcept {
    if (name.size() < 2 || name.size() > 255) return false;
    if (name[0] != '/') return false;
    for (size_t i = 1; i < name.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(name[i]);
        if (c == '/' || c == '\0') return false;
    }
    return true;
}

#if !defined(_WIN32)
std::string errno_str(const char* op) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s failed: errno=%d (%s)", op, errno, std::strerror(errno));
    return std::string(buf);
}

int parse_env_fd(const char* var_name) noexcept {
    const char* v = std::getenv(var_name);
    if (v == nullptr || v[0] == '\0') return -1;
    char* endp = nullptr;
    const long parsed = std::strtol(v, &endp, 10);
    if (endp == v || *endp != '\0' || parsed < 0 || parsed > 1048576l) return -1;
    return static_cast<int>(parsed);
}

#if defined(__linux__)
int create_linux_memfd(const char* label, bool inheritable) noexcept {
#if defined(SYS_memfd_create)
    const unsigned int flags = inheritable ? 0u : 0x0001u /* MFD_CLOEXEC */;
    return static_cast<int>(::syscall(SYS_memfd_create, label, flags));
#else
    (void) label;
    (void) inheritable;
    errno = ENOSYS;
    return -1;
#endif
}
#endif
#endif

bool parse_u64_strict(const char* s, const char* end, uint64_t& out) noexcept {
    if (s == nullptr || s >= end) return false;
    uint64_t v = 0;
    for (const char* p = s; p < end; ++p) {
        if (*p < '0' || *p > '9') return false;
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (v > (UINT64_MAX - d) / 10u) return false;
        v = v * 10u + d;
    }
    out = v;
    return true;
}

struct ServeShmGrammarMaskState {
    std::mutex            lifecycle_mu;
    std::atomic<bool>     active{false};
    std::atomic<bool>     atexit_registered{false};
    std::atomic<uint32_t> active_callers{0};
    std::atomic<uint64_t> solo_req_gen{0};
    ShmGrammarMaskPool    pool;

    struct CallerGuard {
        ServeShmGrammarMaskState& st;
        bool acquired = false;
        explicit CallerGuard(ServeShmGrammarMaskState& s) noexcept : st(s) {
            if (!st.active.load(std::memory_order_acquire)) return;
            // Full Dekker seq_cst pair against shm_grammar_mask_serve_shutdown_agx():
            // prevents x86-TSO / ARM64 StoreLoad reordering from letting munmap() race an active caller.
            st.active_callers.fetch_add(1u, std::memory_order_seq_cst);
            if (!st.active.load(std::memory_order_seq_cst)) {
                st.active_callers.fetch_sub(1u, std::memory_order_acq_rel);
                return;
            }
            acquired = true;
        }
        ~CallerGuard() noexcept {
            if (acquired) {
                st.active_callers.fetch_sub(1u, std::memory_order_acq_rel);
            }
        }
    };
};

ServeShmGrammarMaskState& serve_mask_state() noexcept {
    static ServeShmGrammarMaskState s;
    return s;
}

void serve_mask_atexit_handler() noexcept {
    shm_grammar_mask_serve_shutdown_agx();
}

}  // namespace

ShmGrammarMaskPool::~ShmGrammarMaskPool() noexcept {
    close();
}

ShmGrammarMaskPool::ShmGrammarMaskPool(ShmGrammarMaskPool&& other) noexcept
    : map_ptr_(other.map_ptr_),
      map_bytes_(other.map_bytes_),
      hdr_(other.hdr_),
      ctrls_(other.ctrls_),
      slab_(other.slab_),
      max_slots_(other.max_slots_),
      max_rows_(other.max_rows_),
      vocab_size_(other.vocab_size_),
      words_per_row_(other.words_per_row_),
      row_stride_bytes_(other.row_stride_bytes_),
      shm_fd_(other.shm_fd_),
      owns_shm_fd_(other.owns_shm_fd_),
      owns_shm_name_(other.owns_shm_name_),
      is_engine_(other.is_engine_),
      backend_(other.backend_),
      shm_name_(std::move(other.shm_name_)) {
    other.map_ptr_ = nullptr;
    other.map_bytes_ = 0;
    other.hdr_ = nullptr;
    other.ctrls_ = nullptr;
    other.slab_ = nullptr;
    other.max_slots_ = 0;
    other.max_rows_ = 0;
    other.vocab_size_ = 0;
    other.words_per_row_ = 0;
    other.row_stride_bytes_ = 0;
    other.shm_fd_ = -1;
    other.owns_shm_fd_ = false;
    other.owns_shm_name_ = false;
    other.is_engine_ = false;
    other.backend_ = ShmGrammarMaskBackend::None;
    other.shm_name_.clear();
}

ShmGrammarMaskPool& ShmGrammarMaskPool::operator=(ShmGrammarMaskPool&& other) noexcept {
    if (this == &other) return *this;
    close();
    map_ptr_ = other.map_ptr_;
    map_bytes_ = other.map_bytes_;
    hdr_ = other.hdr_;
    ctrls_ = other.ctrls_;
    slab_ = other.slab_;
    max_slots_ = other.max_slots_;
    max_rows_ = other.max_rows_;
    vocab_size_ = other.vocab_size_;
    words_per_row_ = other.words_per_row_;
    row_stride_bytes_ = other.row_stride_bytes_;
    shm_fd_ = other.shm_fd_;
    owns_shm_fd_ = other.owns_shm_fd_;
    owns_shm_name_ = other.owns_shm_name_;
    is_engine_ = other.is_engine_;
    backend_ = other.backend_;
    shm_name_ = std::move(other.shm_name_);

    other.map_ptr_ = nullptr;
    other.map_bytes_ = 0;
    other.hdr_ = nullptr;
    other.ctrls_ = nullptr;
    other.slab_ = nullptr;
    other.max_slots_ = 0;
    other.max_rows_ = 0;
    other.vocab_size_ = 0;
    other.words_per_row_ = 0;
    other.row_stride_bytes_ = 0;
    other.shm_fd_ = -1;
    other.owns_shm_fd_ = false;
    other.owns_shm_name_ = false;
    other.is_engine_ = false;
    other.backend_ = ShmGrammarMaskBackend::None;
    other.shm_name_.clear();
    return *this;
}

bool ShmGrammarMaskPool::is_supported() noexcept {
#if defined(_WIN32)
    return false;
#else
    return true;
#endif
}

uint32_t ShmGrammarMaskPool::aligned_words_per_row(uint32_t vocab_size) noexcept {
    const uint32_t v = (vocab_size > 0u) ? vocab_size : kShmGrammarMaskDefaultVocab;
    const uint32_t raw_words = (v + 31u) / 32u;
    // Round up to a 16-word (64-byte) cacheline multiple.
    return ((raw_words + 15u) / 16u) * 16u;
}

uint32_t ShmGrammarMaskPool::sanitize_max_slots(uint32_t requested) noexcept {
    if (requested == 0u) return kShmGrammarMaskDefaultSlots;
    return std::clamp<uint32_t>(requested, 1u, kShmGrammarMaskMaxSlotsCap);
}

uint32_t ShmGrammarMaskPool::sanitize_max_rows(uint32_t requested) noexcept {
    if (requested == 0u) return kShmGrammarMaskDefaultRows;
    return std::clamp<uint32_t>(requested, 1u, kShmGrammarMaskMaxRowsCap);
}

uint64_t ShmGrammarMaskPool::compute_slab_offset(uint32_t max_slots) noexcept {
    const uint64_t raw = static_cast<uint64_t>(kShmGrammarMaskHeaderBytes) +
                         static_cast<uint64_t>(max_slots) * static_cast<uint64_t>(kShmGrammarMaskSlotCtrlBytes);
    return (raw + 63ull) & ~63ull;
}

uint64_t ShmGrammarMaskPool::compute_total_bytes(uint32_t max_slots,
                                                 uint32_t max_rows,
                                                 uint32_t vocab_size) noexcept {
    const uint32_t slots = sanitize_max_slots(max_slots);
    const uint32_t rows = sanitize_max_rows(max_rows);
    const uint32_t words = aligned_words_per_row(vocab_size);
    const uint64_t stride = static_cast<uint64_t>(words) * sizeof(uint32_t);
    const uint64_t slab_off = compute_slab_offset(slots);
    return slab_off + static_cast<uint64_t>(slots) * 2ull * static_cast<uint64_t>(rows) * stride;
}

bool ShmGrammarMaskPool::map_and_validate(int fd,
                                          bool initialize,
                                          uint32_t max_slots,
                                          uint32_t max_rows,
                                          uint32_t vocab_size,
                                          uint32_t hdr_flags,
                                          bool as_engine,
                                          std::string& err) {
#if defined(_WIN32)
    (void) fd;
    (void) initialize;
    (void) max_slots;
    (void) max_rows;
    (void) vocab_size;
    (void) hdr_flags;
    (void) as_engine;
    err = "shm grammar mask pool unsupported on Windows";
    return false;
#else
    size_t total_bytes = 0;
    uint32_t eff_slots = sanitize_max_slots(max_slots);
    uint32_t eff_rows = sanitize_max_rows(max_rows);
    constexpr uint32_t kMaxVocabCap = 4194304u;
    uint32_t eff_vocab = (vocab_size > 0u) ? vocab_size : kShmGrammarMaskDefaultVocab;
    if (initialize && (eff_vocab == 0u || eff_vocab > kMaxVocabCap)) {
        err = "shm grammar mask invalid vocab_size";
        return false;
    }
    uint32_t eff_words = aligned_words_per_row(eff_vocab);
    uint32_t eff_stride = eff_words * static_cast<uint32_t>(sizeof(uint32_t));
    uint64_t eff_slab_off = compute_slab_offset(eff_slots);

    if (initialize) {
        const uint64_t bytes64 = compute_total_bytes(eff_slots, eff_rows, eff_vocab);
        total_bytes = static_cast<size_t>(bytes64);
        if (::ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) {
            err = errno_str("ftruncate");
            return false;
        }
    } else {
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            err = errno_str("fstat");
            return false;
        }
        if (st.st_size < static_cast<off_t>(sizeof(ShmGrammarMaskHeader))) {
            err = "shm grammar mask backing file smaller than header";
            return false;
        }
        total_bytes = static_cast<size_t>(st.st_size);
    }

    void* ptr = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        err = errno_str("mmap");
        return false;
    }

    auto* hdr = reinterpret_cast<ShmGrammarMaskHeader*>(ptr);
    if (initialize) {
        std::memset(ptr, 0, static_cast<size_t>(eff_slab_off));
        hdr->magic = kShmGrammarMaskMagic;
        hdr->version = kShmGrammarMaskVersion;
        hdr->max_slots = eff_slots;
        hdr->max_rows_per_slot = eff_rows;
        hdr->vocab_size = eff_vocab;
        hdr->words_per_row = eff_words;
        hdr->row_stride_bytes = eff_stride;
        hdr->slot_ctrl_offset = kShmGrammarMaskHeaderBytes;
        hdr->slab_offset = eff_slab_off;
        hdr->total_bytes = static_cast<uint64_t>(total_bytes);
        const uint32_t my_pid = static_cast<uint32_t>(::getpid());
        hdr->server_pid = as_engine ? 0u : my_pid;
        hdr->engine_pid = as_engine ? my_pid : 0u;
        hdr->flags = hdr_flags;
        hdr->reserved0 = 0u;
        hdr->server_closed.store(0u, std::memory_order_relaxed);
        hdr->engine_closed.store(0u, std::memory_order_relaxed);
        hdr->server_exchanges.store(0u, std::memory_order_relaxed);
        hdr->server_errors.store(0u, std::memory_order_relaxed);
        hdr->engine_exchanges.store(0u, std::memory_order_relaxed);
        hdr->stale_gen_drops.store(0u, std::memory_order_relaxed);
        hdr->fallbacks.store(0u, std::memory_order_relaxed);
        auto* ctrls = reinterpret_cast<ShmGrammarSlotCtrl*>(
            static_cast<uint8_t*>(ptr) + kShmGrammarMaskHeaderBytes);
        for (uint32_t s = 0; s < eff_slots; ++s) {
            ctrls[s].published_seq.store(0u, std::memory_order_relaxed);
            ctrls[s].consumed_seq.store(0u, std::memory_order_relaxed);
            ctrls[s].active_buf = 1u;  // First publish toggles 1 -> 0.
        }
        std::atomic_thread_fence(std::memory_order_release);
    } else {
        std::atomic_thread_fence(std::memory_order_acquire);
        if (hdr->magic != kShmGrammarMaskMagic) {
            ::munmap(ptr, total_bytes);
            err = "shm grammar mask header magic mismatch";
            return false;
        }
        if (hdr->version != kShmGrammarMaskVersion) {
            ::munmap(ptr, total_bytes);
            err = "shm grammar mask header version mismatch";
            return false;
        }
        constexpr uint32_t kMaxVocabCap = 4194304u;
        if (hdr->max_slots < 1u || hdr->max_slots > kShmGrammarMaskMaxSlotsCap ||
            hdr->max_rows_per_slot < 1u || hdr->max_rows_per_slot > kShmGrammarMaskMaxRowsCap ||
            hdr->vocab_size == 0u || hdr->vocab_size > kMaxVocabCap ||
            hdr->slot_ctrl_offset != kShmGrammarMaskHeaderBytes) {
            ::munmap(ptr, total_bytes);
            err = "shm grammar mask invalid pool geometry";
            return false;
        }
        const uint32_t expected_words = aligned_words_per_row(hdr->vocab_size);
        const uint32_t expected_stride = expected_words * static_cast<uint32_t>(sizeof(uint32_t));
        const uint64_t expected_slab = compute_slab_offset(hdr->max_slots);
        const uint64_t expected_bytes =
            compute_total_bytes(hdr->max_slots, hdr->max_rows_per_slot, hdr->vocab_size);
        if (hdr->words_per_row != expected_words || hdr->row_stride_bytes != expected_stride ||
            hdr->slab_offset != expected_slab || hdr->total_bytes < expected_bytes ||
            static_cast<uint64_t>(total_bytes) < expected_bytes) {
            ::munmap(ptr, total_bytes);
            err = "shm grammar mask stride or size mismatch";
            return false;
        }
        eff_slots = hdr->max_slots;
        eff_rows = hdr->max_rows_per_slot;
        eff_vocab = hdr->vocab_size;
        eff_words = hdr->words_per_row;
        eff_stride = hdr->row_stride_bytes;
        eff_slab_off = hdr->slab_offset;
        const uint32_t my_pid = static_cast<uint32_t>(::getpid());
        if (as_engine) {
            hdr->engine_pid = my_pid;
        } else {
            hdr->server_pid = my_pid;
        }
    }

    map_ptr_ = ptr;
    map_bytes_ = total_bytes;
    hdr_ = hdr;
    ctrls_ = reinterpret_cast<ShmGrammarSlotCtrl*>(static_cast<uint8_t*>(ptr) + kShmGrammarMaskHeaderBytes);
    slab_ = static_cast<uint8_t*>(ptr) + eff_slab_off;
    max_slots_ = eff_slots;
    max_rows_ = eff_rows;
    vocab_size_ = eff_vocab;
    words_per_row_ = eff_words;
    row_stride_bytes_ = eff_stride;
    is_engine_ = as_engine;
    return true;
#endif
}

bool ShmGrammarMaskPool::create_shm(const std::string& shm_name,
                                    uint32_t max_slots,
                                    uint32_t max_rows,
                                    uint32_t vocab_size,
                                    bool allow_memfd_fallback,
                                    std::string& err) {
    close();
#if defined(_WIN32)
    (void) shm_name;
    (void) max_slots;
    (void) max_rows;
    (void) vocab_size;
    (void) allow_memfd_fallback;
    err = "shm grammar mask unsupported on Windows";
    return false;
#else
    if (!valid_posix_shm_name(shm_name)) {
        err = "invalid POSIX shm name";
        return false;
    }
    int fd = ::shm_open(shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) {
        const std::string shm_err = errno_str("shm_open");
        if (allow_memfd_fallback) {
            std::string m_err;
            if (create_memfd(max_slots, max_rows, vocab_size, /*inheritable_fd=*/false, m_err)) {
                return true;
            }
            err = shm_err + "; memfd fallback: " + m_err;
        } else {
            err = shm_err;
        }
        return false;
    }
    if (!map_and_validate(fd, /*initialize=*/true, max_slots, max_rows, vocab_size, 0u,
                          /*as_engine=*/false, err)) {
        ::close(fd);
        ::shm_unlink(shm_name.c_str());
        return false;
    }
    shm_fd_ = fd;
    owns_shm_fd_ = true;
    owns_shm_name_ = true;
    shm_name_ = shm_name;
    backend_ = ShmGrammarMaskBackend::PosixShm;
    return true;
#endif
}

bool ShmGrammarMaskPool::create_memfd(uint32_t max_slots,
                                      uint32_t max_rows,
                                      uint32_t vocab_size,
                                      bool inheritable_fd,
                                      std::string& err) {
    close();
#if defined(__linux__)
    int fd = create_linux_memfd("strata_grammar_mask", inheritable_fd);
    if (fd < 0) {
        err = errno_str("memfd_create");
        return false;
    }
    if (!map_and_validate(fd, /*initialize=*/true, max_slots, max_rows, vocab_size,
                          kShmMaskHdrMemfdBacked, /*as_engine=*/false, err)) {
        ::close(fd);
        return false;
    }
    shm_fd_ = fd;
    owns_shm_fd_ = true;
    owns_shm_name_ = false;
    backend_ = ShmGrammarMaskBackend::Memfd;
    return true;
#else
    (void) max_slots;
    (void) max_rows;
    (void) vocab_size;
    (void) inheritable_fd;
    err = "memfd_create unsupported on this platform";
    return false;
#endif
}

bool ShmGrammarMaskPool::attach_shm(const std::string& shm_name, bool as_engine, std::string& err) {
    close();
#if defined(_WIN32)
    (void) shm_name;
    (void) as_engine;
    err = "shm grammar mask unsupported on Windows";
    return false;
#else
    if (!valid_posix_shm_name(shm_name)) {
        err = "invalid POSIX shm name";
        return false;
    }
    int fd = ::shm_open(shm_name.c_str(), O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) {
        err = errno_str("shm_open(attach)");
        return false;
    }
    if (!map_and_validate(fd, /*initialize=*/false, 0u, 0u, 0u, 0u, as_engine, err)) {
        ::close(fd);
        return false;
    }
    shm_fd_ = fd;
    owns_shm_fd_ = true;
    owns_shm_name_ = false;
    shm_name_ = shm_name;
    backend_ = ShmGrammarMaskBackend::PosixShm;
    return true;
#endif
}

bool ShmGrammarMaskPool::attach_fd(int shm_fd, bool take_fd_ownership, bool as_engine, std::string& err) {
    close();
#if defined(_WIN32)
    (void) shm_fd;
    (void) take_fd_ownership;
    (void) as_engine;
    err = "shm grammar mask unsupported on Windows";
    return false;
#else
    if (shm_fd < 0) {
        err = "invalid shm fd";
        return false;
    }
    if (!map_and_validate(shm_fd, /*initialize=*/false, 0u, 0u, 0u, 0u, as_engine, err)) {
        if (take_fd_ownership) ::close(shm_fd);
        return false;
    }
    shm_fd_ = shm_fd;
    owns_shm_fd_ = take_fd_ownership;
    owns_shm_name_ = false;
    backend_ = ((hdr_->flags & kShmMaskHdrMemfdBacked) != 0u)
                   ? ShmGrammarMaskBackend::Memfd
                   : ShmGrammarMaskBackend::PosixShm;
    return true;
#endif
}

bool ShmGrammarMaskPool::open_from_env(uint32_t expected_vocab, std::string& err) {
    if (!env().shm_grammar_mask) {
        err = "STRATA_SHM_GRAMMAR_MASK=0";
        return false;
    }
#if defined(_WIN32)
    (void) expected_vocab;
    err = "shm grammar mask unsupported on Windows";
    return false;
#else
    const int fd = parse_env_fd("STRATA_SHM_GRAMMAR_MASK_FD");
    bool ok = false;
    if (fd >= 0) {
        ok = attach_fd(fd, /*take_fd_ownership=*/false, /*as_engine=*/true, err);
    } else {
        const char* name = std::getenv("STRATA_SHM_GRAMMAR_MASK_NAME");
        if (name == nullptr || name[0] == '\0') {
            err = "neither STRATA_SHM_GRAMMAR_MASK_FD nor STRATA_SHM_GRAMMAR_MASK_NAME set";
            return false;
        }
        ok = attach_shm(std::string(name), /*as_engine=*/true, err);
    }
    if (!ok) return false;
    if (expected_vocab > 0u && vocab_size_ < expected_vocab) {
        err = "shm grammar mask vocab_size smaller than model vocab";
        close();
        return false;
    }
    return true;
#endif
}

uint32_t* ShmGrammarMaskPool::mutable_row_ptr(uint32_t slot, uint32_t buf, uint32_t row) noexcept {
    if (!is_open() || slot >= max_slots_ || buf >= 2u || row >= max_rows_) return nullptr;
    const size_t idx = (static_cast<size_t>(slot) * 2u + static_cast<size_t>(buf)) * static_cast<size_t>(max_rows_) +
                       static_cast<size_t>(row);
    return reinterpret_cast<uint32_t*>(slab_ + idx * static_cast<size_t>(row_stride_bytes_));
}

const uint32_t* ShmGrammarMaskPool::row_ptr(uint32_t slot, uint32_t buf, uint32_t row) const noexcept {
    if (!is_open() || slot >= max_slots_ || buf >= 2u || row >= max_rows_) return nullptr;
    const size_t idx = (static_cast<size_t>(slot) * 2u + static_cast<size_t>(buf)) * static_cast<size_t>(max_rows_) +
                       static_cast<size_t>(row);
    return reinterpret_cast<const uint32_t*>(slab_ + idx * static_cast<size_t>(row_stride_bytes_));
}

ShmGrammarSlotCtrl* ShmGrammarMaskPool::slot_ctrl(uint32_t slot) noexcept {
    return (is_open() && slot < max_slots_) ? &ctrls_[slot] : nullptr;
}

const ShmGrammarSlotCtrl* ShmGrammarMaskPool::slot_ctrl(uint32_t slot) const noexcept {
    return (is_open() && slot < max_slots_) ? &ctrls_[slot] : nullptr;
}

bool ShmGrammarMaskPool::write_engine_query(uint32_t slot,
                                            uint64_t req_gen,
                                            const int32_t* draft_ids,
                                            uint32_t draft_count,
                                            uint32_t engine_flags) noexcept {
    ShmGrammarSlotCtrl* c = slot_ctrl(slot);
    if (c == nullptr) return false;
    const uint32_t max_d = std::min<uint32_t>(kShmGrammarMaskMaxDraftIds,
                                              (max_rows_ > 0u) ? (max_rows_ - 1u) : 0u);
    const uint32_t n = (draft_ids != nullptr) ? std::min<uint32_t>(draft_count, max_d) : 0u;
    c->engine_req_gen = req_gen;
    c->draft_count = n;
    c->engine_flags = engine_flags;
    for (uint32_t i = 0; i < n; ++i) {
        c->draft_ids[i] = draft_ids[i];
    }
    for (uint32_t i = n; i < kShmGrammarMaskMaxDraftIds; ++i) {
        c->draft_ids[i] = 0;
    }
    std::atomic_thread_fence(std::memory_order_release);
    return true;
}

bool ShmGrammarMaskPool::publish_slot(uint32_t slot,
                                      uint64_t req_gen,
                                      uint32_t phase,
                                      const uint32_t* rows_words,
                                      uint32_t num_rows,
                                      const int32_t* cut_ids,
                                      uint32_t n_cut_ids,
                                      uint64_t& out_seq) noexcept {
    ShmGrammarSlotCtrl* c = slot_ctrl(slot);
    if (c == nullptr || phase > kShmMaskPhaseError) return false;
    if (n_cut_ids > kShmGrammarMaskMaxCutIds) return false;
    const uint64_t prev_seq = c->published_seq.load(std::memory_order_relaxed);
    const uint64_t cons_seq = c->consumed_seq.load(std::memory_order_acquire);
    // Single-buffered CL0 metadata safety: refuse to overwrite req_gen/phase/num_rows/active_buf/cut_ids
    // while a previously published sequence has not yet been consumed.
    if (prev_seq > cons_seq) {
        hdr_->server_errors.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    const uint32_t next_buf = (c->active_buf ^ 1u) & 1u;
    if (phase == kShmMaskPhaseMasked) {
        if (rows_words == nullptr || num_rows < 1u || num_rows > max_rows_) return false;
        uint32_t* dst = mutable_row_ptr(slot, next_buf, 0u);
        if (dst == nullptr) return false;
        std::memcpy(dst, rows_words, static_cast<size_t>(num_rows) * static_cast<size_t>(row_stride_bytes_));
    } else {
        num_rows = 0u;
    }
    c->req_gen = req_gen;
    c->phase = phase;
    c->num_rows = num_rows;
    c->active_buf = next_buf;
    c->n_cut_ids = n_cut_ids;
    for (uint32_t i = 0; i < n_cut_ids; ++i) {
        c->cut_ids[i] = (cut_ids != nullptr) ? cut_ids[i] : -1;
    }
    for (uint32_t i = n_cut_ids; i < kShmGrammarMaskMaxCutIds; ++i) {
        c->cut_ids[i] = 0;
    }
    const uint64_t next_seq = prev_seq + 1u;
    // Publish LAST with release semantics so every bitmask word & metadata field happens-before acquire.
    c->published_seq.store(next_seq, std::memory_order_release);
    hdr_->server_exchanges.fetch_add(1u, std::memory_order_relaxed);
    out_seq = next_seq;
    return true;
}

bool ShmGrammarMaskPool::acquire_published_slot(uint32_t slot,
                                                uint64_t expected_req_gen,
                                                uint64_t expected_seq,
                                                ShmGrammarSlotView& out_view,
                                                std::string& err) noexcept {
    out_view = ShmGrammarSlotView{};
    ShmGrammarSlotCtrl* c = slot_ctrl(slot);
    if (c == nullptr) {
        err = "shm grammar mask slot out of range";
        return false;
    }
    if (hdr_->server_closed.load(std::memory_order_acquire) != 0u) {
        err = "shm grammar mask server closed";
        return false;
    }
    const uint64_t pub_seq = c->published_seq.load(std::memory_order_acquire);
    if (pub_seq == 0u || pub_seq != expected_seq) {
        hdr_->fallbacks.fetch_add(1u, std::memory_order_relaxed);
        err = "shm grammar mask published_seq mismatch";
        return false;
    }
    if (c->req_gen != expected_req_gen) {
        hdr_->stale_gen_drops.fetch_add(1u, std::memory_order_relaxed);
        err = "shm grammar mask stale req_gen dropped";
        return false;
    }
    const uint32_t phase = c->phase;
    const uint32_t buf = c->active_buf;
    const uint32_t num_rows = c->num_rows;
    const uint32_t n_cut = c->n_cut_ids;
    if (buf >= 2u || phase > kShmMaskPhaseError || phase == kShmMaskPhaseError ||
        n_cut > kShmGrammarMaskMaxCutIds) {
        hdr_->fallbacks.fetch_add(1u, std::memory_order_relaxed);
        err = "shm grammar mask invalid control phase/buffer/cuts";
        return false;
    }
    out_view.phase = phase;
    out_view.active_buf = buf;
    out_view.words_per_row = words_per_row_;
    out_view.row_stride_bytes = row_stride_bytes_;
    out_view.seq = pub_seq;
    if (phase == kShmMaskPhaseMasked) {
        if (num_rows < 1u || num_rows > max_rows_ ||
            num_rows > static_cast<uint32_t>(strata::kernels::kVerifyMaxT)) {
            hdr_->fallbacks.fetch_add(1u, std::memory_order_relaxed);
            err = "shm grammar mask num_rows out of range";
            return false;
        }
        out_view.num_rows = num_rows;
        out_view.rows_ptr = row_ptr(slot, buf, 0u);
        if (out_view.rows_ptr == nullptr) {
            err = "shm grammar mask null row pointer";
            return false;
        }
    } else if (phase == kShmMaskPhaseCutOnly) {
        out_view.n_cut_ids = n_cut;
        for (uint32_t i = 0; i < n_cut; ++i) {
            if (c->cut_ids[i] < 0) {
                err = "shm grammar mask negative cut id";
                return false;
            }
            out_view.cut_ids[i] = c->cut_ids[i];
        }
    }
    hdr_->engine_exchanges.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

void ShmGrammarMaskPool::ack_consumed(uint32_t slot, uint64_t seq) noexcept {
    ShmGrammarSlotCtrl* c = slot_ctrl(slot);
    if (c != nullptr) {
        c->consumed_seq.store(seq, std::memory_order_release);
    }
}

bool ShmGrammarMaskPool::unlink_shm() noexcept {
#if defined(_WIN32)
    return false;
#else
    if (shm_name_.empty()) return false;
    const bool ok = (::shm_unlink(shm_name_.c_str()) == 0 || errno == ENOENT);
    owns_shm_name_ = false;
    return ok;
#endif
}

void ShmGrammarMaskPool::close() noexcept {
#if !defined(_WIN32)
    if (hdr_ != nullptr) {
        if (is_engine_) {
            hdr_->engine_closed.store(1u, std::memory_order_release);
        } else {
            hdr_->server_closed.store(1u, std::memory_order_release);
        }
    }
    if (map_ptr_ != nullptr && map_bytes_ > 0) {
        ::munmap(map_ptr_, map_bytes_);
    }
    if (owns_shm_fd_ && shm_fd_ >= 0) {
        ::close(shm_fd_);
    }
    if (owns_shm_name_ && !shm_name_.empty()) {
        ::shm_unlink(shm_name_.c_str());
    }
#endif
    map_ptr_ = nullptr;
    map_bytes_ = 0;
    hdr_ = nullptr;
    ctrls_ = nullptr;
    slab_ = nullptr;
    max_slots_ = 0;
    max_rows_ = 0;
    vocab_size_ = 0;
    words_per_row_ = 0;
    row_stride_bytes_ = 0;
    shm_fd_ = -1;
    owns_shm_fd_ = false;
    owns_shm_name_ = false;
    is_engine_ = false;
    backend_ = ShmGrammarMaskBackend::None;
    shm_name_.clear();
}

// =================================================================================================
// Wire Codecs: Phase A (`MQS`/`MKS`) & Phase B (`MQB`/`MKB`)
// =================================================================================================

std::string format_mqs_line_agx(uint32_t slot, uint64_t req_gen, int window_t) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "MQS %u %llu %d\n",
                  slot, static_cast<unsigned long long>(req_gen), std::max(1, window_t));
    return std::string(buf);
}

bool parse_mks_reply_agx(const std::string& line, ShmMksReply& out, std::string& err) {
    out = ShmMksReply{};
    if (line.rfind("MKS ", 0) != 0) {
        err = "not an MKS reply";
        return false;
    }
    const char* p = line.c_str() + 4;
    const char* end = line.c_str() + line.size();
    while (end > p && (end[-1] == '\n' || end[-1] == '\r' || end[-1] == ' ')) --end;
    uint64_t vals[3]{};
    for (int i = 0; i < 3; ++i) {
        while (p < end && *p == ' ') ++p;
        const char* tok = p;
        while (p < end && *p != ' ') ++p;
        if (!parse_u64_strict(tok, p, vals[i])) {
            err = "malformed MKS numeric field";
            return false;
        }
    }
    if (p != end || vals[0] >= kShmGrammarMaskMaxSlotsCap) {
        err = "MKS trailing tokens or invalid slot";
        return false;
    }
    out.slot = static_cast<uint32_t>(vals[0]);
    out.req_gen = vals[1];
    out.seq = vals[2];
    return true;
}

std::string format_mqb_line_agx(uint32_t gid,
                                const std::vector<std::pair<uint32_t, uint64_t>>& slot_gens) {
    std::string out = "MQB " + std::to_string(gid) + " " + std::to_string(slot_gens.size());
    for (const auto& sg : slot_gens) {
        out += " " + std::to_string(sg.first) + ":" + std::to_string(sg.second);
    }
    out.push_back('\n');
    return out;
}

bool parse_mkb_reply_agx(const std::string& line, ShmMkbReply& out, std::string& err) {
    out = ShmMkbReply{};
    if (line.rfind("MKB ", 0) != 0) {
        err = "not an MKB reply";
        return false;
    }
    const char* p = line.c_str() + 4;
    const char* end = line.c_str() + line.size();
    while (end > p && (end[-1] == '\n' || end[-1] == '\r' || end[-1] == ' ')) --end;

    std::vector<std::pair<const char*, const char*>> toks;
    while (p < end) {
        while (p < end && *p == ' ') ++p;
        if (p >= end) break;
        const char* t0 = p;
        while (p < end && *p != ' ') ++p;
        toks.emplace_back(t0, p);
    }
    if (toks.size() < 2) {
        err = "MKB requires at least gid and seq/count";
        return false;
    }
    uint64_t gid = 0;
    if (!parse_u64_strict(toks[0].first, toks[0].second, gid) || gid > UINT32_MAX) {
        err = "malformed MKB gid";
        return false;
    }
    out.gid = static_cast<uint32_t>(gid);
    if (toks.size() == 2) {
        uint64_t bseq = 0;
        if (!parse_u64_strict(toks[1].first, toks[1].second, bseq) || bseq == 0) {
            err = "malformed compact MKB batch_seq";
            return false;
        }
        out.compact_batch_seq = true;
        out.batch_seq = bseq;
        return true;
    }
    uint64_t n = 0;
    if (!parse_u64_strict(toks[1].first, toks[1].second, n) || n != toks.size() - 2u ||
        n > kShmGrammarMaskMaxSlotsCap) {
        err = "MKB entry count mismatch";
        return false;
    }
    out.entries.reserve(static_cast<size_t>(n));
    for (size_t i = 2; i < toks.size(); ++i) {
        const char* a = toks[i].first;
        const char* b = toks[i].second;
        const char* colon = nullptr;
        for (const char* q = a; q < b; ++q) {
            if (*q == ':') { colon = q; break; }
        }
        if (colon == nullptr) {
            err = "MKB entry missing ':'";
            return false;
        }
        uint64_t sl = 0, sq = 0;
        if (!parse_u64_strict(a, colon, sl) || !parse_u64_strict(colon + 1, b, sq) ||
            sl >= kShmGrammarMaskMaxSlotsCap) {
            err = "malformed MKB slot:seq";
            return false;
        }
        out.entries.push_back(ShmMkbEntry{static_cast<uint32_t>(sl), sq});
    }
    return true;
}

// =================================================================================================
// Serve-mode singleton hooks
// =================================================================================================

bool shm_grammar_mask_serve_init_agx(int64_t model_vocab_size) noexcept {
    static std::atomic<bool> s_advertised_ipc{false};
    if (!s_advertised_ipc.exchange(true, std::memory_order_acq_rel)) {
        if (env().badmit_subcohort_stream) {
            std::fprintf(stderr, "[strata-agx] STRATA_BADMIT_SUBCOHORT_STREAM=1 active (size=%d)\n",
                         env().badmit_subcohort_size);
        }
        if (env().slot_read_cold && env().slot_read_cold_nodrain) {
            std::fprintf(stderr, "[strata-agx] STRATA_SLOT_READ_COLD_NODRAIN=1 active\n");
        }
        if (env().badmit_mtp_ring_async) {
            std::fprintf(stderr, "[strata-agx] STRATA_BADMIT_MTP_RING_ASYNC=1 active\n");
        }
        if (env().contig_snapshot_clone && env().contig_snapshot_mtp) {
            std::fprintf(stderr, "[strata-agx] STRATA_CONTIG_SNAPSHOT_MTP=1 active\n");
        }
        if (env().bgeni_binary_ipc) {
            std::printf("INFO bgeni_bin=1\n");
            std::fprintf(stderr, "[strata-agx] STRATA_BGENI_BINARY_IPC=1 active\n");
        }
        if (env().badmit_vision_pack) {
            std::printf("INFO badmit_vision_pack=1\n");
            std::fprintf(stderr, "[strata-agx] STRATA_BADMIT_VISION_PACK=1 active (max=%d)\n",
                         env().badmit_vision_pack_max);
        }
        if (env().bgeni_binary_ipc || env().badmit_vision_pack) {
            std::fflush(stdout);
        }
    }
    try {
    auto& st = serve_mask_state();
    std::lock_guard<std::mutex> lk(st.lifecycle_mu);
    if (!env().shm_grammar_mask) {
        st.active.store(false, std::memory_order_release);
        return false;
    }
    if (st.active.load(std::memory_order_acquire)) {
        return true;
    }
    const uint32_t expected_v = (model_vocab_size > 0) ? static_cast<uint32_t>(model_vocab_size) : 0u;
    std::string err;
    if (!st.pool.open_from_env(expected_v, err)) {
        std::fprintf(stderr, "strata-agx shm_grammar_mask: disabled/fallback (%s)\n", err.c_str());
        st.active.store(false, std::memory_order_release);
        return false;
    }
    if (!st.atexit_registered.exchange(true, std::memory_order_acq_rel)) {
        std::atexit(serve_mask_atexit_handler);
    }
    st.active.store(true, std::memory_order_seq_cst);
    const char* backend_name = (st.pool.backend() == ShmGrammarMaskBackend::Memfd) ? "memfd" : "posix_shm";
    std::printf("INFO shm_grammar_mask=1 slots=%u rows=%u vocab=%u backend=%s\n",
                st.pool.max_slots(),
                st.pool.max_rows_per_slot(),
                st.pool.vocab_size(),
                backend_name);
    std::fprintf(stderr,
                 "[strata-agx] STRATA_SHM_GRAMMAR_MASK=1 active (backend=%s, slots=%u, rows=%u, vocab=%u)\n",
                 backend_name,
                 st.pool.max_slots(),
                 st.pool.max_rows_per_slot(),
                 st.pool.vocab_size());
    return true;
    } catch (...) {
        serve_mask_state().active.store(false, std::memory_order_release);
        return false;
    }
}

bool shm_grammar_mask_serve_active_agx() noexcept {
    return serve_mask_state().active.load(std::memory_order_acquire);
}

void shm_grammar_mask_serve_shutdown_agx() noexcept {
    auto& st = serve_mask_state();
    std::lock_guard<std::mutex> lk(st.lifecycle_mu);
    st.active.store(false, std::memory_order_seq_cst);
    while (st.active_callers.load(std::memory_order_seq_cst) != 0u) {
        std::this_thread::yield();
    }
    st.pool.close();
}

bool shm_grammar_mask_exchange_solo_agx(
    const int32_t* window,
    int& T,
    const std::function<bool(std::string&)>& next_line,
    const std::atomic<bool>& stop_req,
    bool& gm_on,
    int& gm_rows,
    std::vector<uint32_t>& gm_words,
    std::vector<int32_t>& gm_cut,
    const char*& finish,
    bool& cancelled,
    int& mq_asked) noexcept {
    cancelled = false;
    try {
    auto& st = serve_mask_state();
    ServeShmGrammarMaskState::CallerGuard cg(st);
    if (!cg.acquired || !st.pool.is_open()) {
        return false;
    }
    const uint64_t req_gen = st.solo_req_gen.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    const uint32_t nd = (T > 1 && window != nullptr) ? static_cast<uint32_t>(T - 1) : 0u;
    if (!st.pool.write_engine_query(0u, req_gen, (nd > 0u) ? (window + 1) : nullptr, nd)) {
        return false;
    }
    const std::string qline = format_mqs_line_agx(0u, req_gen, T);
    std::fwrite(qline.data(), 1u, qline.size(), stdout);
    std::fflush(stdout);
    mq_asked = T;

    std::string reply;
    if (!next_line(reply)) {
        finish = "cancel";
        cancelled = true;
        return false;
    }
    if (reply.rfind("MKS ", 0) == 0) {
        ShmMksReply parsed{};
        std::string err;
        if (!parse_mks_reply_agx(reply, parsed, err) ||
            parsed.slot != 0u || parsed.req_gen != req_gen) {
            std::fprintf(stderr, "strata serve: shm_grammar_mask bad MKS (%s); the request ends\n",
                         err.empty() ? "slot/gen mismatch" : err.c_str());
            finish = "cancel";
            cancelled = true;
            return false;
        }
        ShmGrammarSlotView view{};
        if (!st.pool.acquire_published_slot(0u, req_gen, parsed.seq, view, err)) {
            std::fprintf(stderr, "strata serve: shm_grammar_mask fail-closed (%s); the request ends\n",
                         err.c_str());
            finish = "cancel";
            cancelled = true;
            return false;
        }
        gm_on = false;
        gm_rows = 0;
        gm_words.clear();
        gm_cut.clear();
        if (view.phase == kShmMaskPhaseMasked) {
            const size_t total_words =
                static_cast<size_t>(view.num_rows) * static_cast<size_t>(view.words_per_row);
            gm_words.resize(total_words);
            std::memcpy(gm_words.data(), view.rows_ptr, total_words * sizeof(uint32_t));
            gm_on = true;
            gm_rows = static_cast<int>(view.num_rows);
        } else if (view.phase == kShmMaskPhaseCutOnly) {
            gm_cut.assign(view.cut_ids, view.cut_ids + view.n_cut_ids);
        }
        st.pool.ack_consumed(0u, view.seq);
    } else {
        // Graceful fallback if peer answered with legacy stdio MK/MKN/MF.
        std::string gm_err;
        if (!strata::core::mask_parse_reply_rows(reply, gm_on, gm_rows, gm_words, gm_cut, gm_err)) {
            std::fprintf(stderr, "strata serve: %s; the request ends\n", gm_err.c_str());
            finish = "cancel";
            cancelled = true;
            return false;
        }
    }
    if (stop_req.load()) {
        finish = "cancel";
        cancelled = true;
        return false;
    }
    if (gm_on && T > gm_rows) {
        T = gm_rows;
    }
    return true;
    } catch (...) {
        finish = "cancel";
        cancelled = true;
        return false;
    }
}

bool shm_grammar_mask_exchange_batch_pool_agx(
    ShmGrammarMaskPool& pool,
    uint32_t gid,
    const ShmBatchSlotQuery* queries,
    size_t n_queries,
    const std::function<bool(const std::string&)>& send_line,
    const std::function<bool(std::string&)>& next_line,
    std::vector<ShmBatchSlotMaskResult>& results,
    std::string& err) noexcept {
    try {
    results.clear();
    err.clear();
    if (!pool.is_open() || queries == nullptr || n_queries == 0u || n_queries > pool.max_slots()) {
        err = "shm grammar mask batch query invalid pool or count";
        return false;
    }
    if (!send_line || !next_line) {
        err = "shm grammar mask batch query missing I/O callbacks";
        return false;
    }

    uint64_t seen_mask = 0u;
    std::vector<std::pair<uint32_t, uint64_t>> slot_gens;
    slot_gens.reserve(n_queries);
    for (size_t i = 0; i < n_queries; ++i) {
        const ShmBatchSlotQuery& q = queries[i];
        if (q.slot >= pool.max_slots() || q.slot >= 64u) {
            err = "shm grammar mask batch slot out of range";
            return false;
        }
        const uint64_t bit = uint64_t{1} << q.slot;
        if ((seen_mask & bit) != 0u) {
            err = "shm grammar mask batch duplicate slot";
            return false;
        }
        seen_mask |= bit;
        if (q.draft_count > kShmGrammarMaskMaxDraftIds ||
            (pool.max_rows_per_slot() > 0u && q.draft_count >= pool.max_rows_per_slot())) {
            err = "shm grammar mask batch draft_count exceeds slot capacity";
            return false;
        }
        const ShmGrammarSlotCtrl* c = pool.slot_ctrl(q.slot);
        if (c == nullptr) {
            err = "shm grammar mask batch null slot control";
            return false;
        }
        const uint64_t pub = c->published_seq.load(std::memory_order_acquire);
        const uint64_t cons = c->consumed_seq.load(std::memory_order_acquire);
        if (pub > cons + 1u) {
            err = "shm grammar mask batch ping-pong overflow";
            return false;
        }
        if (!pool.write_engine_query(q.slot, q.req_gen, q.draft_ids, q.draft_count, q.engine_flags)) {
            err = "shm grammar mask batch write_engine_query failed";
            return false;
        }
        slot_gens.emplace_back(q.slot, q.req_gen);
    }

    const std::string wire_q = format_mqb_line_agx(gid, slot_gens);
    if (!send_line(wire_q)) {
        err = "shm grammar mask batch send MQB failed";
        return false;
    }
    std::string reply;
    if (!next_line(reply)) {
        err = "shm grammar mask batch EOF waiting for MKB";
        return false;
    }
    ShmMkbReply parsed{};
    if (!parse_mkb_reply_agx(reply, parsed, err)) {
        return false;
    }
    if (parsed.gid != gid) {
        err = "shm grammar mask batch MKB gid mismatch";
        return false;
    }

    std::vector<uint64_t> expected_seqs(n_queries, 0u);
    if (parsed.compact_batch_seq) {
        std::fill(expected_seqs.begin(), expected_seqs.end(), parsed.batch_seq);
    } else {
        if (parsed.entries.size() != n_queries) {
            err = "shm grammar mask batch MKB slot count mismatch";
            return false;
        }
        uint64_t matched_mask = 0u;
        for (const ShmMkbEntry& ent : parsed.entries) {
            bool found = false;
            for (size_t i = 0; i < n_queries; ++i) {
                if (queries[i].slot == ent.slot) {
                    const uint64_t bit = uint64_t{1} << ent.slot;
                    if ((matched_mask & bit) != 0u) {
                        err = "shm grammar mask batch MKB duplicate slot";
                        return false;
                    }
                    matched_mask |= bit;
                    expected_seqs[i] = ent.seq;
                    found = true;
                    break;
                }
            }
            if (!found) {
                err = "shm grammar mask batch MKB unexpected slot";
                return false;
            }
        }
        if (matched_mask != seen_mask) {
            err = "shm grammar mask batch MKB incomplete slot set";
            return false;
        }
    }

    results.reserve(n_queries);
    for (size_t i = 0; i < n_queries; ++i) {
        ShmBatchSlotMaskResult r{};
        r.slot = queries[i].slot;
        r.req_gen = queries[i].req_gen;
        if (!pool.acquire_published_slot(queries[i].slot, queries[i].req_gen,
                                         expected_seqs[i], r.view, err)) {
            results.clear();
            return false;
        }
        r.seq = r.view.seq;
        results.push_back(r);
    }
    return true;
    } catch (...) {
        results.clear();
        return false;
    }
}

bool shm_grammar_mask_exchange_batch_agx(
    uint32_t gid,
    const ShmBatchSlotQuery* queries,
    size_t n_queries,
    const std::function<bool(std::string&)>& next_line,
    std::vector<ShmBatchSlotMaskResult>& results,
    std::string& err) noexcept {
    try {
    results.clear();
    auto& st = serve_mask_state();
    ServeShmGrammarMaskState::CallerGuard cg(st);
    if (!cg.acquired || !st.pool.is_open()) {
        err = "shm grammar mask pool inactive";
        return false;
    }
    auto send_stdout = [](const std::string& line) -> bool {
        if (std::fwrite(line.data(), 1u, line.size(), stdout) != line.size()) return false;
        return std::fflush(stdout) == 0;
    };
    return shm_grammar_mask_exchange_batch_pool_agx(
        st.pool, gid, queries, n_queries, send_stdout, next_line, results, err);
    } catch (...) {
        results.clear();
        return false;
    }
}

void shm_grammar_mask_ack_batch_pool_agx(
    ShmGrammarMaskPool& pool,
    const std::vector<ShmBatchSlotMaskResult>& results) noexcept {
    if (!pool.is_open()) return;
    for (const ShmBatchSlotMaskResult& r : results) {
        pool.ack_consumed(r.slot, r.seq);
    }
}

void shm_grammar_mask_ack_batch_agx(
    const std::vector<ShmBatchSlotMaskResult>& results) noexcept {
    auto& st = serve_mask_state();
    ServeShmGrammarMaskState::CallerGuard cg(st);
    if (!cg.acquired || !st.pool.is_open()) return;
    shm_grammar_mask_ack_batch_pool_agx(st.pool, results);
}

}  // namespace strata::agx
