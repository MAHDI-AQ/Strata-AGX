// src/agx/core/shm_token_ring_agx.cpp - SPSC shared-memory token IPC ring (lock-free atomic data path, mutex-guarded lifecycle).

#include "strata/agx/shm_token_ring.hpp"
#include "strata/agx/env.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#endif
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace strata::agx {

namespace {

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

uint64_t monotonic_now_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

bool is_power_of_two(uint32_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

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

int create_linux_eventfd(bool inheritable) noexcept {
    int flags = EFD_NONBLOCK;
    if (!inheritable) flags |= EFD_CLOEXEC;
    return ::eventfd(0, flags);
}

void futex_wake_shared(std::atomic<uint32_t>* word) noexcept {
    // Non-private FUTEX_WAKE works across independent processes sharing MAP_SHARED pages.
    (void) ::syscall(SYS_futex,
                     reinterpret_cast<uint32_t*>(word),
                     FUTEX_WAKE,
                     1,
                     nullptr,
                     nullptr,
                     0);
}

void futex_wait_shared(std::atomic<uint32_t>* word, uint32_t expected, uint32_t timeout_ms) noexcept {
    struct timespec ts{};
    ts.tv_sec = static_cast<time_t>(timeout_ms / 1000u);
    ts.tv_nsec = static_cast<long>((timeout_ms % 1000u) * 1000000u);
    (void) ::syscall(SYS_futex,
                     reinterpret_cast<uint32_t*>(word),
                     FUTEX_WAIT,
                     expected,
                     &ts,
                     nullptr,
                     0);
}
#endif  // __linux__
#endif  // !_WIN32

// Process-lifetime singleton for `strata --serve` hooks (strictly opt-in via STRATA_SHM_TOKEN_RING=1).
struct ServeShmState {
    std::mutex lifecycle_mu;
    std::mutex push_mu;
    std::atomic<bool> active{false};
    std::atomic<bool> atexit_registered{false};
    std::atomic<uint32_t> active_callers{0};
    ShmTokenRing ring;

    struct CallerGuard {
        ServeShmState& st;
        bool acquired = false;
        explicit CallerGuard(ServeShmState& s) noexcept : st(s) {
            if (!st.active.load(std::memory_order_acquire)) return;
            // Full Dekker seq_cst pair against shm_token_ring_serve_shutdown_agx():
            // prevents x86-TSO / ARM64 StoreLoad reordering from letting munmap() race an active emitter.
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

ServeShmState& serve_shm_state() noexcept {
    static ServeShmState s;
    return s;
}

void serve_shm_atexit_handler() noexcept {
    shm_token_ring_serve_shutdown_agx();
}

}  // namespace

ShmTokenRing::~ShmTokenRing() noexcept {
    close();
}

ShmTokenRing::ShmTokenRing(ShmTokenRing&& other) noexcept
    : map_ptr_(other.map_ptr_),
      map_bytes_(other.map_bytes_),
      hdr_(other.hdr_),
      records_(other.records_),
      capacity_(other.capacity_),
      mask_(other.mask_),
      cached_head_(other.cached_head_),
      cached_tail_(other.cached_tail_),
      next_seq_(other.next_seq_),
      shm_fd_(other.shm_fd_),
      event_fd_(other.event_fd_),
      owns_shm_fd_(other.owns_shm_fd_),
      owns_event_fd_(other.owns_event_fd_),
      owns_shm_name_(other.owns_shm_name_),
      is_producer_(other.is_producer_),
      backend_(other.backend_),
      shm_name_(std::move(other.shm_name_)) {
    other.map_ptr_ = nullptr;
    other.map_bytes_ = 0;
    other.hdr_ = nullptr;
    other.records_ = nullptr;
    other.capacity_ = 0;
    other.mask_ = 0;
    other.cached_head_ = 0;
    other.cached_tail_ = 0;
    other.next_seq_ = 0;
    other.shm_fd_ = -1;
    other.event_fd_ = -1;
    other.owns_shm_fd_ = false;
    other.owns_event_fd_ = false;
    other.owns_shm_name_ = false;
    other.is_producer_ = false;
    other.backend_ = ShmRingBackend::None;
    other.shm_name_.clear();
}

ShmTokenRing& ShmTokenRing::operator=(ShmTokenRing&& other) noexcept {
    if (this == &other) return *this;
    close();
    map_ptr_ = other.map_ptr_;
    map_bytes_ = other.map_bytes_;
    hdr_ = other.hdr_;
    records_ = other.records_;
    capacity_ = other.capacity_;
    mask_ = other.mask_;
    cached_head_ = other.cached_head_;
    cached_tail_ = other.cached_tail_;
    next_seq_ = other.next_seq_;
    shm_fd_ = other.shm_fd_;
    event_fd_ = other.event_fd_;
    owns_shm_fd_ = other.owns_shm_fd_;
    owns_event_fd_ = other.owns_event_fd_;
    owns_shm_name_ = other.owns_shm_name_;
    is_producer_ = other.is_producer_;
    backend_ = other.backend_;
    shm_name_ = std::move(other.shm_name_);

    other.map_ptr_ = nullptr;
    other.map_bytes_ = 0;
    other.hdr_ = nullptr;
    other.records_ = nullptr;
    other.capacity_ = 0;
    other.mask_ = 0;
    other.cached_head_ = 0;
    other.cached_tail_ = 0;
    other.next_seq_ = 0;
    other.shm_fd_ = -1;
    other.event_fd_ = -1;
    other.owns_shm_fd_ = false;
    other.owns_event_fd_ = false;
    other.owns_shm_name_ = false;
    other.is_producer_ = false;
    other.backend_ = ShmRingBackend::None;
    other.shm_name_.clear();
    return *this;
}

bool ShmTokenRing::is_supported() noexcept {
#if defined(_WIN32)
    return false;
#else
    return true;
#endif
}

uint32_t ShmTokenRing::sanitize_capacity(uint32_t requested) noexcept {
    if (requested == 0u) return kShmTokenRingDefaultCapacity;
    if (requested <= kShmTokenRingMinCapacity) return kShmTokenRingMinCapacity;
    if (requested >= kShmTokenRingMaxCapacity) return kShmTokenRingMaxCapacity;
    if (is_power_of_two(requested)) return requested;
    uint32_t cap = kShmTokenRingMinCapacity;
    while (cap < requested && cap < kShmTokenRingMaxCapacity) {
        cap <<= 1u;
    }
    return cap;
}

size_t ShmTokenRing::region_bytes(uint32_t capacity) noexcept {
    return static_cast<size_t>(kShmTokenRingHeaderBytes) +
           static_cast<size_t>(capacity) * sizeof(ShmTokenRecord);
}

bool ShmTokenRing::map_and_validate(int fd,
                                    bool initialize,
                                    uint32_t capacity,
                                    uint32_t hdr_flags,
                                    bool as_producer,
                                    std::string& err) {
#if defined(_WIN32)
    (void) fd;
    (void) initialize;
    (void) capacity;
    (void) hdr_flags;
    (void) as_producer;
    err = "shm token ring unsupported on Windows";
    return false;
#else
    size_t total_bytes = 0;
    if (initialize) {
        capacity = sanitize_capacity(capacity);
        total_bytes = region_bytes(capacity);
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
        if (st.st_size < static_cast<off_t>(sizeof(ShmTokenRingHeader))) {
            err = "shm token ring backing file smaller than header";
            return false;
        }
        total_bytes = static_cast<size_t>(st.st_size);
    }

    void* ptr = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        err = errno_str("mmap");
        return false;
    }

    auto* hdr = reinterpret_cast<ShmTokenRingHeader*>(ptr);
    if (initialize) {
        std::memset(ptr, 0, sizeof(ShmTokenRingHeader));
        hdr->magic = kShmTokenRingMagic;
        hdr->version = kShmTokenRingVersion;
        hdr->capacity = capacity;
        hdr->mask = capacity - 1u;
        hdr->record_size = static_cast<uint32_t>(sizeof(ShmTokenRecord));
        hdr->header_size = static_cast<uint32_t>(sizeof(ShmTokenRingHeader));
        const uint32_t my_pid = static_cast<uint32_t>(::getpid());
        hdr->producer_pid = as_producer ? my_pid : 0u;
        hdr->consumer_pid = as_producer ? 0u : my_pid;
        hdr->created_ns = monotonic_now_ns();
        hdr->flags = hdr_flags;
        hdr->head.store(0u, std::memory_order_relaxed);
        hdr->producer_seq.store(0u, std::memory_order_relaxed);
        hdr->dropped_or_fallback.store(0u, std::memory_order_relaxed);
        hdr->producer_closed.store(0u, std::memory_order_relaxed);
        hdr->producer_wake_count.store(0u, std::memory_order_relaxed);
        hdr->tail.store(0u, std::memory_order_relaxed);
        hdr->consumer_sleeping.store(0u, std::memory_order_relaxed);
        hdr->futex_word.store(0u, std::memory_order_relaxed);
        hdr->consumer_closed.store(0u, std::memory_order_relaxed);
        hdr->consumer_batches.store(0u, std::memory_order_relaxed);
        hdr->producer_backpressure_waits.store(0u, std::memory_order_relaxed);
        hdr->producer_tokens_written.store(0u, std::memory_order_relaxed);
        hdr->consumer_tokens_read.store(0u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
    } else {
        std::atomic_thread_fence(std::memory_order_acquire);
        if (hdr->magic != kShmTokenRingMagic) {
            ::munmap(ptr, total_bytes);
            err = "shm token ring header magic mismatch";
            return false;
        }
        if (hdr->version != kShmTokenRingVersion) {
            ::munmap(ptr, total_bytes);
            err = "shm token ring header version mismatch";
            return false;
        }
        if (hdr->header_size != sizeof(ShmTokenRingHeader) ||
            hdr->record_size != sizeof(ShmTokenRecord)) {
            ::munmap(ptr, total_bytes);
            err = "shm token ring header/record size mismatch";
            return false;
        }
        const uint32_t cap = hdr->capacity;
        if (!is_power_of_two(cap) || cap < kShmTokenRingMinCapacity ||
            cap > kShmTokenRingMaxCapacity || hdr->mask != (cap - 1u)) {
            ::munmap(ptr, total_bytes);
            err = "shm token ring invalid capacity/mask";
            return false;
        }
        const size_t expected_bytes = region_bytes(cap);
        if (total_bytes < expected_bytes) {
            ::munmap(ptr, total_bytes);
            err = "shm token ring backing file truncated";
            return false;
        }
        capacity = cap;
        const uint32_t my_pid = static_cast<uint32_t>(::getpid());
        if (as_producer && hdr->producer_pid == 0u) {
            hdr->producer_pid = my_pid;
        } else if (!as_producer && hdr->consumer_pid == 0u) {
            hdr->consumer_pid = my_pid;
        }
    }

    map_ptr_ = ptr;
    map_bytes_ = total_bytes;
    hdr_ = hdr;
    records_ = reinterpret_cast<ShmTokenRecord*>(
        reinterpret_cast<uint8_t*>(ptr) + sizeof(ShmTokenRingHeader));
    capacity_ = capacity;
    mask_ = capacity - 1u;
    cached_head_ = hdr_->head.load(std::memory_order_acquire);
    cached_tail_ = hdr_->tail.load(std::memory_order_acquire);
    next_seq_ = hdr_->producer_seq.load(std::memory_order_relaxed);
    is_producer_ = as_producer;
    return true;
#endif
}

bool ShmTokenRing::create_shm(const std::string& shm_name,
                              uint32_t capacity,
                              bool use_eventfd,
                              bool allow_memfd_fallback,
                              std::string& err) {
    close();
#if defined(_WIN32)
    (void) shm_name;
    (void) capacity;
    (void) use_eventfd;
    (void) allow_memfd_fallback;
    err = "shm token ring unsupported on Windows";
    return false;
#else
    if (!valid_posix_shm_name(shm_name)) {
        err = "invalid POSIX shm name (must start with '/' and contain no nested '/')";
        return false;
    }

    int fd = ::shm_open(shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) {
        const std::string shm_err = errno_str("shm_open");
        if (allow_memfd_fallback) {
            std::string memfd_err;
            if (create_memfd(capacity, use_eventfd, /*inheritable_fds=*/false, memfd_err)) {
                return true;
            }
            err = shm_err + "; memfd fallback: " + memfd_err;
            return false;
        }
        err = shm_err;
        return false;
    }

    shm_fd_ = fd;
    owns_shm_fd_ = true;
    shm_name_ = shm_name;
    owns_shm_name_ = true;
    backend_ = ShmRingBackend::PosixShm;

    uint32_t hdr_flags = 0u;
#if defined(__linux__)
    hdr_flags |= kShmHdrFutexWake;
    if (use_eventfd) {
        const int efd = create_linux_eventfd(/*inheritable=*/false);
        if (efd >= 0) {
            event_fd_ = efd;
            owns_event_fd_ = true;
            hdr_flags |= kShmHdrHasEventfd;
        }
    }
#else
    (void) use_eventfd;
#endif

    if (!map_and_validate(fd, /*initialize=*/true, capacity, hdr_flags, /*as_producer=*/false, err)) {
        close();
        return false;
    }
    return true;
#endif
}

bool ShmTokenRing::create_memfd(uint32_t capacity,
                                bool use_eventfd,
                                bool inheritable_fds,
                                std::string& err) {
    close();
#if !defined(__linux__)
    (void) capacity;
    (void) use_eventfd;
    (void) inheritable_fds;
    err = "memfd_create unsupported on this platform";
    return false;
#else
    const int fd = create_linux_memfd("strata_agx_tok_ring", inheritable_fds);
    if (fd < 0) {
        err = errno_str("memfd_create");
        return false;
    }
    shm_fd_ = fd;
    owns_shm_fd_ = true;
    owns_shm_name_ = false;
    shm_name_.clear();
    backend_ = ShmRingBackend::Memfd;

    uint32_t hdr_flags = kShmHdrMemfdBacked | kShmHdrFutexWake;
    if (use_eventfd) {
        const int efd = create_linux_eventfd(inheritable_fds);
        if (efd >= 0) {
            event_fd_ = efd;
            owns_event_fd_ = true;
            hdr_flags |= kShmHdrHasEventfd;
        }
    }

    if (!map_and_validate(fd, /*initialize=*/true, capacity, hdr_flags, /*as_producer=*/false, err)) {
        close();
        return false;
    }
    return true;
#endif
}

bool ShmTokenRing::attach_shm(const std::string& shm_name,
                              int event_fd,
                              bool as_producer,
                              std::string& err) {
    close();
#if defined(_WIN32)
    (void) shm_name;
    (void) event_fd;
    (void) as_producer;
    err = "shm token ring unsupported on Windows";
    return false;
#else
    if (!valid_posix_shm_name(shm_name)) {
        err = "invalid POSIX shm name";
        return false;
    }
    const int fd = ::shm_open(shm_name.c_str(), O_RDWR | O_CLOEXEC, 0);
    if (fd < 0) {
        err = errno_str("shm_open(attach)");
        return false;
    }
    shm_fd_ = fd;
    owns_shm_fd_ = true;
    shm_name_ = shm_name;
    owns_shm_name_ = false;
    event_fd_ = event_fd;
    owns_event_fd_ = false;
    backend_ = ShmRingBackend::PosixShm;

    if (!map_and_validate(fd, /*initialize=*/false, 0u, 0u, as_producer, err)) {
        close();
        return false;
    }
    return true;
#endif
}

bool ShmTokenRing::attach_fd(int shm_fd,
                             int event_fd,
                             bool take_fd_ownership,
                             bool as_producer,
                             std::string& err) {
    close();
#if defined(_WIN32)
    (void) shm_fd;
    (void) event_fd;
    (void) take_fd_ownership;
    (void) as_producer;
    err = "shm token ring unsupported on Windows";
    return false;
#else
    if (shm_fd < 0) {
        err = "invalid shm_fd";
        return false;
    }
    shm_fd_ = shm_fd;
    owns_shm_fd_ = take_fd_ownership;
    owns_shm_name_ = false;
    shm_name_.clear();
    event_fd_ = event_fd;
    owns_event_fd_ = false;
    backend_ = ShmRingBackend::Memfd;

    if (!map_and_validate(shm_fd, /*initialize=*/false, 0u, 0u, as_producer, err)) {
        close();
        return false;
    }
    if ((hdr_->flags & kShmHdrMemfdBacked) == 0u) {
        backend_ = ShmRingBackend::PosixShm;
    }
    return true;
#endif
}

bool ShmTokenRing::open_from_env(std::string& err) {
    close();
    if (!env().shm_token_ring) {
        err = "STRATA_SHM_TOKEN_RING is disabled (default=0)";
        return false;
    }
#if defined(_WIN32)
    err = "shm token ring unsupported on Windows; falling back to pipe IPC";
    return false;
#else
    const int efd = parse_env_fd("STRATA_SHM_TOKEN_RING_EVENTFD");
    const int inherited_fd = parse_env_fd("STRATA_SHM_TOKEN_RING_FD");
    if (inherited_fd >= 0) {
        return attach_fd(inherited_fd, efd, /*take_fd_ownership=*/false, /*as_producer=*/true, err);
    }
    const char* name = std::getenv("STRATA_SHM_TOKEN_RING_NAME");
    if (name == nullptr || name[0] == '\0') {
        err = "STRATA_SHM_TOKEN_RING=1 set without STRATA_SHM_TOKEN_RING_NAME or STRATA_SHM_TOKEN_RING_FD";
        return false;
    }
    return attach_shm(std::string(name), efd, /*as_producer=*/true, err);
#endif
}

void ShmTokenRing::wake_consumer() noexcept {
#if !defined(_WIN32)
    if (hdr_ == nullptr) return;
    hdr_->producer_wake_count.store(
        hdr_->producer_wake_count.load(std::memory_order_relaxed) + 1u,
        std::memory_order_relaxed);
#if defined(__linux__)
    if (event_fd_ >= 0) {
        const uint64_t one = 1u;
        const ssize_t rc = ::write(event_fd_, &one, sizeof(one));
        (void) rc;  // EAGAIN means eventfd is already non-zero (consumer already woken).
    }
    hdr_->futex_word.fetch_add(1u, std::memory_order_release);
    futex_wake_shared(&hdr_->futex_word);
#endif
#endif
}

bool ShmTokenRing::push(int32_t slot_id,
                        int32_t tok_id,
                        uint32_t flags,
                        float logprob_f32,
                        uint32_t backpressure_timeout_ms) noexcept {
    ShmTokenRecord rec{};
    rec.slot_id = slot_id;
    rec.tok_id = tok_id;
    rec.flags = flags;
    rec.logprob_f32 = logprob_f32;
    rec.seq_no = 0u;
    return push_batch(&rec, 1u, backpressure_timeout_ms) == 1u;
}

size_t ShmTokenRing::push_batch(const ShmTokenRecord* records,
                                size_t count,
                                uint32_t backpressure_timeout_ms) noexcept {
    if (hdr_ == nullptr || records_ == nullptr || records == nullptr || count == 0u) {
        return 0u;
    }

    size_t written = 0u;
    uint64_t head = hdr_->head.load(std::memory_order_relaxed);
    const uint64_t cap = static_cast<uint64_t>(capacity_);
    const uint32_t mask = mask_;

    while (written < count) {
        uint64_t free_slots = cap - (head - cached_tail_);
        if (free_slots == 0u) {
            cached_tail_ = hdr_->tail.load(std::memory_order_acquire);
            free_slots = cap - (head - cached_tail_);
        }

        if (free_slots == 0u) {
            // Bounded backpressure wait: never silently drop tokens, never deadlock on dead consumer.
            hdr_->producer_backpressure_waits.store(
                hdr_->producer_backpressure_waits.load(std::memory_order_relaxed) + 1u,
                std::memory_order_relaxed);
            const auto deadline = std::chrono::steady_clock::now() +
                                  std::chrono::milliseconds(backpressure_timeout_ms);
            uint32_t spins = 0u;
            while (free_slots == 0u) {
                if (hdr_->consumer_closed.load(std::memory_order_acquire) != 0u) {
                    hdr_->dropped_or_fallback.store(
                        hdr_->dropped_or_fallback.load(std::memory_order_relaxed) + (count - written),
                        std::memory_order_relaxed);
                    return written;
                }
                if (spins < 256u) {
                    cpu_relax();
                    ++spins;
                } else {
                    if (std::chrono::steady_clock::now() >= deadline) {
                        hdr_->dropped_or_fallback.store(
                            hdr_->dropped_or_fallback.load(std::memory_order_relaxed) + (count - written),
                            std::memory_order_relaxed);
                        return written;
                    }
                    std::this_thread::yield();
                }
                cached_tail_ = hdr_->tail.load(std::memory_order_acquire);
                free_slots = cap - (head - cached_tail_);
            }
        }

        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(
            free_slots, static_cast<uint64_t>(count - written)));
        for (size_t i = 0u; i < chunk; ++i) {
            ShmTokenRecord r = records[written + i];
            if (r.seq_no == 0u) {
                r.seq_no = ++next_seq_;
            } else if (r.seq_no > next_seq_) {
                next_seq_ = r.seq_no;
            }
            records_[(head + i) & mask] = r;
        }

        head += chunk;
        written += chunk;
        hdr_->producer_seq.store(next_seq_, std::memory_order_relaxed);
        hdr_->producer_tokens_written.store(
            hdr_->producer_tokens_written.load(std::memory_order_relaxed) + chunk,
            std::memory_order_relaxed);
        // Release store ensures payload writes are visible before `head` advances.
        hdr_->head.store(head, std::memory_order_release);

        // Dekker store-load fence: guarantees `head` store is globally visible before reading
        // `consumer_sleeping` so a consumer transitioning to sleep can never miss a wake.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (hdr_->consumer_sleeping.load(std::memory_order_acquire) != 0u) {
            wake_consumer();
        }
    }

    return written;
}

size_t ShmTokenRing::pop_batch(ShmTokenRecord* out, size_t max_count) noexcept {
    if (hdr_ == nullptr || records_ == nullptr || out == nullptr || max_count == 0u) {
        return 0u;
    }

    uint64_t tail = hdr_->tail.load(std::memory_order_relaxed);
    uint64_t avail = cached_head_ - tail;
    if (avail == 0u) {
        cached_head_ = hdr_->head.load(std::memory_order_acquire);
        avail = cached_head_ - tail;
        if (avail == 0u) return 0u;
    }

    const size_t n = static_cast<size_t>(std::min<uint64_t>(avail, static_cast<uint64_t>(max_count)));
    const uint32_t mask = mask_;
    const uint32_t start = static_cast<uint32_t>(tail & mask);
    const size_t first_part = std::min<size_t>(n, static_cast<size_t>(capacity_ - start));
    std::memcpy(out, records_ + start, first_part * sizeof(ShmTokenRecord));
    if (first_part < n) {
        std::memcpy(out + first_part, records_, (n - first_part) * sizeof(ShmTokenRecord));
    }

    tail += n;
    hdr_->tail.store(tail, std::memory_order_release);
    hdr_->consumer_tokens_read.store(
        hdr_->consumer_tokens_read.load(std::memory_order_relaxed) + n,
        std::memory_order_relaxed);
    hdr_->consumer_batches.store(
        hdr_->consumer_batches.load(std::memory_order_relaxed) + 1u,
        std::memory_order_relaxed);
    return n;
}

bool ShmTokenRing::wait_for_data(uint64_t observed_tail, uint32_t wait_timeout_ms) noexcept {
    if (hdr_ == nullptr) return false;

    // Publish sleeping state BEFORE re-checking `head` (paired with producer's seq_cst fence).
#if defined(__linux__)
    const uint32_t futex_epoch = hdr_->futex_word.load(std::memory_order_acquire);
#endif
    hdr_->consumer_sleeping.store(1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);

    cached_head_ = hdr_->head.load(std::memory_order_acquire);
    if (cached_head_ != observed_tail || hdr_->producer_closed.load(std::memory_order_acquire) != 0u) {
        hdr_->consumer_sleeping.store(0u, std::memory_order_release);
        return cached_head_ != observed_tail;
    }

#if defined(__linux__)
    if (event_fd_ >= 0) {
        struct pollfd pfd{};
        pfd.fd = event_fd_;
        pfd.events = POLLIN;
        const int rc = ::poll(&pfd, 1, static_cast<int>(wait_timeout_ms));
        if (rc > 0 && (pfd.revents & POLLIN) != 0) {
            uint64_t val = 0u;
            const ssize_t r = ::read(event_fd_, &val, sizeof(val));
            (void) r;
        }
    } else {
        futex_wait_shared(&hdr_->futex_word, futex_epoch, wait_timeout_ms);
    }
#else
    if (wait_timeout_ms > 0u) {
        std::this_thread::sleep_for(std::chrono::milliseconds(std::min<uint32_t>(wait_timeout_ms, 5u)));
    }
#endif

    hdr_->consumer_sleeping.store(0u, std::memory_order_release);
    cached_head_ = hdr_->head.load(std::memory_order_acquire);
    return cached_head_ != observed_tail;
}

size_t ShmTokenRing::pop_batch_wait(ShmTokenRecord* out,
                                    size_t max_count,
                                    uint32_t spin_iters,
                                    uint32_t wait_timeout_ms) noexcept {
    size_t n = pop_batch(out, max_count);
    if (n > 0u || hdr_ == nullptr) return n;

    // Phase 1: short user-space adaptive spin to absorb sub-millisecond decode bursts with zero syscalls.
    for (uint32_t i = 0u; i < spin_iters; ++i) {
        cpu_relax();
        n = pop_batch(out, max_count);
        if (n > 0u) return n;
        if (hdr_->producer_closed.load(std::memory_order_acquire) != 0u) {
            return pop_batch(out, max_count);
        }
    }

    // Phase 2: kernel adaptive sleep (eventfd poll or cross-process futex wait).
    const uint64_t tail = hdr_->tail.load(std::memory_order_relaxed);
    if (wait_for_data(tail, wait_timeout_ms)) {
        return pop_batch(out, max_count);
    }
    return pop_batch(out, max_count);
}

void ShmTokenRing::mark_producer_closed() noexcept {
    if (hdr_ == nullptr) return;
    hdr_->producer_closed.store(1u, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (hdr_->consumer_sleeping.load(std::memory_order_acquire) != 0u) {
        wake_consumer();
    }
}

void ShmTokenRing::mark_consumer_closed() noexcept {
    if (hdr_ == nullptr) return;
    hdr_->consumer_closed.store(1u, std::memory_order_release);
}

bool ShmTokenRing::unlink_shm() noexcept {
#if defined(_WIN32)
    owns_shm_name_ = false;
    return false;
#else
    if (!owns_shm_name_ || shm_name_.empty()) return false;
    owns_shm_name_ = false;
    return ::shm_unlink(shm_name_.c_str()) == 0;
#endif
}

void ShmTokenRing::close() noexcept {
    if (hdr_ != nullptr) {
        if (is_producer_) {
            mark_producer_closed();
        } else {
            mark_consumer_closed();
        }
    }
#if !defined(_WIN32)
    if (map_ptr_ != nullptr && map_bytes_ > 0u) {
        ::munmap(map_ptr_, map_bytes_);
    }
    if (owns_shm_fd_ && shm_fd_ >= 0) {
        ::close(shm_fd_);
    }
    if (owns_event_fd_ && event_fd_ >= 0) {
        ::close(event_fd_);
    }
    if (owns_shm_name_ && !shm_name_.empty()) {
        ::shm_unlink(shm_name_.c_str());
    }
#endif
    map_ptr_ = nullptr;
    map_bytes_ = 0;
    hdr_ = nullptr;
    records_ = nullptr;
    capacity_ = 0;
    mask_ = 0;
    cached_head_ = 0;
    cached_tail_ = 0;
    next_seq_ = 0;
    shm_fd_ = -1;
    event_fd_ = -1;
    owns_shm_fd_ = false;
    owns_event_fd_ = false;
    owns_shm_name_ = false;
    is_producer_ = false;
    backend_ = ShmRingBackend::None;
    shm_name_.clear();
}

uint64_t ShmTokenRing::available() const noexcept {
    if (hdr_ == nullptr) return 0u;
    const uint64_t h = hdr_->head.load(std::memory_order_acquire);
    const uint64_t t = hdr_->tail.load(std::memory_order_acquire);
    return (h >= t) ? (h - t) : 0u;
}

bool ShmTokenRing::producer_closed() const noexcept {
    return hdr_ == nullptr || hdr_->producer_closed.load(std::memory_order_acquire) != 0u;
}

bool ShmTokenRing::consumer_closed() const noexcept {
    return hdr_ == nullptr || hdr_->consumer_closed.load(std::memory_order_acquire) != 0u;
}

// =================================================================================================
// Serve-mode process singleton hooks (opt-in STRATA_SHM_TOKEN_RING=1, default=0)
// =================================================================================================

bool shm_token_ring_serve_init_agx() noexcept {
    try {
        auto& st = serve_shm_state();
        std::lock_guard<std::mutex> lk(st.lifecycle_mu);
        if (!env().shm_token_ring) {
            st.active.store(false, std::memory_order_release);
            return false;
        }
        if (st.active.load(std::memory_order_acquire)) {
            return true;
        }
        std::string err;
        if (!st.ring.open_from_env(err)) {
            std::fprintf(stderr, "strata-agx shm_token_ring: disabled/fallback (%s)\n", err.c_str());
            st.active.store(false, std::memory_order_release);
            return false;
        }
        if (!st.atexit_registered.exchange(true, std::memory_order_acq_rel)) {
            std::atexit(serve_shm_atexit_handler);
        }
        st.active.store(true, std::memory_order_seq_cst);
        std::printf("INFO shm_token_ring=1 capacity=%u backend=%s\n",
                    st.ring.capacity(),
                    st.ring.backend() == ShmRingBackend::Memfd ? "memfd" : "posix_shm");
        return true;
    } catch (...) {
        serve_shm_state().active.store(false, std::memory_order_release);
        return false;
    }
}

bool shm_token_ring_emit_bt_agx(int32_t slot_id,
                                int32_t tok_id,
                                uint32_t flags,
                                float logprob_f32) noexcept {
    auto& st = serve_shm_state();
    ServeShmState::CallerGuard cg(st);
    if (!cg.acquired) {
        return false;
    }
    std::lock_guard<std::mutex> lk(st.push_mu);
    if (st.ring.push(slot_id, tok_id, flags, logprob_f32)) {
        return true;
    }
    // Fail-closed: if consumer died or backpressure timed out, disable ring and let caller emit pipe text.
    st.active.store(false, std::memory_order_release);
    return false;
}

size_t shm_token_ring_emit_bt_batch_agx(const ShmTokenRecord* records,
                                        size_t count) noexcept {
    if (records == nullptr || count == 0u) return 0u;
    auto& st = serve_shm_state();
    ServeShmState::CallerGuard cg(st);
    if (!cg.acquired) {
        return 0u;
    }
    std::lock_guard<std::mutex> lk(st.push_mu);
    const size_t written = st.ring.push_batch(records, count);
    if (written < count) {
        // Fail-closed: disable ring so caller falls back [written..count) to stdout text.
        st.active.store(false, std::memory_order_release);
    }
    return written;
}

void shm_token_ring_serve_shutdown_agx() noexcept {
    auto& st = serve_shm_state();
    std::lock_guard<std::mutex> lk(st.lifecycle_mu);
    st.active.store(false, std::memory_order_seq_cst);
    // Drain all in-flight emitters BEFORE munmap() so concurrent threads never UAF/SIGSEGV on exit.
    while (st.active_callers.load(std::memory_order_seq_cst) != 0u) {
        std::this_thread::yield();
    }
    st.ring.close();
}

bool shm_token_ring_serve_active_agx() noexcept {
    return serve_shm_state().active.load(std::memory_order_acquire);
}

}  // namespace strata::agx
