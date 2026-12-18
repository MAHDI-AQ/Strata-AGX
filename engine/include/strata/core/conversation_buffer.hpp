#pragma once

#include "strata/core/conversation_segment_pool.hpp"
#include "strata/core/progress.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <new>
#ifdef STRATA_Q4_OPT
#include <type_traits>
#endif
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace strata::core {

namespace conversation_buffer_detail {
// Where a segment's bytes come from: the process-wide segment pool (STRATA_PARK_SEGPOOL_MIB, conversation_segment_pool.hpp)
// when one is installed and has a free run for it, else ::operator new as always.  The pool decides by pointer on the way
// back, so allocate and deallocate always agree.
inline void* segment_alloc(size_t bytes) {
    if (SegmentPool* pool = segment_pool())
        if (void* p = pool->allocate(bytes)) return p;
    return ::operator new(bytes);
}
inline void segment_free(void* p, size_t bytes) noexcept {
    if (SegmentPool* pool = segment_pool())
        if (pool->deallocate(p, bytes)) return;
    ::operator delete(p);
}
}   // namespace conversation_buffer_detail

// Snapshot-owned host storage. Appending never relocates existing payloads;
// only the small segment directory can move. No sharing or copy-on-write is
// needed because a parked image and its retained active buffers have one owner.
class ConversationBuffer {
public:
    static constexpr size_t segment_bytes = 16 * 1024 * 1024;
    ConversationBuffer() = default;
    ConversationBuffer(std::initializer_list<uint8_t> values) {
        resize(values.size());
        visit(0, size(), [&](uint8_t* p, size_t n, size_t at) {
            std::memcpy(p, values.begin() + at, n);
            return true;
        });
    }
    ConversationBuffer(const ConversationBuffer&) = default;
    ConversationBuffer& operator=(const ConversationBuffer&) = default;
#ifdef STRATA_Q4_OPT
    ConversationBuffer(ConversationBuffer&& other) noexcept
        : segments_(std::move(other.segments_)),
          size_(std::exchange(other.size_, 0)),
          shared_prefix_(std::move(other.shared_prefix_)),
          shared_prefix_bytes_(std::exchange(other.shared_prefix_bytes_, 0)) {}
    ConversationBuffer& operator=(ConversationBuffer&& other) noexcept {
        if (this == &other) return *this;
        segments_ = std::move(other.segments_);
        size_ = std::exchange(other.size_, 0);
        shared_prefix_ = std::move(other.shared_prefix_);
        shared_prefix_bytes_ = std::exchange(other.shared_prefix_bytes_, 0);
        return *this;
    }
#else
    ConversationBuffer(ConversationBuffer&& other) noexcept
        : segments_(std::move(other.segments_)), size_(std::exchange(other.size_, 0)) {}
    ConversationBuffer& operator=(ConversationBuffer&& other) noexcept {
        if (this == &other) return *this;
        segments_ = std::move(other.segments_);
        size_ = std::exchange(other.size_, 0);
        return *this;
    }
#endif

    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    size_t segment_count() const { return segments_.size(); }
    size_t bytes() const {
        size_t n = segments_.capacity() * sizeof(Segment);
        for (const auto& segment : segments_) n += segment.capacity();
        return n;
    }
#ifdef STRATA_Q4_OPT
    bool has_shared_prefix() const noexcept { return shared_prefix_ != nullptr && shared_prefix_bytes_ > 0; }
    size_t shared_prefix_bytes() const noexcept { return shared_prefix_bytes_; }
    size_t private_size() const noexcept { return size_ >= shared_prefix_bytes_ ? (size_ - shared_prefix_bytes_) : 0; }
    bool shares_prefix_with(const ConversationBuffer& base, size_t prefix_bytes) const noexcept {
        return shared_prefix_.get() == &base && shared_prefix_bytes_ == prefix_bytes;
    }
    void clear_shared_prefix() {
        shared_prefix_.reset();
        shared_prefix_bytes_ = 0;
        segments_.clear();
        size_ = 0;
    }
    /// Copy-on-write materialization of an attached immutable shared prefix into private owned segments.
    void materialize_prefix() {
        if (!has_shared_prefix()) return;
        std::shared_ptr<const ConversationBuffer> sp = std::move(shared_prefix_);
        const size_t pb = std::exchange(shared_prefix_bytes_, 0);
        const size_t total = size_;
        std::vector<Segment> old_tail = std::move(segments_);
        segments_.clear();
        size_ = 0;
        resize_for_overwrite(total);
        size_t dst_off = 0;
        (void) sp->visit(0, pb, [&](const uint8_t* p, size_t n, size_t) {
            write_private_bytes(dst_off, p, n);
            dst_off += n;
            return true;
        });
        for (const auto& seg : old_tail) {
            if (!seg.empty()) {
                write_private_bytes(dst_off, seg.data(), seg.size());
                dst_off += seg.size();
            }
        }
    }
    /// Attach an immutable shared prefix [0 .. prefix_bytes) and allocate private delta storage for [prefix_bytes .. total_size).
    bool attach_shared_prefix(std::shared_ptr<const ConversationBuffer> base, size_t prefix_bytes, size_t total_size) {
        if (!base || prefix_bytes > base->size() || prefix_bytes > total_size) return false;
        segments_.clear();
        shared_prefix_ = (prefix_bytes > 0) ? std::move(base) : nullptr;
        shared_prefix_bytes_ = prefix_bytes;
        size_ = prefix_bytes;
        if (total_size > prefix_bytes) resize_for_overwrite(total_size);
        return true;
    }
    /// Replace [0 .. prefix_bytes) with an immutable refcounted view of `base` after verifying bit-exact equality.
    bool deduplicate_prefix_with(std::shared_ptr<const ConversationBuffer> base, size_t prefix_bytes,
                                 bool verify_equal = true) {
        if (!base || prefix_bytes == 0 || prefix_bytes > size_ || prefix_bytes > base->size()) return false;
        if (shared_prefix_.get() == base.get() && shared_prefix_bytes_ == prefix_bytes) return true;
        if (verify_equal && !equal_prefix(*base, prefix_bytes)) return false;
        const size_t tail_bytes = size_ - prefix_bytes;
        ConversationBuffer delta;
        if (tail_bytes > 0) {
            delta.resize_for_overwrite(tail_bytes);
            size_t dst_at = 0;
            if (!visit(prefix_bytes, tail_bytes, [&](const uint8_t* p, size_t n, size_t) {
                    delta.write_private_bytes(dst_at, p, n);
                    dst_at += n;
                    return true;
                })) return false;
        }
        segments_ = std::move(delta.segments_);
        shared_prefix_ = std::move(base);
        shared_prefix_bytes_ = prefix_bytes;
        return true;
    }
    /// Visits every SegmentPool/heap backing allocation including any attached immutable shared prefix (for O_DIRECT extent pinning).
    template<class Fn> bool visit_all_backing_allocations(Fn fn) const {
        if (shared_prefix_ && !shared_prefix_->visit_all_backing_allocations(fn)) return false;
        return visit_allocations(fn);
    }
#endif
    // Includes the old directory while reserve allocates its replacement.
    // Saturation makes an overflowing estimate fail admission before resize.
    size_t allocation_peak(size_t n) const {
        size_t total = bytes();
        if (n <= size_) return total;
        const size_t spare = segments_.empty() ? 0 : segments_.back().capacity() - segments_.back().size();
        const size_t extra = n - size_ - std::min(n - size_, spare);
        const size_t full = extra / segment_bytes, tail = extra % segment_bytes;
        if (!add(total, full * segment_bytes)) return SIZE_MAX;
#ifdef STRATA_Q4_OPT
        const size_t held = private_size();
        if (tail && !add(total, segment_capacity(tail, full ? segment_bytes :
                segments_.empty() ? 0 : segments_.back().capacity(), held != 0, held))) return SIZE_MAX;
#else
        if (tail && !add(total, segment_capacity(tail, full ? segment_bytes :
                segments_.empty() ? 0 : segments_.back().capacity(), size_ != 0, size_))) return SIZE_MAX;
#endif
        size_t count = segments_.size();
        if (!add(count, full + (tail != 0))) return SIZE_MAX;
        if (count > segments_.capacity() &&
            (count > SIZE_MAX / sizeof(Segment) || !add(total, count * sizeof(Segment)))) return SIZE_MAX;
        return total;
    }
    void resize(size_t n, uint8_t value = 0) { resize_impl(n, &value); }
    void resize_impl(size_t n, const uint8_t* value) {
#ifdef STRATA_Q4_OPT
        if (n < shared_prefix_bytes_) {
            segments_.clear();
            if (n == 0) {
                shared_prefix_.reset();
                shared_prefix_bytes_ = 0;
            } else {
                shared_prefix_bytes_ = n;
            }
            size_ = n;
            return;
        }
#endif
        if (n > size_) {
#ifdef STRATA_Q4_OPT
            const size_t held = private_size();
#else
            const size_t held = size_;
#endif
            const bool growing = held != 0;
            const size_t spare = segments_.empty() ? 0 : segments_.back().capacity() - segments_.back().size();
            const size_t extend = std::min(n - size_, spare);
            const size_t extra = n - size_ - extend;
            segments_.reserve(segments_.size() + extra / segment_bytes + (extra % segment_bytes != 0));
            if (extend) {
                if (value) segments_.back().resize(segments_.back().size() + extend, *value);
                else segments_.back().resize(segments_.back().size() + extend);
                size_ += extend;
            }
            while (size_ < n) {
                const size_t count = std::min(segment_bytes, n - size_);
                const size_t previous = segments_.empty() ? 0 : segments_.back().capacity();
                Segment segment;
                segment.reserve(segment_capacity(count, previous, growing, held));
                if (value) segment.resize(count, *value);
                else segment.resize(count);
                segments_.push_back(std::move(segment));
                size_ += count;
                progress_beat();   // #2049: zero-filling 16 MiB of fresh pages is slow when the host is paging
            }
        } else {
            while (!segments_.empty() && size_ - segments_.back().size() >= n) {
                size_ -= segments_.back().size();
                segments_.pop_back();
            }
            if (size_ > n) segments_.back().resize(segments_.back().size() - (size_ - n));
            size_ = n;
        }
    }
    void pop_back() { resize(size_ - 1); }
    // resize() without the zero fill of what it adds (the fresh pages are not touched here): only for a caller that
    // writes every added byte before anything reads it (STRATA_PARK_ASYNC's background copy)
    void resize_for_overwrite(size_t n) { resize_impl(n, nullptr); }

    // Allocation ranges include the spare capacity in the final segment.
    template<class Fn> bool visit_allocations(Fn fn) const {
        for (size_t i = 0; i < segments_.size(); ++i)
            if (!fn(segments_[i].data(), segments_[i].capacity(), i)) return false;
        return true;
    }

    // fn(pointer, count, absolute_offset); false aborts a transfer immediately.
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) {
#ifdef STRATA_Q4_OPT
        if (offset > size_ || count > size_ - offset) return false;
        if (count > 0 && offset < shared_prefix_bytes_) materialize_prefix();
#endif
        return visit_impl(*this, offset, count, fn);
    }
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) const {
        return visit_impl(*this, offset, count, fn);
    }
    bool read(void* target, size_t offset, size_t count) const {
        return visit(offset, count, [&](const uint8_t* p, size_t n, size_t at) {
            std::memcpy(static_cast<uint8_t*>(target) + (at - offset), p, n);
            return true;
        });
    }
    bool operator==(const ConversationBuffer& other) const {
        if (size_ != other.size_) return false;
#ifdef STRATA_Q4_OPT
        if (has_shared_prefix() || other.has_shared_prefix()) {
            size_t cmp_off = 0;
            if (shared_prefix_.get() == other.shared_prefix_.get() && shared_prefix_ != nullptr &&
                shared_prefix_bytes_ == other.shared_prefix_bytes_) {
                cmp_off = shared_prefix_bytes_;
            }
            return equal_range(other, cmp_off, size_ - cmp_off);
        }
#endif
        size_t a = 0, b = 0, x = 0, y = 0;
        while (a < segments_.size() && b < other.segments_.size()) {
            const auto& left = segments_[a];
            const auto& right = other.segments_[b];
            const size_t n = std::min(left.size() - x, right.size() - y);
            if (std::memcmp(left.data() + x, right.data() + y, n)) return false;
            x += n; y += n;
            if (x == left.size()) { ++a; x = 0; }
            if (y == right.size()) { ++b; y = 0; }
        }
        return true;
    }

private:
    // value-initializes only when asked (resize's explicit fill value): resize_for_overwrite leaves the bytes alone
    // Pins allocated Segment buffers with mlock() on Linux (LAB-R17) to prevent host swap under memory pressure.
    template<class T> struct DefaultInit : std::allocator<T> {
        template<class U> struct rebind { using other = DefaultInit<U>; };
        DefaultInit() = default;
        template<class U> DefaultInit(const DefaultInit<U>&) noexcept {}
        template<class U> void construct(U* p) { ::new ((void*) p) U; }
        template<class U, class... A> void construct(U* p, A&&... a) { ::new ((void*) p) U(std::forward<A>(a)...); }

        T* allocate(std::size_t n) {
            T* p = static_cast<T*>(conversation_buffer_detail::segment_alloc(n * sizeof(T)));
#if defined(__linux__)
            static const bool conv_nohugepage = [] {
                const char* v = std::getenv("STRATA_CONV_NOHUGEPAGE");
                return v != nullptr && v[0] == '1' && v[1] == '\0';
            }();
            static const bool nvme_persist = [] {
                const char* v = std::getenv("STRATA_NVME_PERSIST");
                return v != nullptr && v[0] == '1' && v[1] == '\0';
            }();
            if (p && n > 0) {
                if (nvme_persist && n * sizeof(T) >= (std::size_t(2) << 20)) {
                    (void) ::madvise(p, n * sizeof(T), MADV_HUGEPAGE);
                } else if (conv_nohugepage) {
                    (void) ::madvise(p, n * sizeof(T), MADV_NOHUGEPAGE);
                }
            }
            static const bool conv_no_mlock = [] {
                const char* v = std::getenv("STRATA_CONV_NO_MLOCK");
                return v != nullptr && v[0] == '1';
            }();
            if (p && n > 0 && !conv_no_mlock) {
                if (::mlock(p, n * sizeof(T)) != 0) {
                    static std::atomic<bool> warned{false};
                    if (!warned.exchange(true)) {
                        std::cerr << "[strata] warning: mlock failed for conversation segment ("
                                  << (n * sizeof(T)) << " bytes): " << std::strerror(errno)
                                  << " (check RLIMIT_MEMLOCK)" << std::endl;
                    }
                }
            }
#endif
            return p;
        }

        void deallocate(T* p, std::size_t n) noexcept {
#if defined(__linux__)
            if (p && n > 0) {
                static const bool conv_no_mlock = [] {
                    const char* v = std::getenv("STRATA_CONV_NO_MLOCK");
                    return v != nullptr && v[0] == '1';
                }();
                if (!conv_no_mlock) {
                    ::munlock(p, n * sizeof(T));
                }
                // NEVER call madvise(MADV_DONTNEED) on p here:
                // - Allocations < SegmentPool::min_alloc (512 KiB) come from ::operator new (jemalloc slabs / glibc
                //   heap) shared with libcuda.so.1 and the rest of the process. On Linux, MADV_DONTNEED succeeds on
                //   any 4 KiB-aligned slab slot and rounds length UP to PAGE_SIZE, silently zero-wiping live
                //   neighboring objects on the same page (including CUDA stream semaphores -> Xid 31 HUBCLIENT_FE
                //   FAULT_PDE @ 0x0 + SIGSEGV inside cuStreamSynchronize, and glibc chunk headers -> SIGABRT).
                // - Allocations >= 512 KiB from SegmentPool are managed by SegmentPool::shrink(), which already
                //   issues MADV_DONTNEED strictly on 256 KiB granules under mu_ when state==kFreeWarm and io_pins==0.
                // - Heap page return belongs exclusively to the allocator (STRATA_CONV_JEMALLOC_PURGE=1).
            }
#endif
            conversation_buffer_detail::segment_free(p, n * sizeof(T));
        }
    };
    using Segment = std::vector<uint8_t, DefaultInit<uint8_t>>;
    // A fresh capture allocates exactly its payload. Later appends reserve
    // geometrically growing segments, bounded by 16 MiB. Small chat turns then
    // extend the final allocation instead of adding one transfer per turn.
    // The reserve is also bounded by an eighth of what the buffer held before
    // the append (at least 64 KiB): a parked conversation carries it in every
    // K/V buffer, and at up to 16 MiB each it came to 0.4-0.5 GB of a ~1 GB
    // conversation (Qwen3.8-Flash-Next), counted against the cache's budget.
    static size_t segment_capacity(size_t count, size_t previous, bool growing, size_t held) {
        if (!growing) return count;
        const size_t geometric = std::min(segment_bytes, std::max<size_t>(65536, std::min(previous, segment_bytes/2)*2));
        return std::max(count, std::min(geometric, std::max<size_t>(65536, held / 8)));
    }
    static bool add(size_t& n, size_t extra) {
        if (extra > SIZE_MAX - n) return false;
        n += extra;
        return true;
    }
#ifdef STRATA_Q4_OPT
    void write_private_bytes(size_t offset, const uint8_t* src, size_t count) {
        size_t begin = shared_prefix_bytes_;
        size_t src_at = 0;
        for (auto& segment : segments_) {
            if (!count) break;
            const size_t end = begin + segment.size();
            if (offset < end) {
                const size_t n = std::min(count, end - offset);
                std::memcpy(segment.data() + (offset - begin), src + src_at, n);
                offset += n; src_at += n; count -= n;
            }
            begin = end;
        }
    }
    bool equal_prefix(const ConversationBuffer& other, size_t len) const {
        return equal_range(other, 0, len);
    }
    bool equal_range(const ConversationBuffer& other, size_t offset, size_t len) const {
        if (len == 0) return true;
        if (offset > size_ || len > size_ - offset || offset > other.size_ || len > other.size_ - offset) return false;
        struct Span { const uint8_t* ptr; size_t len; };
        std::vector<Span> a_spans, b_spans;
        (void) visit(offset, len, [&](const uint8_t* p, size_t n, size_t) {
            if (n) a_spans.push_back({p, n});
            return true;
        });
        (void) other.visit(offset, len, [&](const uint8_t* p, size_t n, size_t) {
            if (n) b_spans.push_back({p, n});
            return true;
        });
        size_t ai = 0, bi = 0, ax = 0, bx = 0, rem = len;
        while (rem > 0 && ai < a_spans.size() && bi < b_spans.size()) {
            const size_t n = std::min(rem, std::min(a_spans[ai].len - ax, b_spans[bi].len - bx));
            if (std::memcmp(a_spans[ai].ptr + ax, b_spans[bi].ptr + bx, n) != 0) return false;
            ax += n; bx += n; rem -= n;
            if (ax == a_spans[ai].len) { ++ai; ax = 0; }
            if (bx == b_spans[bi].len) { ++bi; bx = 0; }
        }
        return rem == 0;
    }
    template<class Self, class Fn> static bool visit_impl(Self& self, size_t offset, size_t count, Fn fn) {
        if (offset > self.size_ || count > self.size_ - offset) return false;
        if constexpr (std::is_const_v<Self>) {
            if (count > 0 && offset < self.shared_prefix_bytes_ && self.shared_prefix_) {
                const size_t take = std::min(count, self.shared_prefix_bytes_ - offset);
                if (!self.shared_prefix_->visit(offset, take, fn)) return false;
                offset += take;
                count -= take;
            }
        }
        size_t begin = self.shared_prefix_bytes_;
        for (auto& segment : self.segments_) {
            if (!count) break;
            const size_t end = begin + segment.size();
            if (offset < end) {
                const size_t n = std::min(count, end - offset);
                if (!fn(segment.data() + (offset - begin), n, offset)) return false;
                offset += n; count -= n;
            }
            begin = end;
        }
        return count == 0;
    }
    std::vector<Segment> segments_;
    size_t size_ = 0;
    std::shared_ptr<const ConversationBuffer> shared_prefix_;
    size_t shared_prefix_bytes_ = 0;
#else
    template<class Self, class Fn> static bool visit_impl(Self& self, size_t offset, size_t count, Fn fn) {
        if (offset > self.size_ || count > self.size_ - offset) return false;
        size_t begin = 0;
        for (auto& segment : self.segments_) {
            if (!count) break;
            const size_t end = begin + segment.size();
            if (offset < end) {
                const size_t n = std::min(count, end - offset);
                if (!fn(segment.data() + (offset - begin), n, offset)) return false;
                offset += n; count -= n;
            }
            begin = end;
        }
        return count == 0;
    }
    std::vector<Segment> segments_;
    size_t size_ = 0;
#endif
};

// The caller has validated non-overlapping CPU ranges and grown `parked` to
// max(active_bytes, parked_bytes).  No allocation or address change occurs.
// `written` becomes true before the first destination byte is changed.
inline bool conversation_buffer_exchange(ConversationBuffer& parked, uint8_t* active,
                                         size_t active_bytes, size_t parked_bytes,
                                         uint8_t* scratch, size_t block_bytes, bool& written) {
    if (!scratch || !block_bytes || (!active && (active_bytes || parked_bytes)) ||
        parked.size() < std::max(active_bytes, parked_bytes)) return false;
    auto copy = [](void* dst, const void* src, size_t bytes) {
        constexpr size_t step = size_t(1) << 20;
        auto* d = static_cast<uint8_t*>(dst);
        const auto* s = static_cast<const uint8_t*>(src);
        for (size_t at = 0; at < bytes;) {
            const size_t n = std::min(step, bytes - at);
            std::memcpy(d + at, s + at, n);
            at += n;
            progress_beat();
        }
    };
    const size_t common = std::min(active_bytes, parked_bytes);
    for (size_t at = 0; at < common;) {
        const size_t n = std::min(block_bytes, common - at);
        copy(scratch, active + at, n);
        if (!parked.visit(at, n, [&](uint8_t* p, size_t count, size_t pos) {
                written = true;
                copy(active + pos, p, count);
                copy(p, scratch + (pos - at), count);
                return true;
            })) return false;
        at += n;
    }
    const size_t end = std::max(active_bytes, parked_bytes);
    for (size_t at = common; at < end;) {
        const size_t n = std::min(block_bytes, end - at);
        if (!parked.visit(at, n, [&](uint8_t* p, size_t count, size_t pos) {
                written = true;
                if (active_bytes > parked_bytes) copy(p, active + pos, count);
                else copy(active + pos, p, count);
                return true;
            })) return false;
        at += n;
    }
    return true;
}

} // namespace strata::core
