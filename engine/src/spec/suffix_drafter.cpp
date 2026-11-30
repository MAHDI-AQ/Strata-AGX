// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstdlib>

namespace strata::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
bool suffix_epoch_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SUFFIX_EPOCH_TABLE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}
}  // namespace

uint64_t SuffixDrafter::step_hash64(uint64_t h, int32_t tok) {
    return (h ^ (uint64_t) (uint32_t) tok ^ 0x9E3779B97F4A7C15ull) * 0xBF58476D1CE4E5B9ull;
}

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)),
      epoch_mode_(suffix_epoch_env()) {
    size_t cap = 1;
    while (cap < capacity_tokens * 2) cap <<= 1;          // load factor <= 0.5 at the nominal capacity
    if (epoch_mode_) cap = std::min<size_t>(cap, size_t(1) << 16);   // 65,536 * 32B = 2.0 MiB (L3-resident)
    table_.assign(cap, Slot{});
    mask_ = cap - 1;
    hist_.reserve(capacity_tokens);
}

void SuffixDrafter::reset() {
    hist_.clear();
    last_match_ = 0;
    hash64_ = 0;
    if (epoch_mode_) {
        if (++epoch_ == 0) {
            std::fill(table_.begin(), table_.end(), Slot{});
            epoch_ = 1;
        }
        return;
    }
    std::fill(table_.begin(), table_.end(), Slot{});
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {
    const size_t max_probes = epoch_mode_ ? std::min<size_t>(mask_, 16) : mask_;
    for (size_t i = key & mask_, probes = 0; probes <= max_probes; i = (i + 1) & mask_, ++probes) {
        Slot& s = table_[i];
        const bool empty = epoch_mode_ ? (s.epoch != epoch_ || s.key == 0) : (s.key == 0);
        if (!empty && s.key == key) return &s;
        if (empty) {
            if (!insert) return nullptr;
            s.key = key;
            s.epoch = epoch_;
            s.n = 0;
            return &s;
        }
    }
    if (epoch_mode_ && insert) {
        Slot& s = table_[key & mask_];
        s.key = key;
        s.epoch = epoch_;
        s.n = 0;
        return &s;
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    constexpr size_t kColdHead = 2048, kColdTail = 16384;
    const bool window_index = epoch_mode_ && n > (kColdHead + kColdTail);
    const size_t skip_lo = kColdHead, skip_hi = window_index ? (n - kColdTail) : 0;
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        hash64_ = step_hash64(hash64_, tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end < 2) continue;
        if (window_index && i >= skip_lo && i < skip_hi) continue;
        Slot* s = find_slot(key_at(end), true);
        if (s == nullptr) continue;
        for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = (uint32_t) end;
        if (s->n < WAYS) ++s->n;
    }
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    const Slot* s = find_slot(key_at(cur), false);
    if (s == nullptr) return 0;
    size_t best_end = 0;
    int best_len = 0;
    for (int w = 0; w < s->n; ++w) {
        const size_t p = s->pos[w];
        if (p >= cur) continue;                             // the current suffix itself
        int len = 0;
        while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
        if (len > best_len) { best_len = len; best_end = p; }   // most recent first, so ties keep the newer
    }
    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    if (n_extra <= 0) return propose(max_k, out);
    // the index holds the history's trigrams only: appended without indexing, the extra tokens just form the suffix
    const size_t n0 = hist_.size();
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose(max_k, out);
    hist_.resize(n0);
    return k;
}

}  // namespace strata::spec
