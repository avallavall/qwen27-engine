#include "lookup.h"

#include <algorithm>

namespace q27 {

namespace {
inline uint64_t mix(uint64_t k) {
  k ^= k >> 33; k *= 0xff51afd7ed558ccdull;
  k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ull;
  return k ^ (k >> 33);
}
}  // namespace

NgramLookup::NgramLookup(int max_cand) : max_cand_(max_cand) { clear(); }

void NgramLookup::clear() {
  tok_.clear();
  prev_.clear();
  tab_.assign(1 << 16, Slot{kEmpty, -1});
  used_ = 0;
}

// Token ids are below 2^18 (vocab 248,320), so a 3-gram packs into 54 bits exactly (no hash collisions).
bool NgramLookup::key_at(int end, uint64_t& key) const {
  if (end < kGram - 1) return false;
  key = 0;
  for (int i = end - kGram + 1; i <= end; i++) {
    const int t = tok_[i];
    if (t < 0 || t >= (1 << 18)) return false;
    key = (key << 18) | (uint64_t)t;
  }
  return true;
}

NgramLookup::Slot* NgramLookup::find(uint64_t key) {
  const size_t mask = tab_.size() - 1;
  for (size_t i = mix(key) & mask;; i = (i + 1) & mask) {
    if (tab_[i].key == key) return &tab_[i];
    if (tab_[i].key == kEmpty) return nullptr;
  }
}
const NgramLookup::Slot* NgramLookup::find(uint64_t key) const { return const_cast<NgramLookup*>(this)->find(key); }

NgramLookup::Slot& NgramLookup::insert(uint64_t key) {
  if (2 * (used_ + 1) > tab_.size()) grow();
  const size_t mask = tab_.size() - 1;
  size_t i = mix(key) & mask;
  for (; tab_[i].key != kEmpty; i = (i + 1) & mask)
    if (tab_[i].key == key) return tab_[i];
  used_++;
  tab_[i] = Slot{key, -1};
  return tab_[i];
}

void NgramLookup::grow() {
  std::vector<Slot> old;
  old.swap(tab_);
  tab_.assign(old.size() * 2, Slot{kEmpty, -1});
  const size_t mask = tab_.size() - 1;
  for (const Slot& s : old) {
    if (s.key == kEmpty) continue;
    size_t i = mix(s.key) & mask;
    while (tab_[i].key != kEmpty) i = (i + 1) & mask;
    tab_[i] = s;
  }
}

void NgramLookup::push(int t) {
  tok_.push_back(t);
  const int end = (int)tok_.size() - 1;
  uint64_t key;
  if (!key_at(end, key)) { prev_.push_back(-2); return; }
  Slot& s = insert(key);
  prev_.push_back(s.head);
  s.head = end;
}

void NgramLookup::truncate(int n) {
  n = std::max(0, n);
  for (int end = (int)tok_.size() - 1; end >= n; end--) {
    if (prev_[end] != -2) {
      uint64_t key;
      key_at(end, key);
      if (Slot* s = find(key)) s->head = prev_[end];  // pushes are undone in reverse order, so head == end here
    }
    tok_.pop_back();
    prev_.pop_back();
  }
}

LookupHit NgramLookup::propose(int* out, int k) const {
  LookupHit h;
  const int n = (int)tok_.size();
  uint64_t key;
  if (k <= 0 || !key_at(n - 1, key)) return h;
  const Slot* s = find(key);
  if (!s) return h;
  int best = -1, best_len = 0, cand = 0;
  for (int p = s->head; p >= 0 && cand < max_cand_; p = prev_[p]) {
    if (p >= n - 1) continue;  // the end of the sequence itself
    cand++;
    int len = kGram;
    while (len < kMaxMatch && p - len >= 0 && tok_[p - len] >= 0 && tok_[p - len] == tok_[n - 1 - len]) len++;
    if (len > best_len) { best_len = len; best = p; }  // ties keep the most recent place
  }
  if (best < 0) return h;
  int m = 0;
  for (int i = best + 1; i < n && m < k && tok_[i] >= 0; i++) out[m++] = tok_[i];
  if (m == 0) return h;
  h.n = m;
  h.match = best_len;
  h.src = best + 1;
  return h;
}

}  // namespace q27
