// Prompt lookup drafts (CPU): guess the next tokens by finding the end of the sequence (prompt and generated
// tokens) earlier in the same sequence and copying the tokens that followed it there. Coding agents copy a lot
// (code they read before, old_string in edits, paths, commands), and there the copy is often right.
// Method: Saxena, "Prompt Lookup Decoding" (2023); llama.cpp "ngram" drafts. Here every 3-gram of the sequence is
// indexed; a proposal looks at up to max_cand earlier places of the last 3-gram and takes the one whose match
// reaches furthest back.
#pragma once
#include <cstdint>
#include <vector>

namespace q27 {

struct LookupHit {
  int n = 0;      // tokens proposed (0 = no match)
  int match = 0;  // length of the matched end of the sequence (kGram .. kMaxMatch); 0 = no match
  int src = -1;   // position of the first proposed token
};

class NgramLookup {
 public:
  static constexpr int kGram = 3;
  static constexpr int kMaxMatch = 64;
  explicit NgramLookup(int max_cand = 16);
  void clear();
  int size() const { return (int)tok_.size(); }
  const std::vector<int>& tokens() const { return tok_; }
  // Append tokens. Negative ids (image rows) are kept but never indexed or proposed.
  void push(int t);
  void push(const int* t, int n) { for (int i = 0; i < n; i++) push(t[i]); }
  // Cut the sequence back to its first n tokens (exact undo of the pushes after n).
  void truncate(int n);
  // Up to k tokens that may follow the sequence (written to out).
  LookupHit propose(int* out, int k) const;

 private:
  struct Slot { uint64_t key; int head; };  // head = last position where the 3-gram ends, or -1
  std::vector<int> tok_;
  std::vector<int> prev_;  // per position: the previous position with the same 3-gram (-1 = none, -2 = not indexed)
  std::vector<Slot> tab_;  // open addressing, linear probing; keys are never removed (head becomes -1)
  size_t used_ = 0;
  int max_cand_;
  static constexpr uint64_t kEmpty = ~0ull;
  bool key_at(int end, uint64_t& key) const;  // 3-gram ending at position end
  Slot* find(uint64_t key);
  const Slot* find(uint64_t key) const;
  Slot& insert(uint64_t key);
  void grow();
};

}  // namespace q27
