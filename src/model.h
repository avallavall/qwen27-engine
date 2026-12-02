// Qwen3.8-27B (GGUF arch qwen35) weights on one or two GPUs (tensor parallel), and the
// single-token decode pass.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <array>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include "gguf.h"
#include "ops.h"
#include "qmat.h"
#include "sampling.h"

namespace q27 {

struct Hparams {
  int n_embd = 5120, n_ff = 17408, n_layer = 64, vocab = 248320;
  int n_head = 24, n_head_kv = 4, head_dim = 256;
  int ssm_k_heads = 16, ssm_v_heads = 48, ssm_dim = 128, conv_k = 4;
  int full_attn_interval = 4;
  int rope_dims = 64;
  float rope_base = 1e7f;
  float eps = 1e-6f;
  int ctx_train = 262144;
  bool is_attn(int il) const { return (il + 1) % full_attn_interval == 0; }
};

// Weights of one layer on one card (local slice for tensor parallel).
struct Layer {
  bool attn = false;
  float* attn_norm = nullptr;
  float* post_norm = nullptr;
  QMat ffn_gate, ffn_up, ffn_down;
  // Gated DeltaNet
  QMat qkv, gate, ssm_out;
  __nv_bfloat16* alpha = nullptr;  // [vh][5120]
  __nv_bfloat16* beta = nullptr;   // [vh][5120]
  float* ssm_a = nullptr;          // [vh]
  float* dt_bias = nullptr;        // [vh]
  float* conv_w = nullptr;         // [channels][4]
  float* ssm_norm = nullptr;       // [128]
  // full attention
  QMat wq, wk, wv, wo;
  float* q_norm = nullptr;  // [256]
  float* k_norm = nullptr;  // [256]
};

// Everything one card holds. With tp = 2, card r keeps GDN K heads [8r, 8r+8) and the 24 V heads that
// read them, attention KV heads [2r, 2r+2) with their 12 query heads, FFN rows [8704r, 8704r+8704),
// and vocab rows [124160r, 124160r+124160) of the output layer. Row-parallel matrices (ssm_out,
// attn_output, ffn_down) keep the matching column blocks.
//
// Pipeline split (layer split, Model::pp()): card r keeps whole layers [l0, l1) with all heads (tp = 1 slices). The first
// card reads the token embedding; the last card keeps the output layer, the MTP block, the draft head and does the
// sampling. Between cards only the residual stream (T x 5120 floats) moves, through mapped host memory.
//
// Hybrid split (stage0_tp = 2): the first pipeline stage is two cards in tensor parallel (each half of every layer of
// that stage, cross-card sums between the two), the next stage(s) one card each with whole layers.
struct Shard {
  int dev = 0, rank = 0;
  int l0 = 0, l1 = 0;                  // layers on this card: [l0, l1)
  bool first = true, last = true;      // pipeline stage flags (both true without a pipeline split)
  int stage = 0;                       // pipeline stage of this card
  int tp = 1, tp_rank = 0;             // tensor-parallel group of this card's stage: size, and this card's rank in it
  float* next_norm = nullptr;          // pipeline: attn_norm of layer l1 (the next card's first layer), for the last sum
  int kh = 16, vh = 48;    // GDN K / V heads
  int qh = 24, kvh = 4;    // attention q / kv heads
  int ff = 17408;
  int vocab0 = 0, vocab_n = 248320;
  int conv_channels() const { return 2 * kh * 128 + vh * 128; }
  std::vector<Layer> layers;
  float* output_norm = nullptr;
  QMat output;
  // MTP block (blk.64): attention + FFN split like a target attention layer; eh_proj whole on every card.
  Layer mtp;
  QMat eh_proj;
  float* enorm = nullptr;
  float* hnorm = nullptr;
  float* shared_head_norm = nullptr;
  // Draft vocabulary (optional): the output rows of a token subset (this card's part), used by the MTP draft passes
  // only. draft_ids [draft_n] (device) = token id of each row.
  QMat draft_out;
  int* draft_ids = nullptr;
  int draft_n = 0;
  // Token embedding rows (IQ2_S): this card's VRAM copy, or the mapped host table with Q27_EMBD_HOST=1.
  const uint8_t* embd = nullptr;
  size_t vram_bytes = 0;
  std::vector<void*> allocs;
};

class Model {
 public:
  // devices: the cards. pp_layers empty: tensor parallel over 1 or 2 cards. pp_layers = layers per pipeline stage (sum
  // 64): pipeline split. stage0_tp = 1: one card per stage (one entry per device). stage0_tp = 2 (hybrid): the first
  // stage is the first two devices in tensor parallel, then one card per stage (devices = stages + 1).
  // Without pp_layers the environment chooses (tools): Q27_SPLIT=layer|hybrid, Q27_PP_LAYERS=a,b,...
  Model(const std::string& path, const std::vector<int>& devices, const std::vector<int>& pp_layers = {}, int stage0_tp = 1);
  ~Model();
  const Hparams& hp() const { return hp_; }
  int tp() const { return tp_; }                     // largest tensor-parallel group: 1 or 2 (2 for the hybrid split)
  bool pp() const { return pp_; }                    // pipeline split over the cards (also the hybrid split)
  bool hybrid() const { return pp_ && tp_ == 2; }    // first stage = two cards in tensor parallel
  int n_cards() const { return (int)shards.size(); }
  int n_stages() const { return shards.empty() ? 0 : shards.back().stage + 1; }
  int stage_card(int stage) const;                   // index of the first card (tensor-parallel rank 0) of a stage
  // Layers per card for a pipeline split over n cards: even, with fewer on the last card (it also holds the output
  // layer, the MTP block and the draft head).
  static std::vector<int> default_pp_split(int n_layer, int n_cards);
  // Layer split that leaves room for the longest context: reads the tensor sizes from the GGUF and the free VRAM of
  // the cards now, and tries every split (and, when vision_card is null, every card for the image encoder, which
  // takes vision_bytes). reserve[r] = bytes kept free on card r besides weights, GDN states and KV cache.
  // Returns the layers per card; *ctx_out = the context it fits (estimate), *vision_card = the chosen card index.
  static std::vector<int> plan_pp_split(const std::string& path, const std::vector<int>& devices,
                                        const std::vector<size_t>& reserve, bool kv_q8, size_t vision_bytes,
                                        int* vision_card, int* ctx_out);
  GType tok_embd_type = GType::IQ2_S;
  // Draft vocabulary: the MTP drafts score only these tokens (the target still scores all of them, so the output
  // distribution does not change; drafts outside the subset are just never proposed). Call before a Decoder runs
  // (its graphs capture the choice). Empty = full vocabulary. Each card's part is padded to a multiple of 128 rows.
  void set_draft_vocab(std::vector<int> ids);
  // Reads int32 token ids from a file (bench\make_draft_vocab.py) and keeps the first n (0 = all).
  void set_draft_vocab_file(const std::string& path, int n = 0);

  Hparams hp_;
  std::unique_ptr<GGUF> g_;
  std::vector<Shard> shards;
  uint8_t* tok_embd = nullptr;  // raw embedding rows in pinned, mapped host memory (Q27_EMBD_HOST=1, or a large table)
  int64_t tok_embd_row_bytes = 0;

 private:
  int tp_ = 1;
  bool pp_ = false;
  void load_shard(Shard& sh, int tp);
  void load_mtp(Shard& sh, int tp);  // the MTP block, after all main layers (so the re-quantization has time)
  // Load-time replacements of GGUF tensors (the MTP layer re-quantized, Q27_MTP_TYPE); empty after the constructor.
  // mtp_job_ fills them on a CPU thread while the cards load the main layers; load_mtp waits for it.
  std::map<std::string, GTensor> over_;
  std::vector<std::vector<uint8_t>> over_bufs_;
  std::future<void> mtp_job_;
};

// Decode state for up to kMaxSeq sequences ("slots"): per slot, KV caches and GDN states on each card; shared scratch
// and CUDA graphs per card. The single-sequence calls (prefill, feed, start, spec_step, the prompt-cache copies) work
// on the slot chosen with select(); spec_step_batch() runs one speculative step for several slots in one pass, so the
// weights are read once for all of them.
class Decoder {
 public:
  static constexpr int kMaxT = 4;
  static constexpr int kDrafts = 3;
  static constexpr int kMaxSeq = kMaxSeqs;          // slots decoded in one pass (ops.h)
  static constexpr int kMaxRows = kMaxT * kMaxSeq;  // rows of one pass
  // kv_q8: KV cache in q8_0 instead of f16 (option, changes numerics slightly). One slot of n_ctx rows.
  Decoder(const Model& m, int n_ctx, bool kv_q8 = false);
  // One slot per entry of slot_ctx (cache rows of each slot), at most kMaxSeq.
  Decoder(const Model& m, const std::vector<int>& slot_ctx, bool kv_q8 = false);
  ~Decoder();
  int n_slots() const { return (int)hs_.size(); }
  // The slot the single-sequence calls work on (default 0).
  void select(int slot);
  int slot() const { return cur_; }
  void reset();  // the current slot: empty sequence

  // ---- plain passes (no MTP), used by the logit test
  // Run T (1 or 4) tokens at positions pos .. pos+T-1 (pos = number of tokens already in the state).
  void step(const int* tokens, int T, int pos);
  void step(int token, int pos) { step(&token, 1, pos); }
  // Test hook: one target pass for B distinct slots, T (1 or 4) given tokens each: slot slots[b] reads
  // tokens[b*T .. b*T+T) at positions pos[b] ..; then logits_to_host(out, b*T + t) is row t of slot b. No MTP pass.
  void step_batch(const int* slots, int B, const int* tokens, int T, const int* pos);
  // Copy the logits of token t of the last pass (all vocab slices) to host memory.
  void logits_to_host(float* out, int t = 0);
  bool use_graph = true;

  // ---- sequence API (speculative generation with the MTP head)
  // Read n tokens at positions position() .. position()+n-1 into the target and MTP caches. The last
  // passes have one token, so afterwards the logits of the last token are in row 0.
  void feed(const int* tokens, int n);
  // Sample the token after the fed ones (it goes to position(), not yet in the caches). Returns that token.
  // rng_start: first value of the random-number counter (a new value per request gives new random draws
  // without recapturing the graphs, which have the seed baked in).
  int start(const SampleParams& sp, int rng_start = 0);
  // reset + prefill(prompt) + start.
  int begin(const std::vector<int>& prompt, const SampleParams& sp);
  // One speculative step (3 drafts, verify 4, accept, MTP catch-up). Writes the emitted tokens (1..4) to out and
  // returns how many. The last emitted token is pending (not in the caches yet).
  // look = null: the MTP head drafts. look = 3 token ids (prompt lookup, see lookup.h): those are the drafts, with a
  // one-hot draft distribution, and the MTP draft passes are skipped. Both keep the target distribution exactly
  // (the drafts depend only on earlier tokens).
  int spec_step(int* out, const int* look = nullptr);
  // One speculative step for B distinct slots (each started and with room for 2 * kMaxT more rows) in one pass:
  // out[b][0 .. n[b]) = the tokens emitted for slots[b]. Same per-slot rules as spec_step (MTP drafts).
  void spec_step_batch(const int* slots, int B, int (*out)[kMaxT], int* n);
  // Debug (draft statistics): for the drafts of the last step, the top-1 probability of each draft row and the
  // draft probability of the drawn token (card 0's copy).
  void draft_info(float* top1, float* pdraw);
  int n_ctx() const { return S().n_ctx; }
  int n_ctx(int slot) const { return hs_[slot].n_ctx; }
  int position(int slot) const { return hs_[slot].pos; }
  // KV cache bytes per token on a card (its attention layers + the MTP layer on the last card, K and V); without an
  // argument the largest over the cards (the size of the per-card host buffers).
  static size_t kv_bytes_per_token(const Model& m, bool kv_q8 = false);
  static size_t kv_bytes_per_token_card(const Model& m, int card, bool kv_q8);
  // Device memory the decoder takes on card `card` apart from the KV caches (estimate, bytes).
  static size_t fixed_bytes(const Model& m, int card = 0);
  // Largest context (multiple of 256, at most the trained context) that leaves reserve[r] bytes free
  // on card r. Reads the free memory now.
  static int fit_ctx(const Model& m, const std::vector<size_t>& reserve, bool kv_q8 = false);
  // Contexts of n_slots slots in the free memory (same reserve): slots 1.. get sub_ctx rows each (less if the memory is
  // short: then all slots get an equal share), slot 0 the rest. Multiples of 256, at most the trained context.
  // main_ctx > 0: slot 0 gets main_ctx (or all that fits, if less) and the other slots share the rest equally
  static std::vector<int> fit_slots(const Model& m, const std::vector<size_t>& reserve, bool kv_q8, int n_slots, int sub_ctx,
                                    int main_ctx = 0);
  bool kv_q8() const { return kv_q8_; }
  // KV cache type from the environment: q8_0 by default (user decision 2026-10-06), Q27_KV=f16 selects f16.
  static bool kv_q8_from_env();
  int position() const;  // tokens in the target caches

  // ---- batched prompt reading (prefill.cu kernels, int8 tensor-core GEMMs)
  // Same contract as feed(): read n tokens at position() .. in passes of up to max_batch() tokens (the last
  // token's logits end in row 0). Short inputs (< kPrefillMin tokens) go through feed().
  // Image rows: a token id < 0 selects row (-id - 1) of the image embeddings set with set_image. rope3 (host,
  // [n][3], may be null): IMRoPE positions (t, h, w) of every row; null means position = cache row - rope_delta().
  void prefill(const int* tokens, int n, const int* rope3 = nullptr);
  // Image embeddings (f32 [rows][n_embd], device memory of card src_dev) for the next prefill calls.
  void set_image(const float* src, int rows, int src_dev);
  // Cache rows minus RoPE positions for text rows (an image of nx * ny rows advances the position by max(nx, ny)).
  // Decode passes and prefill rows without rope3 use position = cache row - delta.
  void set_rope_delta(int delta);
  int rope_delta() const { return S().rope_delta; }
  static constexpr int kPrefillMin = 16;
  int max_batch() const { return pmb_; }
  // Tokens the server passes to one prefill() call between cancel checks: 2048, or 8 batches with the layer split
  // (its prompt reading is pipelined over the batches of one call).
  int prefill_chunk() const { return m_.pp() && r_.size() > 1 ? 8 * pmb_ : 2048; }
  // Test hook: read M tokens (M <= max_batch) as one prefill pass and keep the logits of every row.
  // Then prefill_logits_to_host(out, t) copies the logits of row t.
  void prefill_logits(const int* tokens, int M);
  void prefill_logits_to_host(float* out, int t);

  // ---- prompt cache support (server)
  // The recurrent part of the sequence state (GDN conv and SSM states of the current plane, and the MTP input
  // hidden) cannot be cut back, so the server keeps copies of it (checkpoints) in host memory. KV rows below a
  // position stay valid when the sequence is cut back to it.
  size_t state_bytes() const;  // per card
  int n_cards() const { return (int)r_.size(); }
  // Start a copy of the state at position() into host[card] (pinned, state_bytes() each): a device copy into a
  // staging buffer on the compute stream, then a device-to-host copy on a side stream. Passes may run meanwhile.
  // state_wait() waits for the copy.
  void state_save(const std::vector<uint8_t*>& host);
  void state_wait();
  // Set position() = pos and load the state saved at pos. The KV rows below pos must hold the same tokens.
  void state_load(const std::vector<uint8_t*>& host, int pos);
  // After spec_step() returned n tokens: keep only the first k (1 <= k <= n); token k becomes the pending one.
  // Uses the per-token GDN snapshots of the last verify pass, so call it before any other pass.
  void keep_from_last_step(int k);
  // KV rows [p0, p1) of all attention layers and the MTP layer to / from host memory. Per card
  // kv_bytes_per_token(m, kv_q8()) * (p1 - p0) bytes. Synchronous.
  void kv_to_host(const std::vector<uint8_t*>& host, int p0, int p1);
  void kv_from_host(const std::vector<const uint8_t*>& host, int p0, int p1);

 private:
  // Device state of the speculative loop (one copy per card; both cards keep it identical).
  struct DState {
    int P;          // position of s (first token of the next verify)
    int s;          // last emitted token, not yet in the target caches
    int d[kDrafts]; // drafts
    int n_emit;     // tokens emitted by the last step
    int emit[4];
    int counter;    // RNG counter
  };
  enum Kind { kT1 = 0, kT4, kM1, kM4, kFirst, kStep, kLook, kKinds };
  // KV caches and GDN states of one slot on one card.
  struct SlotMem {
    std::vector<void*> kc, vc;            // per attention layer, see kv_cache_bytes (ops.h)
    void *mkc = nullptr, *mvc = nullptr;  // MTP KV cache (last card)
    std::vector<float*> conv_st, ssm_st;  // per GDN layer, 4 planes each
  };
  struct Rank {
    const Shard* sh = nullptr;
    cudaStream_t s = nullptr;
    std::vector<void*> allocs;
    std::vector<SlotMem> sm;              // per slot
    // The current slot's caches and states (select()): used by prefill and the prompt-cache copies.
    std::vector<void*> kc, vc;
    void *mkc = nullptr, *mvc = nullptr;
    std::vector<float*> conv_st, ssm_st;
    float *x, *h, *m_out, *qkv, *z, *ab, *g, *beta, *conv, *o, *y, *qg, *k, *v, *qn, *fg, *fu, *act, *logits;
    float *hfin, *hrows, *mtp_h, *pend_h, *cat;
    float* ef;         // q8 wire error feedback [kMaxRows][n_embd]
    unsigned long long* tprof = nullptr;  // Q27_SUMPROF=1: sum phase times per exchange index (ArArgs::tprof)
    int8_t* xq;
    float* xd;
    int* dtok;         // device: tokens [kMaxRows] (row b * T + t)
    int* dpos;         // device: position of the first token of each batch sequence [kMaxSeq]
    int* dplane;       // device: GDN state plane to read (current slot: plane_s + slot)
    int* ddelta;       // device: rope delta (cache row - position) (current slot: delta_s + slot)
    int* hin;          // pinned host staging: tokens [kMaxRows], then positions [kMaxSeq]
    int* hlook;        // pinned host staging: lookup drafts [kDrafts] (spec_step with look)
    int* dlook;        // device copy of hlook
    int* dstep;        // device: exchanges counter (one per graph)
    DState* st;        // device: speculative state of the current slot (st_s + slot)
    CandRow* pc;       // device: target candidates [kMaxRows]
    CandRow* qc;       // device: draft candidates [kMaxSeq][kDrafts]
    // per-slot device state and tables (index = slot)
    int* plane_s;      // [kMaxSeq] GDN input plane
    int* delta_s;      // [kMaxSeq] RoPE delta
    int* nctx_s;       // [kMaxSeq] cache rows
    DState* st_s;      // [kMaxSeq] speculative state
    float* pend_s;     // [kMaxSeq][n_embd] MTP input hidden of the pending token
    SampleParams* sp_s;  // [kMaxSeq] sampling parameters
    void** tkc;        // [attention layers][kMaxSeq] K caches; tvc likewise
    void** tvc;
    void** tmkc;       // [kMaxSeq] MTP K caches; tmvc likewise
    void** tmvc;
    void** tconv;      // [GDN layers][kMaxSeq] conv planes; tssm likewise
    void** tssm;
    int* bslot;        // device [kMaxSeq]: slot of each batch sequence of the pass
    int* hb;           // pinned staging of bslot (each graph copies it first)
    cudaGraphExec_t graph[kKinds][kMaxSeq] = {};
    cudaStream_t s2 = nullptr;                       // second branch for independent GEMVs (Q27_BRANCH)
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    int prof_a[kKinds] = {}, prof_b[kKinds] = {};  // time-stamp slots of each captured graph (Q27_PROF, B = 1)
  };
  // Host view of a slot.
  struct SlotHost {
    int n_ctx = 0;
    int pos = 0;           // tokens in the target caches
    int last_n = 0;        // tokens emitted by the last start / spec_step (0 after other passes)
    int rope_delta = 0;
    int row0 = 0;          // first row of this slot in its last verify pass (keep_from_last_step)
    bool pp_stale = false; // pipeline split: only the last card knows the accepted GDN plane
  };
  std::vector<SlotHost> hs_;
  int cur_ = 0;
  SlotHost& S() { return hs_[cur_]; }
  const SlotHost& S() const { return hs_[cur_]; }
  SeqTab tab_attn(const Rank& R, int ia) const;
  SeqTab tab_mtp(const Rank& R) const;
  SeqTab tab_gdn(const Rank& R, int ig, bool ssm) const;
  void init(const std::vector<int>& slot_ctx);
  // Prefill buffers per card, for up to pmb_ tokens.
  struct PRank {
    int* tok = nullptr;    // device [pmb]
    int* htok = nullptr;   // pinned staging [pmb + 1] (tokens, then the position)
    float *x, *h, *hfin, *m_out, *hrows, *qkv, *z, *ab, *g, *beta, *conv, *o, *fg, *fu, *qg, *k, *v, *qn, *cat;
    int8_t* xq;
    float *xd, *xs;
    float* plog = nullptr;  // [pmb][vocab_n] logits of every row (test hook only)
    int token = 0;          // exchange counter (advances the same way on both cards)
    // overlapped exchanges (prefill_batch_ov)
    cudaStream_t sx = nullptr;          // copy-engine stream
    cudaEvent_t ev_part[2] = {}, ev_recv[2] = {};
    __nv_bfloat16 *sendbuf = nullptr, *recvbuf = nullptr;  // [pmb][5120] (q8 wire: rows of 5440 bytes)
    float* ef = nullptr;                // [pmb][5120] q8 wire error feedback
    int* dpos2 = nullptr;               // device: positions of the two halves
    int* dplane2 = nullptr;             // device: GDN plane half B reads
    int* rope = nullptr;                // device [pmb][3]: IMRoPE positions of the batch rows (when rope_on_)
    int* hrope = nullptr;               // pinned staging [pmb][3]
    int tok2[2] = {0, 0};               // exchange counters per half
  };
  // One half of a prefill batch: rows r0 .. r0+Mh-1, its positions and GDN plane, its q8_1 input buffers.
  struct PfHalf {
    int half = 0, r0 = 0, Mh = 0;
    int* dpos = nullptr;
    int* dplane = nullptr;
    int8_t* xq = nullptr;
    float *xd = nullptr, *xs = nullptr;
  };
  const Model& m_;
  bool kv_q8_ = false;
  std::vector<Rank> r_;
  bool warm_ = false;
  SampleParams sp_;                   // unused by the graphs (per-slot parameters live in sp_s)
  // shared host memory for the cross-card exchanges
  __nv_bfloat16* ar_data_ = nullptr;  // [2 slots][2 ranks][kArMax]
  int* ar_flags_ = nullptr;           // [2 slots][2 ranks][kMaxRows rows * 32]
  int* ar_err_ = nullptr;
  CandMailbox mb_{};
  int* emit_host_ = nullptr;          // pinned, mapped: per batch sequence [8]: n_emit, emit[4] (written by the emitter card)
  static constexpr int kArMax = kMaxRows * 5120;
  // Exchanges per graph: 128 target sums + catch-up (2) + first/step sampling and drafts.
  static constexpr int kNex = 160;

  std::vector<PRank> pr_;
  int pmb_ = 2048;  // prompt batch (Q27_PREFILL_BATCH); 2048: +18% prompt t/s against 512, +546 MB per card
  const int* batch_rope_ = nullptr;  // host rope3 rows of the current prefill batch (or null)
  std::vector<float*> img_;          // per card: image embeddings [img_cap_][n_embd]
  int img_cap_ = 0;
  void upload_rope(int ri, int M);   // batch_rope_ -> PRank.rope
  const int* rope_dev(int ri, int r0) const;
  std::vector<float*> stage_;       // per card: VRAM staging buffer for state_save (state_bytes)
  std::vector<const uint8_t*> stage_of_;  // per card: host buffer of the last state_save (its data is still in stage_)
  std::vector<cudaStream_t> ss_;    // per card: side stream of state_save
  std::vector<cudaEvent_t> ev_staged_, ev_saved_;
  void kv_copy(int ri, uint8_t* host, int p0, int p1, bool to_host);
  __nv_bfloat16* pex_data_ = nullptr;  // [2 slots][2 ranks][pmb][5120]
  int* pex_flags_ = nullptr;           // [2 slots][2 ranks][pmb][32]
  __nv_bfloat16* pex2_data_ = nullptr;  // [2 halves][2 slots][2 ranks][pmb/2][5120]
  int* pex2_flags_ = nullptr;           // [2 halves][2 slots][2 ranks][32]
  std::vector<int> gdn_idx_, attn_idx_; // layer -> GDN state index / KV cache index
  // ---- pipeline split (Model::pp())
  // Decode: channel c < n_cards-1 carries the residual stream of card c to card c+1 (B*T x n_embd floats, then the
  // positions and GDN planes of the batch sequences); channel n_cards-1 carries the verify inputs from the last card to
  // card 0 (4 tokens, position and plane per batch sequence). Mapped host memory; a flag per channel holds the step
  // counter of the message (dstep + 1).
  float* pp_data_ = nullptr;          // [n_cards][kPpSlot]
  int* pp_flags_ = nullptr;           // [n_cards][32]
  int* pp_err_ = nullptr;
  static constexpr int kPpSlot = kMaxRows * 5120 + 64;
  void pp_send(int ri, int T, int B);  // card ri -> ri+1: x (B*T rows), dpos[B], planes of the batch slots
  void pp_recv(int ri, int T, int B);  // card ri <- ri-1
  void pp_send_in(int ri, int B);      // last card -> card 0: dtok[4B], dpos[B], planes
  void pp_recv_in(int ri, int B);
  void pp_sync_planes();               // the current slot's plane from the last card to the others (if stale)
  // Prompt reading: card by card; the residual stream of the batch moves through a pinned host buffer.
  float* pp_xfer_ = nullptr;          // [pmb][n_embd]
  std::vector<cudaEvent_t> ev_pp_;    // per card: its rows are in pp_xfer_
  void prefill_batch_pp(const int* tokens, int M, bool last, bool all_logits, bool exchange);
  // Pipelined prompt reading (one host thread per card): card c reads batch b+1 while card c+1 reads batch b. Each
  // boundary c -> c+1 has two pinned buffers (batch parity); ev_sent_[c][k] (card c) marks the rows written,
  // ev_recvd_[c][k] (card c+1) marks them read.
  std::vector<std::array<float*, 2>> pp_xf_;
  std::vector<std::array<cudaEvent_t, 2>> ev_sent_, ev_recvd_;
  int* pp_stage_ = nullptr;           // pinned: the call's tokens, batch positions and IMRoPE rows
  size_t pp_stage_n_ = 0;
  void prefill_pp(const int* tokens, int n, const int* rope3);
  void prefill_alloc();
  void pf2_alloc();
  void pf2_part(int ri, int p, const PfHalf& hv);
  void pf2_send(int ri, const PfHalf& hv, int p);
  void pf2_norm(int ri, int p, const PfHalf& hv);
  void prefill_batch_ov(const int* tokens, int M, bool last, bool all_logits);
  void prefill_batch(const int* tokens, int M, bool last, bool all_logits, bool exchange);
  void pf_layer(int ri, int il, int M, int& ig, int& ia, bool exchange);
  void pf_mtp(int ri, int M, bool exchange);
  void pf_sum(int ri, int M, bool exchange, const float* w, float* h);

  template <class T> T* alloc(Rank& r, size_t n);
  void warmup();
  void reset_slot(int slot);
  // Launch graph (k, B) on every card (capture on first use) and wait; the batch slots are in each Rank's hb.
  void run(Kind k, int B = 1);
  void enqueue(int ri, Kind k, int B, bool with_sums);
  // Passes over B batch sequences of T rows each (rows b * T + t).
  void forward(int ri, int T, int B, bool snaps, bool set_plane, int& ix, bool with_sums);
  void mtp_forward(int ri, int T, int B, bool logits, int& ix, bool with_sums);
  // Layer parts. Each starts from the q8_1 input (xq, xd) of its normed input and ends with the sum of its
  // output into x and the next RMSNorm (weight next_w, f32 copy to next_h if not null, q8_1 to xq, xd).
  void attn_layer(int ri, const Layer& L, const SeqTab& tb, int T, int B, int& ix, bool with_sums);
  // next: the GEMV that follows the sum; its weights are prefetched into L2 during the cross-card wait.
  void ffn(int ri, const Layer& L, int rows, int& ix, bool with_sums, const float* next_w, float* next_h, const QMat* next);
  void sum_norm(int ri, const float* partial, int rows, int& ix, bool with_sums, const float* w, float* h, const QMat* next);
  // rows_per_seq: rows of each batch sequence (their sampling parameters); row r goes to out[r * out_stride].
  void candidates(int ri, const float* logits, int rows, int rows_per_seq, bool draft, CandRow* out, int out_stride, int& ix,
                  bool with_sums);
  void upload_inputs(Rank& R);
  std::string ph_;                    // label prefix of the time stamps (Q27_PROF)
  bool ef_first_ = true;              // the next decode sum is the first of its pass (q8 wire error feedback)
  void mk(int ri, const char* what);  // time stamp (Q27_PROF=1 only)
  // Parallel branch: fork() makes s2 wait for the work queued on s so far; join() makes s wait for s2. Without
  // Q27_BRANCH (default on) both return the main stream and do nothing.
  cudaStream_t fork(int ri);
  void join(int ri);
};

}  // namespace q27
