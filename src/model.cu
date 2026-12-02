#include "model.h"

#include <thread>
#include <cuda.h>

#include <array>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <numeric>

#include "accept.cuh"
#include "common.cuh"
#include "ops.h"
#include "prefill.h"
#include "prof.h"
#include "requant.h"
#include "sampling.h"

namespace q27 {

namespace {

std::vector<int> range(int a, int n) { std::vector<int> v(n); std::iota(v.begin(), v.end(), a); return v; }
void append(std::vector<int>& v, const std::vector<int>& w) { v.insert(v.end(), w.begin(), w.end()); }

struct Loader {
  const GGUF& g;
  Shard& sh;
  const std::map<std::string, GTensor>* over = nullptr;  // replacement tensors by name
  void* scratch = nullptr;
  size_t scratch_bytes = 0;
  cudaStream_t s = nullptr;

  void* dev_copy(const void* src, size_t bytes) {
    void* d; CK(cudaMalloc(&d, bytes));
    CK(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
    sh.allocs.push_back(d);
    sh.vram_bytes += bytes;
    return d;
  }
  // F32 vector or matrix rows: rows = list of row indices (each row of `cols` floats); empty = all.
  float* f32(const std::string& name, size_t cols, const std::vector<int>& rows = {}) {
    const GTensor& t = g.tensor(name);
    if (t.type != GType::F32) throw std::runtime_error(name + ": expected F32");
    const float* src = (const float*)t.data;
    const size_t total = (size_t)(t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
    if (rows.empty()) return (float*)dev_copy(src, total * 4);
    std::vector<float> h(rows.size() * cols);
    for (size_t r = 0; r < rows.size(); r++) memcpy(&h[r * cols], src + (size_t)rows[r] * cols, cols * 4);
    return (float*)dev_copy(h.data(), h.size() * 4);
  }
  __nv_bfloat16* bf16_rows(const std::string& name, const std::vector<int>& rows) {
    const GTensor& t = g.tensor(name);
    if (t.type != GType::BF16) throw std::runtime_error(name + ": expected BF16");
    const size_t cols = (size_t)t.ne[0];
    std::vector<uint16_t> h(rows.size() * cols);
    for (size_t r = 0; r < rows.size(); r++) memcpy(&h[r * cols], (const uint16_t*)t.data + (size_t)rows[r] * cols, cols * 2);
    return (__nv_bfloat16*)dev_copy(h.data(), h.size() * 2);
  }
  QMat q(const std::string& name, const std::vector<int>& rows = {}, const std::vector<int>& blocks = {}) {
    const auto it = over ? over->find(name) : std::map<std::string, GTensor>::const_iterator{};
    const GTensor& t = over && it != over->end() ? it->second : g.tensor(name);
    QMat m = qmat_upload_shard(t, rows.empty() ? range(0, (int)t.ne[1]) : rows, blocks, scratch, scratch_bytes, s);
    sh.vram_bytes += m.bytes;
    return m;
  }
};

}  // namespace

std::vector<int> Model::default_pp_split(int n_layer, int n_cards) {
  std::vector<int> v(n_cards, n_layer / n_cards);
  int rest = n_layer - n_layer / n_cards * n_cards;
  for (int r = 0; r < n_cards - 1 && rest > 0; r++, rest--) v[r]++;  // the remainder goes to the first cards
  v.back() += rest;
  // the last card also holds the output layer, the MTP block and the draft head (about 4 layers of weights in Q8_0):
  // move layers from it to the other cards while that evens out the weights
  for (int k = 0; k < 2 && n_cards > 1; k++) { v.back()--; v[k % (n_cards - 1)]++; }
  return v;
}

std::vector<int> Model::plan_pp_split(const std::string& path, const std::vector<int>& devices,
                                      const std::vector<size_t>& reserve, bool kv_q8, size_t vision_bytes,
                                      int* vision_card, int* ctx_out) {
  const Hparams hp;
  const int nc = (int)devices.size(), NL = hp.n_layer;
  GGUF g(path);
  std::vector<double> lb(NL, 0.0);  // weight bytes per layer
  double out_b = 0, mtp_b = 0, embd_b = 0, out_row = 0;
  for (const auto& t : g.tensors()) {
    if (t.name.rfind("blk.", 0) == 0) {
      const int il = atoi(t.name.c_str() + 4);
      if (il < NL) lb[il] += (double)t.nbytes;
      else mtp_b += (double)t.nbytes * (qmat_supported(t.type) ? 0.7 : 1.0);  // re-quantized to Q4_K (at most 0.69x)
    } else if (t.name == "output.weight") {
      out_b = (double)t.nbytes;
      out_row = (double)t.row_bytes();
    } else if (t.name == "token_embd.weight") {
      embd_b = (double)t.nbytes;
    }
  }
  const char* eh = getenv("Q27_EMBD_HOST");
  const bool embd_vram = eh ? eh[0] != '1' : embd_b <= (double)((uint64_t)600 << 20);
  const double last_extra = out_b + mtp_b + 32768.0 * out_row + 256.0 * 4 * 2 * 5120;  // + draft head, norms
  const double state_b = 4.0 * ((2.0 * hp.ssm_k_heads * hp.ssm_dim + hp.ssm_v_heads * hp.ssm_dim) * (hp.conv_k - 1) +
                                 (double)hp.ssm_v_heads * hp.ssm_dim * hp.ssm_dim) * 4.0;
  const double kv_b = 2.0 * (double)kv_cache_bytes(hp.n_head_kv, 1, kv_q8);  // K and V of one layer, per token
  std::vector<double> freeb(nc);
  for (int r = 0; r < nc; r++) {
    CK(cudaSetDevice(devices[r]));
    size_t f, tot;
    CK(cudaMemGetInfo(&f, &tot));
    freeb[r] = (double)f - (r < (int)reserve.size() ? (double)reserve[r] : 0.0) - (double)(96 << 20);
  }
  // prefix sums over the layers
  std::vector<double> wsum(NL + 1, 0), ssum(NL + 1, 0), asum(NL + 1, 0);
  for (int il = 0; il < NL; il++) {
    wsum[il + 1] = wsum[il] + lb[il];
    ssum[il + 1] = ssum[il] + (hp.is_attn(il) ? 0.0 : state_b);
    asum[il + 1] = asum[il] + (hp.is_attn(il) ? 1.0 : 0.0);
  }
  // tokens of KV cache that card r fits with layers [a, b)
  auto cap = [&](int r, int a, int b, int vis) {
    const bool first = r == 0, last = r == nc - 1;
    double left = freeb[r] - (wsum[b] - wsum[a]) - (ssum[b] - ssum[a]) - (last ? last_extra : 0.0) -
                  ((first || last) && embd_vram ? embd_b : 0.0) - (r == vis ? (double)vision_bytes : 0.0);
    const double per = kv_b * ((asum[b] - asum[a]) + (last ? 1.0 : 0.0));
    if (left < 0) return -1.0;
    return per > 0 ? left / per : 1e12;
  };
  std::vector<int> best;
  double best_min = -2;
  int best_vis = vision_card && *vision_card >= 0 ? *vision_card : nc - 1;
  const int v0 = vision_card && *vision_card >= 0 ? *vision_card : (vision_bytes ? 0 : -1);
  const int v1 = vision_card && *vision_card >= 0 ? *vision_card : (vision_bytes ? nc - 1 : -1);
  for (int vis = v0; vis <= v1; vis++) {
    // recursive search over contiguous splits (nc is small)
    std::vector<int> cur(nc);
    std::function<void(int, int, double)> rec = [&](int r, int a, double mn) {
      if (r == nc - 1) {
        if (NL - a < 1) return;
        cur[r] = NL - a;
        const double m = std::min(mn, cap(r, a, NL, vis));
        if (m > best_min) { best_min = m; best = cur; best_vis = vis; }
        return;
      }
      for (int n = 1; a + n <= NL - (nc - 1 - r); n++) {
        cur[r] = n;
        const double c = cap(r, a, a + n, vis);
        if (c <= best_min) continue;  // cannot beat the best
        rec(r + 1, a + n, std::min(mn, c));
      }
    };
    rec(0, 0, 1e18);
  }
  if (best.empty()) best = default_pp_split(NL, nc);
  if (vision_card) *vision_card = best_vis;
  if (ctx_out) *ctx_out = (int)std::max(0.0, std::min((double)hp.ctx_train, best_min));
  return best;
}

int Model::stage_card(int stage) const {
  for (int r = 0; r < n_cards(); r++)
    if (shards[r].stage == stage) return r;
  throw std::runtime_error("no card for pipeline stage " + std::to_string(stage));
}

// Hybrid split default: the two tensor-parallel cards take about two thirds of the layers (each card then reads half
// of them, about as much as the last card reads with its layers, the output layer and the MTP block).
static std::vector<int> default_hybrid_split(int n_layer, int n_stages) {
  if (n_stages == 2) return {42, n_layer - 42};
  std::vector<int> v = Model::default_pp_split(n_layer, n_stages + 1);  // stage 0 counts double
  v[0] += v[1];
  v.erase(v.begin() + 1);
  return v;
}

Model::Model(const std::string& path, const std::vector<int>& devices, const std::vector<int>& pp_layers_in, int stage0_tp) {
  if (devices.empty()) throw std::runtime_error("no devices");
  // Without an explicit split (tools): Q27_SPLIT=layer, or more than 2 cards, selects the pipeline split with
  // Q27_PP_LAYERS=a,b,... layers per stage (default: default_pp_split); Q27_SPLIT=hybrid the hybrid split.
  std::vector<int> pp_layers = pp_layers_in;
  if (pp_layers.empty()) {
    const char* e = getenv("Q27_SPLIT");
    const bool hyb = e && strcmp(e, "hybrid") == 0;
    if (hyb) stage0_tp = 2;
    if ((e && strcmp(e, "layer") == 0) || hyb || devices.size() > 2) {
      if (const char* l = getenv("Q27_PP_LAYERS")) {
        for (const char* p = l; *p;) { pp_layers.push_back(atoi(p)); while (*p && *p != ',') p++; if (*p) p++; }
      } else if (stage0_tp == 2) {
        pp_layers = default_hybrid_split(hp_.n_layer, (int)devices.size() - 1);
      } else {
        pp_layers = default_pp_split(hp_.n_layer, (int)devices.size());
      }
    }
  }
  pp_ = !pp_layers.empty();
  if (stage0_tp != 1 && stage0_tp != 2) throw std::runtime_error("hybrid split: the first stage has 1 or 2 cards");
  if (stage0_tp == 2 && (!pp_ || devices.size() < 3)) throw std::runtime_error("hybrid split: 3 or more cards and layer counts");
  if (pp_ && pp_layers.size() + (stage0_tp - 1) != devices.size())
    throw std::runtime_error("pipeline split: one layer count per stage (the hybrid split's first stage has 2 cards)");
  if (!pp_ && devices.size() > 2) throw std::runtime_error("tensor parallel: 1 or 2 devices (more cards need the pipeline split)");
  tp_ = pp_ ? stage0_tp : (int)devices.size();
  g_ = std::make_unique<GGUF>(path);
  const GGUF& g = *g_;
  if (g.get_str("general.architecture") != "qwen35") throw std::runtime_error("not a qwen35 model");
  auto expect = [&](const char* key, int64_t want) {
    const int64_t v = g.get_int(key);
    if (v != want) throw std::runtime_error(std::string(key) + " = " + std::to_string(v) + ", expected " + std::to_string(want));
  };
  expect("qwen35.block_count", 65);
  expect("qwen35.embedding_length", hp_.n_embd);
  expect("qwen35.feed_forward_length", hp_.n_ff);
  expect("qwen35.attention.head_count", hp_.n_head);
  expect("qwen35.attention.head_count_kv", hp_.n_head_kv);
  expect("qwen35.attention.key_length", hp_.head_dim);
  expect("qwen35.attention.value_length", hp_.head_dim);
  expect("qwen35.ssm.group_count", hp_.ssm_k_heads);
  expect("qwen35.ssm.time_step_rank", hp_.ssm_v_heads);
  expect("qwen35.ssm.state_size", hp_.ssm_dim);
  expect("qwen35.ssm.conv_kernel", hp_.conv_k);
  expect("qwen35.ssm.inner_size", hp_.ssm_v_heads * hp_.ssm_dim);
  expect("qwen35.full_attention_interval", hp_.full_attn_interval);
  expect("qwen35.rope.dimension_count", hp_.rope_dims);
  hp_.rope_base = (float)g.get_float("qwen35.rope.freq_base");
  hp_.eps = (float)g.get_float("qwen35.attention.layer_norm_rms_epsilon");
  hp_.ctx_train = (int)g.get_int("qwen35.context_length");

  // Embedding table (IQ2_S 407 MB, or Q6_K / Q8_0 / BF16): a copy in each card's VRAM that reads it (load_shard).
  // Q27_EMBD_HOST=1, and by default a table over 600 MB: one copy in pinned host memory, mapped into the cards (each
  // row read crosses PCIe: 4 rows per decode pass, a batch of rows per prompt pass). Q27_EMBD_HOST=0 forces VRAM.
  const GTensor& te = g.tensor("token_embd.weight");
  tok_embd_type = te.type;
  if (te.type != GType::IQ2_S && te.type != GType::Q6_K && te.type != GType::Q8_0 && te.type != GType::BF16)
    throw std::runtime_error(std::string("token_embd: type ") + gtype_name(te.type) + " not supported (IQ2_S, Q6_K, Q8_0, BF16)");
  tok_embd_row_bytes = te.row_bytes();
  const char* eh = getenv("Q27_EMBD_HOST");
  if (eh ? eh[0] == '1' : te.nbytes > ((uint64_t)600 << 20)) {
    CK(cudaHostAlloc(&tok_embd, te.nbytes, cudaHostAllocMapped | cudaHostAllocPortable));
    memcpy(tok_embd, te.data, te.nbytes);
  }

  // MTP layer (blk.64, Q6_K in the file) in a smaller type, Q4_K by default (Q27_MTP_TYPE=q4_k|iq4_xs|q6_k; q6_k = as
  // in the file). Only the drafts read it, so this changes which tokens get proposed, never the output distribution.
  // It runs on a CPU thread while the cards load the main layers.
  {
    const char* e = getenv("Q27_MTP_TYPE");
    const GType to = parse_gtype(e ? e : "q4_k");
    if (to == GType::Q4_K || to == GType::IQ4_XS) mtp_job_ = std::async(std::launch::async, [this, to] {
      const GGUF& g = *g_;
      const auto t0 = std::chrono::steady_clock::now();
      for (const char* n : {"ffn_gate", "ffn_up", "ffn_down", "attn_q", "attn_k", "attn_v", "attn_output", "nextn.eh_proj"}) {
        const GTensor& t = g.tensor(std::string("blk.64.") + n + ".weight");
        over_bufs_.push_back(requant(t, to, std::max(1, (int)std::thread::hardware_concurrency() / 2)));  // half: leaves CPU to the loader
        GTensor r = t;
        r.type = to;
        r.data = over_bufs_.back().data();
        r.nbytes = over_bufs_.back().size();
        over_[t.name] = r;
      }
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      fprintf(stderr, "MTP layer re-quantized to %s in %.1f s (on a CPU thread)\n", gtype_name(to), s);
    });
  }

  const int nc = (int)devices.size();
  shards.resize(nc);
  int l = 0;
  for (int r = 0; r < nc; r++) {
    Shard& sh = shards[r];
    sh.dev = devices[r];
    sh.rank = r;
    if (pp_) {
      // card r -> stage: the first stage0_tp cards are stage 0, then one card per stage
      const int st = r < stage0_tp ? 0 : r - stage0_tp + 1;
      sh.stage = st;
      sh.tp = st == 0 ? stage0_tp : 1;
      sh.tp_rank = st == 0 ? r : 0;
      if (pp_layers[st] < 1) throw std::runtime_error("pipeline split: every stage needs at least one layer");
      int l0 = 0;
      for (int k = 0; k < st; k++) l0 += pp_layers[k];
      sh.l0 = l0;
      sh.l1 = l0 + pp_layers[st];
      sh.first = st == 0;
      sh.last = st == (int)pp_layers.size() - 1;
      if (sh.tp_rank == 0) l += pp_layers[st];
    } else {
      sh.l0 = 0;
      sh.l1 = hp_.n_layer;
      sh.tp = tp_;
      sh.tp_rank = r;
    }
  }
  if (pp_ && l != hp_.n_layer) throw std::runtime_error("pipeline split: the layer counts must add up to " + std::to_string(hp_.n_layer));
  if (hybrid() && (hp_.ssm_k_heads % 2 || hp_.n_head_kv % 2)) throw std::runtime_error("hybrid split: heads do not divide by 2");
  for (int r = 0; r < nc; r++) load_shard(shards[r], shards[r].tp);
  if (mtp_job_.valid()) mtp_job_.get();  // the re-quantized MTP layer (rethrows its errors)
  for (int r = 0; r < nc; r++)
    if (shards[r].last) load_mtp(shards[r], shards[r].tp);
  over_.clear();
  over_bufs_.clear();
  over_bufs_.shrink_to_fit();
  // Q27_DRAFT_VOCAB=<file>[:n] (tools): draft vocabulary from a ranked id file (see set_draft_vocab_file)
  if (const char* e = getenv("Q27_DRAFT_VOCAB")) {
    std::string v = e;
    int n = 0;
    const size_t c = v.rfind(':');
    if (c != std::string::npos && c > 1) { n = atoi(v.c_str() + c + 1); v = v.substr(0, c); }
    if (v != "0" && !v.empty()) set_draft_vocab_file(v, n);
  }
}

void Model::load_shard(Shard& sh, int tp) {
  CK(cudaSetDevice(sh.dev));
  const int r = sh.tp_rank;  // tensor-parallel slice (rank in the card's stage; a one-card stage keeps whole layers)
  const Hparams& hp = hp_;
  sh.kh = hp.ssm_k_heads / tp;
  sh.vh = hp.ssm_v_heads / tp;
  sh.qh = hp.n_head / tp;
  sh.kvh = hp.n_head_kv / tp;
  sh.ff = hp.n_ff / tp;
  sh.vocab_n = hp.vocab / tp;
  sh.vocab0 = r * sh.vocab_n;

  // GDN heads of this card. V head g reads K head g % 16, so with K heads [kh0, kh0+kh) the card owns
  // V heads {g : g % 16 in [kh0, kh0+kh)}, in ascending order; local V head j then reads local K head j % kh.
  const int kh0 = r * sh.kh;
  std::vector<int> vheads;
  for (int g = 0; g < hp.ssm_v_heads; g++)
    if (g % hp.ssm_k_heads >= kh0 && g % hp.ssm_k_heads < kh0 + sh.kh) vheads.push_back(g);
  const int D = hp.ssm_dim;
  std::vector<int> qkv_rows = range(kh0 * D, sh.kh * D);                                  // q
  append(qkv_rows, range(hp.ssm_k_heads * D + kh0 * D, sh.kh * D));                       // k
  std::vector<int> z_rows, ssm_out_blocks;
  for (int g : vheads) {
    append(qkv_rows, range(2 * hp.ssm_k_heads * D + g * D, D));                           // v
    append(z_rows, range(g * D, D));
  }
  for (size_t i = 0; i < vheads.size(); i += 2) {
    if (vheads[i] % 2 || i + 1 >= vheads.size() || vheads[i + 1] != vheads[i] + 1)
      throw std::runtime_error("GDN head split does not align with 256-weight blocks");
    ssm_out_blocks.push_back(vheads[i] / 2);
  }
  // attention
  const std::vector<int> q_rows = range(r * sh.qh * 2 * hp.head_dim, sh.qh * 2 * hp.head_dim);
  const std::vector<int> kv_rows = range(r * sh.kvh * hp.head_dim, sh.kvh * hp.head_dim);
  const std::vector<int> o_blocks = range(r * sh.qh * hp.head_dim / 256, sh.qh * hp.head_dim / 256);
  // FFN
  const std::vector<int> ff_rows = range(r * sh.ff, sh.ff);
  const std::vector<int> down_blocks = range(r * sh.ff / 256, sh.ff / 256);

  Loader L{*g_, sh};
  CK(cudaStreamCreate(&L.s));
  for (const auto& t : g_->tensors())
    if (qmat_supported(t.type)) L.scratch_bytes = std::max(L.scratch_bytes, (size_t)t.nbytes);
  CK(cudaMalloc(&L.scratch, L.scratch_bytes));

  // the token embedding: the first stage (target passes) and the last (MTP passes) read it
  if (tok_embd) sh.embd = tok_embd;
  else if (sh.first || sh.last) { const GTensor& te = g_->tensor("token_embd.weight"); sh.embd = (const uint8_t*)L.dev_copy(te.data, te.nbytes); }

  const int E = hp.n_embd;
  sh.layers.resize(hp.n_layer);  // only [l0, l1) is loaded
  if (!sh.last) sh.next_norm = L.f32("blk." + std::to_string(sh.l1) + ".attn_norm.weight", E);
  for (int il = sh.l0; il < sh.l1; il++) {
    Layer& Ly = sh.layers[il];
    const std::string p = "blk." + std::to_string(il) + ".";
    Ly.attn = hp.is_attn(il);
    Ly.attn_norm = L.f32(p + "attn_norm.weight", E);
    Ly.post_norm = L.f32(p + "post_attention_norm.weight", E);
    Ly.ffn_gate = L.q(p + "ffn_gate.weight", ff_rows);
    Ly.ffn_up = L.q(p + "ffn_up.weight", ff_rows);
    Ly.ffn_down = L.q(p + "ffn_down.weight", {}, down_blocks);
    if (Ly.attn) {
      Ly.wq = L.q(p + "attn_q.weight", q_rows);
      Ly.wk = L.q(p + "attn_k.weight", kv_rows);
      Ly.wv = L.q(p + "attn_v.weight", kv_rows);
      Ly.wo = L.q(p + "attn_output.weight", {}, o_blocks);
      Ly.q_norm = L.f32(p + "attn_q_norm.weight", hp.head_dim);
      Ly.k_norm = L.f32(p + "attn_k_norm.weight", hp.head_dim);
    } else {
      Ly.qkv = L.q(p + "attn_qkv.weight", qkv_rows);
      Ly.gate = L.q(p + "attn_gate.weight", z_rows);
      Ly.ssm_out = L.q(p + "ssm_out.weight", {}, ssm_out_blocks);
      Ly.alpha = L.bf16_rows(p + "ssm_alpha.weight", vheads);
      Ly.beta = L.bf16_rows(p + "ssm_beta.weight", vheads);
      Ly.ssm_a = L.f32(p + "ssm_a", 1, vheads);
      Ly.dt_bias = L.f32(p + "ssm_dt.bias", 1, vheads);
      Ly.conv_w = L.f32(p + "ssm_conv1d.weight", hp.conv_k, qkv_rows);
      Ly.ssm_norm = L.f32(p + "ssm_norm.weight", D);
    }
  }
  if (sh.last) {
    sh.output_norm = L.f32("output_norm.weight", E);
    sh.output = L.q("output.weight", range(sh.vocab0, sh.vocab_n));
  } else {
    sh.vocab_n = 0;  // pipeline stage without the output layer
  }
  CK(cudaFree(L.scratch));
  CK(cudaStreamDestroy(L.s));
}

// The MTP block (blk.64), split like a target attention layer; eh_proj whole on every card. Loaded after the main
// layers of both cards, so the re-quantization on the CPU thread has the whole main load to finish.
void Model::load_mtp(Shard& sh, int tp) {
  CK(cudaSetDevice(sh.dev));
  const int r = sh.tp_rank;
  const Hparams& hp = hp_;
  const int E = hp.n_embd;
  const std::vector<int> q_rows = range(r * sh.qh * 2 * hp.head_dim, sh.qh * 2 * hp.head_dim);
  const std::vector<int> kv_rows = range(r * sh.kvh * hp.head_dim, sh.kvh * hp.head_dim);
  const std::vector<int> o_blocks = range(r * sh.qh * hp.head_dim / 256, sh.qh * hp.head_dim / 256);
  const std::vector<int> ff_rows = range(r * sh.ff, sh.ff);
  const std::vector<int> down_blocks = range(r * sh.ff / 256, sh.ff / 256);
  (void)tp;
  Loader L{*g_, sh, &over_};
  CK(cudaStreamCreate(&L.s));
  const std::string p = "blk.64.";
  for (const char* n : {"ffn_gate", "ffn_up", "ffn_down", "attn_q", "attn_k", "attn_v", "attn_output", "nextn.eh_proj"}) {
    const std::string name = p + n + ".weight";
    const auto it = over_.find(name);
    L.scratch_bytes = std::max(L.scratch_bytes, (size_t)(it != over_.end() ? it->second.nbytes : g_->tensor(name).nbytes));
  }
  CK(cudaMalloc(&L.scratch, L.scratch_bytes));
  Layer& M = sh.mtp;
  M.attn = true;
  M.attn_norm = L.f32(p + "attn_norm.weight", E);
  M.post_norm = L.f32(p + "post_attention_norm.weight", E);
  M.ffn_gate = L.q(p + "ffn_gate.weight", ff_rows);
  M.ffn_up = L.q(p + "ffn_up.weight", ff_rows);
  M.ffn_down = L.q(p + "ffn_down.weight", {}, down_blocks);
  M.wq = L.q(p + "attn_q.weight", q_rows);
  M.wk = L.q(p + "attn_k.weight", kv_rows);
  M.wv = L.q(p + "attn_v.weight", kv_rows);
  M.wo = L.q(p + "attn_output.weight", {}, o_blocks);
  M.q_norm = L.f32(p + "attn_q_norm.weight", hp.head_dim);
  M.k_norm = L.f32(p + "attn_k_norm.weight", hp.head_dim);
  sh.eh_proj = L.q(p + "nextn.eh_proj.weight");
  sh.enorm = L.f32(p + "nextn.enorm.weight", E);
  sh.hnorm = L.f32(p + "nextn.hnorm.weight", E);
  sh.shared_head_norm = L.f32(p + "nextn.shared_head_norm.weight", E);
  CK(cudaFree(L.scratch));
  CK(cudaStreamDestroy(L.s));
}

void Model::set_draft_vocab(std::vector<int> ids) {
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  const GTensor& t = g_->tensor("output.weight");
  // The rows come from the GGUF (host memory), so any card can score any token: split the subset in equal parts
  // (the frequent ids are mostly low, which put almost all rows on card 0 when split by vocab half).
  std::vector<char> used(hp_.vocab, 0);
  for (int id : ids) used[id] = 1;
  // tensor parallel: the cards split the subset; pipeline split: the last card (it runs the MTP passes) holds all of it
  const int nsh = pp_ ? 1 : (int)shards.size();
  int next_pad = 0;
  for (int r0 = 0; r0 < (int)shards.size(); r0++) {
    Shard& sh = shards[r0];
    CK(cudaSetDevice(sh.dev));
    if (sh.draft_n) {
      qmat_free(sh.draft_out);
      CK(cudaFree(sh.draft_ids));
      sh.draft_ids = nullptr;
      sh.draft_n = 0;
    }
    if (ids.empty() || (pp_ && !sh.last)) continue;
    const int r = pp_ ? 0 : r0;
    const size_t a = ids.size() * r / nsh, b = ids.size() * (r + 1) / nsh;
    std::vector<int> rows(ids.begin() + a, ids.begin() + b);
    while (rows.size() % 128) {  // pad with the lowest ids in no card's part
      while (used[next_pad]) next_pad++;
      rows.push_back(next_pad);
      used[next_pad] = 1;
    }
    std::sort(rows.begin(), rows.end());
    const size_t scratch_bytes = (size_t)t.row_bytes() * rows.size();
    void* scratch;
    CK(cudaMalloc(&scratch, scratch_bytes));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    sh.draft_out = qmat_upload_shard(t, rows, {}, scratch, scratch_bytes, s);
    CK(cudaStreamSynchronize(s));
    CK(cudaStreamDestroy(s));
    CK(cudaFree(scratch));
    CK(cudaMalloc(&sh.draft_ids, sizeof(int) * rows.size()));
    CK(cudaMemcpy(sh.draft_ids, rows.data(), sizeof(int) * rows.size(), cudaMemcpyHostToDevice));
    sh.draft_n = (int)rows.size();
  }
}

void Model::set_draft_vocab_file(const std::string& path, int n) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open draft vocabulary " + path);
  std::vector<int> ids;
  int v;
  while (fread(&v, sizeof(int), 1, f) == 1 && (n <= 0 || (int)ids.size() < n))
    if (v >= 0 && v < hp_.vocab) ids.push_back(v);
  fclose(f);
  set_draft_vocab(ids);
}

Model::~Model() {
  for (auto& sh : shards) {
    cudaSetDevice(sh.dev);
    if (sh.draft_n) { qmat_free(sh.draft_out); cudaFree(sh.draft_ids); }
    for (void* p : sh.allocs) cudaFree(p);
    for (auto& L : sh.layers)
      for (QMat* q : {&L.ffn_gate, &L.ffn_up, &L.ffn_down, &L.qkv, &L.gate, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo}) qmat_free(*q);
    for (QMat* q : {&sh.mtp.ffn_gate, &sh.mtp.ffn_up, &sh.mtp.ffn_down, &sh.mtp.wq, &sh.mtp.wk, &sh.mtp.wv, &sh.mtp.wo}) qmat_free(*q);
    qmat_free(sh.eh_proj);
    qmat_free(sh.output);
  }
  if (tok_embd) cudaFreeHost(tok_embd);
}

// ---------------------------------------------------------------- decode
namespace {

// Mirror of Decoder::DState: P, s, d[3], n_emit, emit[4], counter.
struct St { int P, s, d[3], n_emit, emit[4], counter; };

// MTP input rows of batch sequence b = blockIdx.y (slot s = bslot[b], rows b*T ..): hrows[0] = pend_h of the slot
// (hidden of the token before the pass), hrows[t] = hfin[t-1]; then pend_h = hfin[last], where last = n_emit-1 after a
// verify (st != null) or T-1 for a prompt pass.
__global__ void k_rows(float* hrows, float* pend_s, const float* hfin, int T, int E, const St* st, const int* bslot) {
  pdl_wait();
  pdl_trigger();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= E) return;
  const int b = blockIdx.y, s = bslot[b];
  float* pend_h = pend_s + (size_t)s * E;
  hrows += (size_t)b * T * E;
  hfin += (size_t)b * T * E;
  const int last = st ? st[s].n_emit - 1 : T - 1;
  hrows[i] = pend_h[i];
  for (int t = 1; t < T; t++) hrows[(size_t)t * E + i] = hfin[(size_t)(t - 1) * E + i];
  pend_h[i] = hfin[(size_t)last * E + i];
}
__global__ void k_copy(float* dst, const float* src, int n) {
  pdl_wait();
  pdl_trigger();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[i];
}
// hrows[b] = pend_h of slot bslot[b] (the MTP input of the first draft pass), grid (E/256, B).
__global__ void k_copy_pend(float* hrows, const float* pend_s, int E, const int* bslot) {
  pdl_wait();
  pdl_trigger();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < E) hrows[(size_t)blockIdx.y * E + i] = pend_s[(size_t)bslot[blockIdx.y] * E + i];
}

}  // namespace

// Kernels on the speculative states: one thread per batch sequence b < B (slot bslot[b], state st[slot]).
namespace {

// Verify rows of sequence b: tokens s, d0, d1, d2 at rows 4b .. 4b+3, position P.
__global__ void k_prep_verify(St* st, const int* bslot, int B, int* dtok, int* dpos) {
  pdl_wait();
  pdl_trigger();
  const int b = threadIdx.x;
  if (b >= B) return;
  const St& q = st[bslot[b]];
  dtok[4 * b] = q.s; dtok[4 * b + 1] = q.d[0]; dtok[4 * b + 2] = q.d[1]; dtok[4 * b + 3] = q.d[2];
  dpos[b] = q.P;
}
// First draft pass: row b = the pending token s at position P.
__global__ void k_prep_drafts(const St* st, const int* bslot, int B, int* dtok, int* dpos) {
  pdl_wait();
  pdl_trigger();
  const int b = threadIdx.x;
  if (b >= B) return;
  const St& q = st[bslot[b]];
  dtok[b] = q.s;
  dpos[b] = q.P;
}
// Prompt lookup drafts (from the host, one sequence): they are fixed by the earlier tokens, so each draft row is
// one-hot.
__global__ void k_set_look(St* st, const int* bslot, CandRow* qc, const int* look) {
  pdl_wait();
  pdl_trigger();
  St& q = st[bslot[0]];
  for (int j = 0; j < 3; j++) {
    q.d[j] = look[j];
    qc[j].n = 1;
    qc[j].id[0] = look[j];
    qc[j].p[0] = 1.f;
  }
}
// Draft j of every batch sequence from its candidate row qc[b * 3 + j] (same draw as sample_tokens: row 0, salt 100+j).
__global__ void k_sample_drafts(const CandRow* qc, St* st, const int* bslot, int B, const SampleParams* sps, int j) {
  pdl_wait();
  pdl_trigger();
  const int b = threadIdx.x;
  if (b >= B) return;
  const int s = bslot[b];
  st[s].d[j] = cand_draw(qc[b * 3 + j], rng01(sps[s].seed, st[s].counter, 0, 100 + j));
}
// The token after the prompt from the candidate row pc[b] (row 0, salt 200).
__global__ void k_sample_first(const CandRow* pc, St* st, const int* bslot, int B, const SampleParams* sps) {
  pdl_wait();
  pdl_trigger();
  const int b = threadIdx.x;
  if (b >= B) return;
  const int s = bslot[b];
  st[s].s = cand_draw(pc[b], rng01(sps[s].seed, st[s].counter, 0, 200));
}
// Q27_ACCEPT=token: llama.cpp's token-by-token acceptance rule; default: block verification.
bool accept_block_on() {
  static const bool v = [] { const char* e = getenv("Q27_ACCEPT"); return !(e && strcmp(e, "token") == 0); }();
  return v;
}
// Acceptance of the 3 drafts (src/accept.cuh): block verification (Sun et al., ICLR 2025) or, with
// Q27_ACCEPT=token, llama.cpp's token-by-token rule. Both keep the target distribution exactly.
// Per batch sequence b: target candidates pc[4b ..], draft candidates qc[3b ..]; the accepted plane goes to the slot's
// plane, the emitted tokens to host_emit[8b ..] (n, tokens).
__global__ void k_accept(St* st, const int* bslot, int B, const CandRow* pc, const CandRow* qc, const SampleParams* sps,
                         int* plane_s, int* host_emit, int block) {
  pdl_wait();
  pdl_trigger();
  const int b = threadIdx.x;
  if (b >= B) return;
  const int s = bslot[b];
  St& q = st[s];
  const uint64_t seed = sps[s].seed;
  const int cnt = block ? accept_block(q.d, 3, pc + 4 * b, qc + 3 * b, seed, q.counter, q.emit)
                        : accept_token(q.d, 3, pc + 4 * b, qc + 3 * b, seed, q.counter, q.emit);
  q.n_emit = cnt;
  plane_s[s] = cnt - 1;
  if (host_emit) {
    host_emit[8 * b] = cnt;
    for (int i = 0; i < cnt; i++) host_emit[8 * b + 1 + i] = q.emit[i];
    __threadfence_system();
  }
}
// After the catch-up: move to the next verify position (the next step's drafts start from token s at P).
__global__ void k_advance(St* st, const int* bslot, int B) {
  pdl_wait();
  pdl_trigger();
  const int b = threadIdx.x;
  if (b >= B) return;
  St& q = st[bslot[b]];
  const int n = q.n_emit;
  q.P += n;
  q.s = q.emit[n - 1];
}
// After the prompt: the first token was drawn into s; emit it.
__global__ void k_first(St* st, const int* bslot, int B, int* host_emit) {
  pdl_wait();
  pdl_trigger();
  const int b = threadIdx.x;
  if (b >= B) return;
  St& q = st[bslot[b]];
  q.n_emit = 1;
  q.emit[0] = q.s;
  if (host_emit) { host_emit[8 * b] = 1; host_emit[8 * b + 1] = q.s; __threadfence_system(); }
}
// Draft pass j + 1: row b = draft j at position P + j + 1.
__global__ void k_next_draft(const St* st, const int* bslot, int B, int j, int* dtok, int* dpos) {
  pdl_wait();
  pdl_trigger();
  const int b = threadIdx.x;
  if (b >= B) return;
  const St& q = st[bslot[b]];
  dtok[b] = q.d[j];
  dpos[b] = q.P + j + 1;
}
__global__ void k_finish(St* st, const int* bslot, int B) {
  pdl_wait();
  pdl_trigger();
  if ((int)threadIdx.x < B) st[bslot[threadIdx.x]].counter += 1;
}

// ---- pipeline split: messages between the cards through mapped host memory (one block of 1024 threads).
// A slot holds n floats (n a multiple of 4), then ints at float offset kSlotInts: [0..16) tokens (4 per batch
// sequence), [16 + b] position of batch sequence b, [20 + b] its GDN plane. The flag of the slot holds the step
// counter of the message: *dstep + 1 (the cards launch the same graphs, so their counters agree). Each slot is written
// at most once per graph and the host waits for every card before the next graph, so one buffer per slot is enough.
// The planes are per slot (plane_s[bslot[b]]); every card has the same bslot.
constexpr int kSlotInts = Decoder::kMaxRows * 5120;
constexpr int kMsgPos = 16, kMsgPlane = 20;
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__global__ void k_pp_send(const float* __restrict__ x, int n, const int* __restrict__ toks, const int* __restrict__ pos,
                          const int* __restrict__ plane_s, const int* __restrict__ bslot, int B, float* slot, int* flag,
                          const int* __restrict__ dstep) {
  pdl_wait();
  pdl_trigger();
  for (int i = threadIdx.x * 4; i < n; i += blockDim.x * 4) *(float4*)(slot + i) = *(const float4*)(x + i);
  if (threadIdx.x == 0) {
    int* ints = (int*)(slot + kSlotInts);
    if (toks) for (int j = 0; j < 4 * B; j++) ints[j] = toks[j];
    for (int b = 0; b < B; b++) {
      ints[kMsgPos + b] = pos[b];
      ints[kMsgPlane + b] = plane_s[bslot[b]];
    }
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    *(volatile int*)flag = *dstep + 1;
    __threadfence_system();
  }
}
__global__ void k_pp_recv(float* __restrict__ x, int n, int* __restrict__ toks, int* __restrict__ pos, int* __restrict__ plane_s,
                          const int* __restrict__ bslot, int B, const float* slot, const int* flag, const int* __restrict__ dstep,
                          int* err) {
  pdl_wait();
  pdl_trigger();
  __shared__ int ok;
  if (threadIdx.x == 0) {
    const int want = *dstep + 1;
    const unsigned long long t0 = gtimer();
    ok = 1;
    while (*(volatile const int*)flag != want) {
      if (gtimer() - t0 > 60000000000ull) { atomicAdd(err, 1); ok = 0; break; }  // 60 s: the other card is gone
    }
    __threadfence_system();
  }
  __syncthreads();
  if (!ok) return;
  for (int i = threadIdx.x * 4; i < n; i += blockDim.x * 4) {
    float4 v;
    asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(slot + i) : "memory");
    *(float4*)(x + i) = v;
  }
  if (threadIdx.x == 0) {
    volatile const int* ints = (volatile const int*)(slot + kSlotInts);
    if (toks) for (int j = 0; j < 4 * B; j++) toks[j] = ints[j];
    for (int b = 0; b < B; b++) {
      pos[b] = ints[kMsgPos + b];
      plane_s[bslot[b]] = ints[kMsgPlane + b];
    }
  }
}

}  // namespace

template <class T> T* Decoder::alloc(Rank& r, size_t n) {
  T* p; CK(cudaMalloc(&p, n * sizeof(T)));
  CK(cudaMemset(p, 0, n * sizeof(T)));
  r.allocs.push_back(p);
  return p;
}

Decoder::Decoder(const Model& m, int n_ctx, bool kv_q8) : m_(m), kv_q8_(kv_q8) { init({n_ctx}); }

Decoder::Decoder(const Model& m, const std::vector<int>& slot_ctx, bool kv_q8) : m_(m), kv_q8_(kv_q8) { init(slot_ctx); }

void Decoder::init(const std::vector<int>& slot_ctx) {
  static_assert(sizeof(St) == sizeof(DState), "St must mirror DState");
  const Model& m = m_;
  const bool kv_q8 = kv_q8_;
  const int NS = (int)slot_ctx.size();
  if (NS < 1 || NS > kMaxSeq) throw std::runtime_error("Decoder: 1 to " + std::to_string(kMaxSeq) + " slots");
  for (int c : slot_ctx)
    if (c < 4 * kMaxT) throw std::runtime_error("Decoder: slot context too small");
  hs_.assign(NS, SlotHost{});
  for (int s = 0; s < NS; s++) hs_[s].n_ctx = slot_ctx[s];
  const Hparams& hp = m.hp();
  const int T = kMaxRows;  // rows of the largest pass
  r_.resize(m.n_cards());
  for (int ri = 0; ri < m.n_cards(); ri++) {
    Rank& R = r_[ri];
    R.sh = &m.shards[ri];
    const Shard& sh = *R.sh;
    CK(cudaSetDevice(sh.dev));
    CK(cudaStreamCreateWithFlags(&R.s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&R.s2, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&R.ev_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&R.ev_join, cudaEventDisableTiming));
    R.sm.resize(NS);
    for (int s = 0; s < NS; s++) {
      SlotMem& M = R.sm[s];
      const int nc = slot_ctx[s];
      for (int il = sh.l0; il < sh.l1; il++) {  // caches and states of this card's layers (local index order)
        if (hp.is_attn(il)) {
          M.kc.push_back(alloc<uint8_t>(R, kv_cache_bytes(sh.kvh, nc, kv_q8)));
          M.vc.push_back(alloc<uint8_t>(R, kv_cache_bytes(sh.kvh, nc, kv_q8)));
        } else {
          M.conv_st.push_back(alloc<float>(R, (size_t)4 * sh.conv_channels() * (hp.conv_k - 1)));
          M.ssm_st.push_back(alloc<float>(R, (size_t)4 * sh.vh * hp.ssm_dim * hp.ssm_dim));
        }
      }
      if (sh.last) {
        M.mkc = alloc<uint8_t>(R, kv_cache_bytes(sh.kvh, nc, kv_q8));
        M.mvc = alloc<uint8_t>(R, kv_cache_bytes(sh.kvh, nc, kv_q8));
      }
    }
    // per-slot device state and the tables the batched kernels read
    R.plane_s = alloc<int>(R, kMaxSeq);
    R.delta_s = alloc<int>(R, kMaxSeq);
    R.nctx_s = alloc<int>(R, kMaxSeq);
    R.st_s = alloc<DState>(R, kMaxSeq);
    R.pend_s = alloc<float>(R, (size_t)kMaxSeq * hp.n_embd);
    R.sp_s = alloc<SampleParams>(R, kMaxSeq);
    R.bslot = alloc<int>(R, kMaxSeq);
    {
      const size_t na = R.sm[0].kc.size(), ng = R.sm[0].conv_st.size();
      std::vector<void*> tkc(std::max<size_t>(na, 1) * kMaxSeq, nullptr), tvc = tkc;
      std::vector<void*> tconv(std::max<size_t>(ng, 1) * kMaxSeq, nullptr), tssm = tconv;
      std::vector<void*> tmkc(kMaxSeq, nullptr), tmvc(kMaxSeq, nullptr);
      std::vector<int> nctx(kMaxSeq, 0);
      std::vector<SampleParams> sps(kMaxSeq);
      for (int s = 0; s < NS; s++) {
        for (size_t i = 0; i < na; i++) { tkc[i * kMaxSeq + s] = R.sm[s].kc[i]; tvc[i * kMaxSeq + s] = R.sm[s].vc[i]; }
        for (size_t i = 0; i < ng; i++) { tconv[i * kMaxSeq + s] = R.sm[s].conv_st[i]; tssm[i * kMaxSeq + s] = R.sm[s].ssm_st[i]; }
        tmkc[s] = R.sm[s].mkc;
        tmvc[s] = R.sm[s].mvc;
        nctx[s] = slot_ctx[s];
      }
      auto up = [&](void*** dst, const std::vector<void*>& v) {
        *dst = alloc<void*>(R, v.size());
        CK(cudaMemcpy(*dst, v.data(), v.size() * sizeof(void*), cudaMemcpyHostToDevice));
      };
      up(&R.tkc, tkc); up(&R.tvc, tvc); up(&R.tconv, tconv); up(&R.tssm, tssm); up(&R.tmkc, tmkc); up(&R.tmvc, tmvc);
      CK(cudaMemcpy(R.nctx_s, nctx.data(), kMaxSeq * sizeof(int), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(R.sp_s, sps.data(), kMaxSeq * sizeof(SampleParams), cudaMemcpyHostToDevice));
    }
    const int E = hp.n_embd;
    R.x = alloc<float>(R, T * E); R.h = alloc<float>(R, T * E); R.m_out = alloc<float>(R, T * E);
    R.hfin = alloc<float>(R, T * E); R.hrows = alloc<float>(R, T * E); R.mtp_h = alloc<float>(R, T * E);
    R.cat = alloc<float>(R, T * 2 * E);
    R.ef = alloc<float>(R, T * E);
    if (const char* e = getenv("Q27_SUMPROF"); e && e[0] == '1') R.tprof = alloc<unsigned long long>(R, (size_t)kNex * 8);
    R.qkv = alloc<float>(R, T * sh.conv_channels()); R.z = alloc<float>(R, T * sh.vh * hp.ssm_dim);
    R.ab = alloc<float>(R, 2 * T * sh.vh); R.g = alloc<float>(R, T * sh.vh); R.beta = alloc<float>(R, T * sh.vh);
    R.conv = alloc<float>(R, T * sh.conv_channels());
    R.o = alloc<float>(R, T * std::max(sh.vh * hp.ssm_dim, sh.qh * hp.head_dim));
    R.y = alloc<float>(R, T * sh.vh * hp.ssm_dim);
    R.qg = alloc<float>(R, T * 2 * sh.qh * hp.head_dim); R.k = alloc<float>(R, T * sh.kvh * hp.head_dim);
    R.v = alloc<float>(R, T * sh.kvh * hp.head_dim); R.qn = alloc<float>(R, T * sh.qh * hp.head_dim);
    R.fg = alloc<float>(R, T * sh.ff); R.fu = alloc<float>(R, T * sh.ff); R.act = alloc<float>(R, T * sh.ff);
    if (sh.vocab_n > 0) R.logits = alloc<float>(R, (size_t)T * sh.vocab_n);
    const int kmax = std::max({2 * E, sh.ff, sh.vh * hp.ssm_dim, sh.qh * hp.head_dim});
    R.xq = alloc<int8_t>(R, T * kmax); R.xd = alloc<float>(R, T * kmax / 32);
    R.dtok = alloc<int>(R, kMaxRows);
    R.dpos = alloc<int>(R, kMaxSeq);
    R.dstep = alloc<int>(R, 1);
    R.pc = alloc<CandRow>(R, kMaxRows);
    R.qc = alloc<CandRow>(R, kMaxSeq * kDrafts);
    R.dlook = alloc<int>(R, kDrafts);
    CK(cudaHostAlloc(&R.hin, (kMaxRows + kMaxSeq) * sizeof(int), cudaHostAllocDefault));
    CK(cudaHostAlloc(&R.hlook, kDrafts * sizeof(int), cudaHostAllocDefault));
    CK(cudaHostAlloc(&R.hb, kMaxSeq * sizeof(int), cudaHostAllocDefault));
    memset(R.hlook, 0, kDrafts * sizeof(int));
    memset(R.hb, 0, kMaxSeq * sizeof(int));
  }
  select(0);
  CK(cudaHostAlloc(&emit_host_, 8 * kMaxSeq * sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable));
  memset(emit_host_, 0, 8 * kMaxSeq * sizeof(int));
  if (m.tp() == 2) {
    CK(cudaHostAlloc(&ar_data_, sizeof(__nv_bfloat16) * 2 * 2 * kArMax, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&ar_flags_, sizeof(int) * 2 * 2 * kMaxRows * 32, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&ar_err_, sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable));
    memset(ar_flags_, 0, sizeof(int) * 2 * 2 * kMaxRows * 32);
    *ar_err_ = 0;
    CK(cudaHostAlloc(&mb_.vals, sizeof(float) * 2 * 2 * kCandRows * kCand, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&mb_.ids, sizeof(int) * 2 * 2 * kCandRows * kCand, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&mb_.flags, sizeof(int) * 2 * 2 * 32, cudaHostAllocMapped | cudaHostAllocPortable));
    memset(mb_.flags, 0, sizeof(int) * 2 * 2 * 32);
    mb_.err = ar_err_;
  }
  if (m.pp()) {
    const int nc = m.n_cards();
    CK(cudaHostAlloc(&pp_data_, sizeof(float) * (size_t)nc * kPpSlot, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&pp_flags_, sizeof(int) * (size_t)nc * 32, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&pp_err_, sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable));
    memset(pp_flags_, 0, sizeof(int) * (size_t)nc * 32);
    *pp_err_ = 0;
  }
  if (const char* e = getenv("Q27_PREFILL_BATCH")) pmb_ = std::max(16, atoi(e) / 16 * 16);
  prefill_alloc();
  pf2_alloc();
  for (auto& R : r_) {
    CK(cudaSetDevice(R.sh->dev));
    stage_.push_back((float*)alloc<uint8_t>(R, state_bytes()));
    cudaStream_t ss;
    CK(cudaStreamCreateWithFlags(&ss, cudaStreamNonBlocking));
    ss_.push_back(ss);
    cudaEvent_t e1, e2;
    CK(cudaEventCreateWithFlags(&e1, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&e2, cudaEventDisableTiming));
    ev_staged_.push_back(e1);
    ev_saved_.push_back(e2);
    CK(cudaEventRecord(e2, ss));
  }
}

// Q27_GAPPROF=1: host gap of the speculative step: wall time per run(kStep), GPU time of each card's graph, and the
// host time between two steps (outside run). Printed when the decoder is destroyed.
namespace {
struct GapProf {
  bool on = [] { const char* e = getenv("Q27_GAPPROF"); return e && e[0] == '1'; }();
  long n = 0;
  double wall = 0, gpu[2] = {0, 0}, between = 0, launch = 0;
  std::chrono::steady_clock::time_point last_end;
  bool have_last = false;
  cudaEvent_t e[2][2] = {};
};
GapProf& gapprof() { static GapProf g; return g; }
}  // namespace

Decoder::~Decoder() {
  if (GapProf& gp = gapprof(); gp.on && gp.n) {
    fprintf(stderr, "host gap (Q27_GAPPROF): %ld steps | wall per run %.1f us (launch calls %.1f) | GPU card 0 %.1f us, card 1 "
            "%.1f us | host time between steps %.1f us\n", gp.n, gp.wall / gp.n, gp.launch / gp.n, gp.gpu[0] / gp.n,
            gp.gpu[1] / gp.n, gp.between / (gp.n > 1 ? gp.n - 1 : 1));
    gp.n = 0; gp.wall = gp.gpu[0] = gp.gpu[1] = gp.between = gp.launch = 0; gp.have_last = false;
  }
  // Q27_SUMPROF=1: average phase times of the cross-card sums (verify = exchange indices 0..127 of the step graph).
  for (size_t ri = 0; ri < r_.size(); ri++) {
    if (!r_[ri].tprof) continue;
    cudaSetDevice(r_[ri].sh->dev);
    std::vector<unsigned long long> h((size_t)kNex * 8);
    cudaMemcpy(h.data(), r_[ri].tprof, h.size() * 8, cudaMemcpyDeviceToHost);
    auto line = [&](const char* name, int i0, int i1) {
      double s[6] = {0, 0, 0, 0, 0, 0};
      for (int i = i0; i < i1; i++) for (int k = 0; k < 6; k++) s[k] += (double)h[(size_t)i * 8 + k];
      if (s[4] == 0) return;
      fprintf(stderr, "  dev %d %-14s n %7.0f | write %5.1f  wait %5.1f  read %5.1f  total %5.1f us (to the add)\n",
              r_[ri].sh->dev, name, s[4], s[0] / s[4] / 1e3, s[1] / s[4] / 1e3, s[2] / s[4] / 1e3, s[5] / s[4] / 1e3);
    };
    fprintf(stderr, "sum phases (Q27_SUMPROF), card %zu:\n", ri);
    line("idx 0-127", 0, 128);
    for (int i = 128; i < kNex; i++) { char nm[32]; snprintf(nm, sizeof nm, "idx %d", i); line(nm, i, i + 1); }
  }
  for (size_t ri = 0; ri < ss_.size(); ri++) {
    cudaSetDevice(r_[ri].sh->dev);
    cudaStreamSynchronize(ss_[ri]);
    cudaStreamDestroy(ss_[ri]);
    cudaEventDestroy(ev_staged_[ri]);
    cudaEventDestroy(ev_saved_[ri]);
  }
  for (auto& R : r_) {
    cudaSetDevice(R.sh->dev);
    for (auto& gk : R.graph)
      for (auto& g : gk) if (g) cudaGraphExecDestroy(g);
    for (void* p : R.allocs) cudaFree(p);
    if (R.hin) cudaFreeHost(R.hin);
    if (R.hlook) cudaFreeHost(R.hlook);
    if (R.hb) cudaFreeHost(R.hb);
    if (R.s) cudaStreamDestroy(R.s);
    if (R.s2) cudaStreamDestroy(R.s2);
    if (R.ev_fork) cudaEventDestroy(R.ev_fork);
    if (R.ev_join) cudaEventDestroy(R.ev_join);
  }
  for (auto& P : pr_) if (P.htok) cudaFreeHost(P.htok);
  for (auto& P : pr_) if (P.hrope) cudaFreeHost(P.hrope);
  for (int ri = 0; ri < (int)img_.size(); ri++) { cudaSetDevice(r_[ri].sh->dev); cudaFree(img_[ri]); }
  for (int ri = 0; ri < (int)pr_.size(); ri++) {
    cudaSetDevice(r_[ri].sh->dev);
    if (pr_[ri].sx) cudaStreamDestroy(pr_[ri].sx);
    for (int h = 0; h < 2; h++) { if (pr_[ri].ev_part[h]) cudaEventDestroy(pr_[ri].ev_part[h]); if (pr_[ri].ev_recv[h]) cudaEventDestroy(pr_[ri].ev_recv[h]); }
  }
  for (void* p : {(void*)pex2_data_, (void*)pex2_flags_}) if (p) cudaFreeHost(p);
  for (void* p : {(void*)ar_data_, (void*)ar_flags_, (void*)ar_err_, (void*)mb_.vals, (void*)mb_.ids, (void*)mb_.flags,
                  (void*)emit_host_, (void*)pex_data_, (void*)pex_flags_, (void*)pp_data_, (void*)pp_flags_, (void*)pp_err_,
                  (void*)pp_xfer_})
    if (p) cudaFreeHost(p);
  for (size_t ri = 0; ri < ev_pp_.size(); ri++) { cudaSetDevice(r_[ri].sh->dev); cudaEventDestroy(ev_pp_[ri]); }
  for (size_t c = 0; c < pp_xf_.size(); c++)
    for (int k = 0; k < 2; k++) {
      cudaFreeHost(pp_xf_[c][k]);
      cudaSetDevice(r_[m_.stage_card((int)c)].sh->dev);
      cudaEventDestroy(ev_sent_[c][k]);
      cudaSetDevice(r_[m_.stage_card((int)c + 1)].sh->dev);
      cudaEventDestroy(ev_recvd_[c][k]);
    }
  if (pp_stage_) cudaFreeHost(pp_stage_);
}

void Decoder::select(int slot) {
  if (slot < 0 || slot >= n_slots()) throw std::runtime_error("Decoder::select: no slot " + std::to_string(slot));
  cur_ = slot;
  const int E = m_.hp().n_embd;
  for (auto& R : r_) {
    const SlotMem& M = R.sm[slot];
    R.kc = M.kc; R.vc = M.vc;
    R.mkc = M.mkc; R.mvc = M.mvc;
    R.conv_st = M.conv_st; R.ssm_st = M.ssm_st;
    R.dplane = R.plane_s + slot;
    R.ddelta = R.delta_s + slot;
    R.pend_h = R.pend_s + (size_t)slot * E;
    R.st = R.st_s + slot;
  }
}

SeqTab Decoder::tab_attn(const Rank& R, int ia) const {
  SeqTab t;
  t.bslot = R.bslot;
  t.p0 = R.tkc + (size_t)ia * kMaxSeq;
  t.p1 = R.tvc + (size_t)ia * kMaxSeq;
  t.nctx = R.nctx_s;
  t.delta = R.delta_s;
  return t;
}
SeqTab Decoder::tab_mtp(const Rank& R) const {
  SeqTab t;
  t.bslot = R.bslot;
  t.p0 = R.tmkc;
  t.p1 = R.tmvc;
  t.nctx = R.nctx_s;
  t.delta = R.delta_s;
  return t;
}
SeqTab Decoder::tab_gdn(const Rank& R, int ig, bool ssm) const {
  SeqTab t;
  t.bslot = R.bslot;
  t.p0 = (ssm ? R.tssm : R.tconv) + (size_t)ig * kMaxSeq;
  t.plane = R.plane_s;
  return t;
}

void Decoder::reset() { reset_slot(cur_); }

void Decoder::reset_slot(int slot) {
  const Hparams& hp = m_.hp();
  for (auto& R : r_) {
    CK(cudaSetDevice(R.sh->dev));
    const SlotMem& M = R.sm[slot];
    for (auto* p : M.conv_st) CK(cudaMemsetAsync(p, 0, sizeof(float) * 4 * R.sh->conv_channels() * (hp.conv_k - 1), R.s));
    for (auto* p : M.ssm_st) CK(cudaMemsetAsync(p, 0, sizeof(float) * 4 * R.sh->vh * hp.ssm_dim * hp.ssm_dim, R.s));
    CK(cudaMemsetAsync(R.plane_s + slot, 0, sizeof(int), R.s));
    CK(cudaMemsetAsync(R.delta_s + slot, 0, sizeof(int), R.s));
    CK(cudaMemsetAsync(R.pend_s + (size_t)slot * hp.n_embd, 0, sizeof(float) * hp.n_embd, R.s));
    CK(cudaMemsetAsync(R.st_s + slot, 0, sizeof(DState), R.s));
    CK(cudaStreamSynchronize(R.s));
  }
  SlotHost& h = hs_[slot];
  h.pos = 0;
  h.last_n = 0;
  h.rope_delta = 0;
  h.row0 = 0;
  h.pp_stale = false;
}

int Decoder::position() const { return S().pos; }

// L2 prefetch budget per sum (the L2 is 32 MiB; the running GEMV streams through it too).
static size_t pf_budget() {
  // 8 MB was best with the bf16 wire; with the shorter q8 wire, 4 MB (2026-10-07, benchb.py)
  static const size_t b = [] { const char* e = getenv("Q27_PF_MB"); return (size_t)(e ? atoi(e) : wire_q8() ? 4 : 8) << 20; }();
  return b;
}

// L2 prefetch also in the kernels that do not wait (GDN conv, attention prep): measured slower (2026-10-06), so off
// unless Q27_PF_MID=1. The kernels that wait for the other card (cross-card sums) always prefetch.
// Q27_PDL_SUM=1: the GEMV after each cross-card sum starts early (PDL) and fetches its weights itself; the sum kernel
// then does no L2 prefetch.
static bool pdl_sum() {
  static const bool v = [] { const char* e = getenv("Q27_PDL_SUM"); return e && e[0] == '1'; }();
  return v;
}
static bool pf_mid() {
  static const bool v = [] { const char* e = getenv("Q27_PF_MID"); return e && e[0] == '1'; }();
  return v;
}

// Debug: Q27_UNFUSED bit mask runs the unfused kernel sequence (1 sums+norms, 2 GDN input, 4 gated norm,
// 8 SwiGLU, 16 attention output).
// Q27_EF=0 turns off the error feedback of the q8 wire (for measurements).
static bool ef_off() {
  static const bool v = [] { const char* e = getenv("Q27_EF"); return e && e[0] == '0'; }();
  return v;
}
static int unfused() {
  static const int u = [] { const char* e = getenv("Q27_UNFUSED"); return e ? atoi(e) : 0; }();
  return u;
}

void Decoder::sum_norm(int ri, const float* partial, int T, int& ix, bool with_sums, const float* w, float* h, const QMat* next) {
  // T = rows of the pass (B sequences x tokens)
  const void* pf = next ? next->buf : nullptr;
  const size_t pfb = next ? std::min(next->bytes, pf_budget()) : 0;
  Rank& R = r_[ri];
  const Hparams& hp = m_.hp();
  const int index = ix++;
  constexpr size_t kFlagRegion = (size_t)kMaxRows * 32;  // flags of one (slot, rank): one per row, stride 32
  if (unfused() & 1) {
    const int n = T * hp.n_embd;
    if (R.sh->tp == 1 || !with_sums) add(R.x, partial, R.x, n, R.s);
    else {
      const int slot = index & 1;
      ar_add(R.x, partial, n, ar_data_ + ((size_t)slot * 2 + ri) * kArMax, ar_data_ + ((size_t)slot * 2 + (1 - ri)) * kArMax,
             ar_flags_ + ((size_t)slot * 2 + ri) * kFlagRegion, ar_flags_ + ((size_t)slot * 2 + (1 - ri)) * kFlagRegion, R.dstep,
             kNex, index, ar_err_, R.s);
    }
    float* hh = h ? h : R.m_out;  // m_out (T x E) is free after the sum
    rmsnorm(R.x, w, hh, hp.n_embd, T, hp.eps, R.s);
    quantize_q8_1(hh, R.xq, R.xd, hp.n_embd, T, R.s);
    return;
  }
  if (R.sh->tp == 1 || !with_sums) {
    sum_norm_q8(R.x, partial, hp.n_embd, T, nullptr, w, hp.eps, h, R.xq, R.xd, R.s, pf, pfb);
    return;
  }
  const int slot = index & 1;
  ArArgs a;
  a.host_mine = ar_data_ + ((size_t)slot * 2 + ri) * kArMax;
  a.host_other = ar_data_ + ((size_t)slot * 2 + (1 - ri)) * kArMax;
  a.flag_mine = ar_flags_ + ((size_t)slot * 2 + ri) * kFlagRegion;
  a.flag_other = ar_flags_ + ((size_t)slot * 2 + (1 - ri)) * kFlagRegion;
  a.dstep = R.dstep;
  a.n_ar = kNex;
  a.index = index;
  a.err = ar_err_;
  a.ef = ef_off() ? nullptr : R.ef;
  a.ef_first = ef_first_ ? 1 : 0;
  a.tprof = R.tprof;
  ef_first_ = false;
  sum_norm_q8(R.x, partial, hp.n_embd, T, &a, w, hp.eps, h, R.xq, R.xd, R.s, pdl_sum() ? nullptr : pf, pdl_sum() ? 0 : pfb);
  if (pdl_sum()) pdl_once() = true;
}

void Decoder::candidates(int ri, const float* logits, int rows, int rows_per_seq, bool draft, CandRow* out, int out_stride,
                         int& ix, bool with_sums) {
  Rank& R = r_[ri];
  const CandMailbox* mb = (R.sh->tp == 2 && with_sums) ? &mb_ : nullptr;
  const bool sub = draft && R.sh->draft_n > 0;  // drafts over the draft vocabulary
  // per-slot sampling parameters (sp_s): the first stage keeps kCand, each row its own top-k of that list
  sample_candidates(logits, rows, sub ? R.sh->draft_n : R.sh->vocab_n, R.sh->vocab0, kCand, draft, sp_, out, mb, ri, R.dstep, kNex,
                    ix++, R.s, sub ? R.sh->draft_ids : nullptr, R.sp_s, R.bslot, rows_per_seq, out_stride);
}

void Decoder::upload_inputs(Rank& R) {
  CK(cudaMemcpyAsync(R.dtok, R.hin, kMaxRows * sizeof(int), cudaMemcpyHostToDevice, R.s));
  CK(cudaMemcpyAsync(R.dpos, R.hin + kMaxRows, kMaxSeq * sizeof(int), cudaMemcpyHostToDevice, R.s));
}

// Attention over B batch sequences of T rows; caches through tb (per slot).
void Decoder::attn_layer(int ri, const Layer& L, const SeqTab& tb, int T, int B, int& ix, bool with_sums) {
  Rank& R = r_[ri];
  const Shard& sh = *R.sh;
  const Hparams& hp = m_.hp();
  cudaStream_t s = R.s;
  const int rows = B * T;
  const float theta_scale = powf(hp.rope_base, -2.0f / hp.rope_dims);
  {
    cudaStream_t b = fork(ri);
    qgemv(L.wk, R.xq, R.xd, R.k, rows, b);
    qgemv(L.wv, R.xq, R.xd, R.v, rows, b);
  }
  qgemv(L.wq, R.xq, R.xd, R.qg, rows, s);
  join(ri);
  mk(ri, "attn.qkv");
  attn_prep_b(R.qg, R.k, R.v, L.q_norm, L.k_norm, R.qn, tb, B, R.dpos, T, hp.eps, theta_scale, sh.qh, sh.kvh, kv_q8_, s,
              pf_mid() ? L.wo.buf : nullptr, pf_mid() ? std::min(L.wo.bytes, pf_budget()) : 0);
  mk(ri, "attn.prep");
  if (unfused() & 16) {
    attn_decode_b(R.qn, R.qg, tb, B, R.o, nullptr, nullptr, R.dpos, T, 1.0f / sqrtf((float)hp.head_dim), sh.qh, sh.kvh, kv_q8_, s);
    quantize_q8_1(R.o, R.xq, R.xd, sh.qh * hp.head_dim, rows, s);
  } else
  attn_decode_b(R.qn, R.qg, tb, B, nullptr, R.xq, R.xd, R.dpos, T, 1.0f / sqrtf((float)hp.head_dim), sh.qh, sh.kvh, kv_q8_, s);
  mk(ri, "attn.decode");
  qgemv(L.wo, R.xq, R.xd, R.m_out, rows, s);
  mk(ri, "attn.o");
  sum_norm(ri, R.m_out, rows, ix, with_sums, L.post_norm, nullptr, &L.ffn_gate);
  mk(ri, "sum.attn");
}

void Decoder::ffn(int ri, const Layer& L, int T, int& ix, bool with_sums, const float* next_w, float* next_h, const QMat* next) {
  Rank& R = r_[ri];
  const Shard& sh = *R.sh;
  cudaStream_t s = R.s;
  qgemv(L.ffn_up, R.xq, R.xd, R.fu, T, fork(ri));
  qgemv(L.ffn_gate, R.xq, R.xd, R.fg, T, s);
  join(ri);
  mk(ri, "ffn.gate+up");
  if (unfused() & 8) { swiglu(R.fg, R.fu, R.act, T * sh.ff, s); quantize_q8_1(R.act, R.xq, R.xd, sh.ff, T, s); }
  else swiglu_q8(R.fg, R.fu, R.xq, R.xd, T * sh.ff, s);
  mk(ri, "ffn.swiglu");
  qgemv(L.ffn_down, R.xq, R.xd, R.m_out, T, s);
  mk(ri, "ffn.down");
  sum_norm(ri, R.m_out, T, ix, with_sums, next_w, next_h, next);
  mk(ri, "sum.ffn");
}

// Target pass over B batch sequences of T tokens each (dtok rows b * T + t, positions dpos[b]; caches and states of slot
// bslot[b]). snaps: keep the GDN state after every token (verify). set_plane: the next pass reads the final state.
// Writes hfin (final normed hidden) and logits, rows b * T + t.
void Decoder::forward(int ri, int T, int B, bool snaps, bool set_plane, int& ix, bool with_sums) {
  Rank& R = r_[ri];
  const Shard& sh = *R.sh;
  const Hparams& hp = m_.hp();
  const int E = hp.n_embd, D = hp.ssm_dim;
  const int rows = B * T;
  const float eps = hp.eps;
  cudaStream_t s = R.s;
  // the first card embeds the tokens; a later pipeline stage receives the residual stream (and the positions and GDN
  // planes of the pass) from the card before it
  if (sh.first) get_rows((uint32_t)m_.tok_embd_type, R.sh->embd, m_.tok_embd_row_bytes, R.dtok, rows, R.x, E, s);
  else if (with_sums) pp_recv(ri, T, B);
  ef_first_ = true;
  const float* w0 = sh.layers[sh.l0].attn_norm;
  if (unfused() & 1) { rmsnorm(R.x, w0, R.h, E, rows, eps, s); quantize_q8_1(R.h, R.xq, R.xd, E, rows, s); }
  else rmsnorm_q8(R.x, w0, R.h, R.xq, R.xd, E, rows, eps, s);
  mk(ri, "embed");
  int ig = 0, ia = 0;  // this card's GDN states / KV caches, in layer order
  for (int il = sh.l0; il < sh.l1; il++) {
    const Layer& L = sh.layers[il];
    if (!L.attn) {
      const int C = sh.conv_channels(), H = sh.vh, KH = sh.kh;
      {
        cudaStream_t b = fork(ri);
        gemv_bf16_pair(L.alpha, L.beta, R.h, R.ab, R.ab + rows * H, H, E, rows, b);
        qgemv(L.gate, R.xq, R.xd, R.z, rows, b);
      }
      qgemv(L.qkv, R.xq, R.xd, R.qkv, rows, s);
      join(ri);
      mk(ri, "gdn.qkv+z+ab");
      // (Q27_UNFUSED bit 2, the separate conv / norm / gate kernels, has no batched form: the fused kernel always runs)
      gdn_conv_l2_b(R.qkv, L.conv_w, tab_gdn(R, ig, false), B, R.conv, C, T, snaps, 2 * KH, eps, R.ab, R.ab + rows * H, L.ssm_a,
                    L.dt_bias, R.g, R.beta, H, s, pf_mid() ? L.ssm_out.buf : nullptr,
                    pf_mid() ? std::min(L.ssm_out.bytes, pf_budget()) : 0);
      mk(ri, "gdn.conv");
      gdn_step_b(R.conv, R.conv + KH * D, R.conv + 2 * KH * D, C, R.g, R.beta, tab_gdn(R, ig, true), B, R.o, H, KH, T,
                 1.0f / sqrtf((float)D), snaps, s);
      mk(ri, "gdn.step");
      if (unfused() & 4) { gated_rmsnorm(R.o, L.ssm_norm, R.z, R.y, D, rows * H, eps, s); quantize_q8_1(R.y, R.xq, R.xd, H * D, rows, s); }
      else gated_rmsnorm_q8(R.o, L.ssm_norm, R.z, R.xq, R.xd, rows * H, eps, s);
      mk(ri, "gdn.gnorm");
      qgemv(L.ssm_out, R.xq, R.xd, R.m_out, rows, s);
      mk(ri, "gdn.out");
      sum_norm(ri, R.m_out, rows, ix, with_sums, L.post_norm, nullptr, &L.ffn_gate);
      mk(ri, "sum.gdn");
      ig++;
    } else {
      attn_layer(ri, L, tab_attn(R, ia), T, B, ix, with_sums);
      ia++;
    }
    const bool last = il + 1 == hp.n_layer;
    if (!last && il + 1 == sh.l1) {  // pipeline: the next layer is on the next card, which normalizes x again
      ffn(ri, L, rows, ix, with_sums, sh.next_norm, nullptr, nullptr);
      continue;
    }
    const Layer* N = last ? nullptr : &sh.layers[il + 1];
    ffn(ri, L, rows, ix, with_sums, last ? sh.output_norm : N->attn_norm, last ? R.hfin : (N->attn ? nullptr : R.h),
        last ? &sh.output : (N->attn ? &N->wq : &N->qkv));
  }
  // before set_plane: the next stage reads the planes this pass read. A tensor-parallel stage has the same x on both
  // cards (after the last sum): its rank 0 sends it.
  if (!sh.last && with_sums && sh.tp_rank == 0) pp_send(ri, T, B);
  if (set_plane) set_planes_b(R.bslot, B, R.plane_s, T - 1, s);
  if (sh.last) {
    qgemv(sh.output, R.xq, R.xd, R.logits, rows, s);
    mk(ri, "output");
  }
}

// MTP pass over B batch sequences of T rows: tokens dtok at dpos, hidden inputs hrows. Writes mtp_h and (if logits)
// logits.
void Decoder::mtp_forward(int ri, int T, int B, bool logits, int& ix, bool with_sums) {
  Rank& R = r_[ri];
  const Shard& sh = *R.sh;
  const Hparams& hp = m_.hp();
  const int E = hp.n_embd;
  const int rows = B * T;
  cudaStream_t s = R.s;
  get_rows((uint32_t)m_.tok_embd_type, R.sh->embd, m_.tok_embd_row_bytes, R.dtok, rows, R.x, E, s);
  ef_first_ = true;
  rmsnorm(R.x, sh.enorm, R.cat, E, rows, hp.eps, s, 2 * E);           // cat[t][0:E]   = enorm(e)
  rmsnorm(R.hrows, sh.hnorm, R.cat + E, E, rows, hp.eps, s, 2 * E);   // cat[t][E:2E]  = hnorm(h)
  quantize_q8_1(R.cat, R.xq, R.xd, 2 * E, rows, s);
  mk(ri, "mtp.in");
  qgemv(sh.eh_proj, R.xq, R.xd, R.x, rows, s);
  mk(ri, "mtp.eh");
  rmsnorm_q8(R.x, sh.mtp.attn_norm, nullptr, R.xq, R.xd, E, rows, hp.eps, s);
  mk(ri, "mtp.norm");
  attn_layer(ri, sh.mtp, tab_mtp(R), T, B, ix, with_sums);
  const QMat& head = sh.draft_n ? sh.draft_out : sh.output;  // draft logits: the draft vocabulary if set
  ffn(ri, sh.mtp, rows, ix, with_sums, sh.shared_head_norm, R.mtp_h, logits ? &head : nullptr);
  if (logits) { qgemv(head, R.xq, R.xd, R.logits, rows, s); mk(ri, "mtp.head"); }
}

void Decoder::enqueue(int ri, Kind kind, int B, bool with_sums) {
  Rank& R = r_[ri];
  const int E = m_.hp().n_embd;
  cudaStream_t s = R.s;
  St* st = (St*)R.st_s;  // per-slot states; batch sequence b uses st[bslot[b]]
  // Pipeline split: the last card drafts, samples and accepts; the other cards only run their layers of the target
  // passes. Without it every card runs everything (both flags true).
  const Shard& sh = *R.sh;
  int* host_emit = ri == (m_.pp() ? (int)r_.size() - 1 : 0) ? emit_host_ : nullptr;
  int ix = 0;
  ph_ = "";
  mk(ri, "start");
  // the slots of this pass (the host writes hb before each launch; a captured graph copies it at launch time)
  CK(cudaMemcpyAsync(R.bslot, R.hb, kMaxSeq * sizeof(int), cudaMemcpyHostToDevice, s));
  const int tb = 32;  // threads of the per-sequence kernels (B <= kMaxSeq)
  auto drafts = [&]() {
    ph_ = "D.";
    launch_k(k_prep_drafts, 1, tb, 0, s, (const St*)st, (const int*)R.bslot, B, R.dtok, R.dpos);
    launch_k(k_copy_pend, dim3((E + 255) / 256, B), 256, 0, s, R.hrows, (const float*)R.pend_s, E, (const int*)R.bslot);
    for (int j = 0; j < kDrafts; j++) {
      mtp_forward(ri, 1, B, true, ix, with_sums);
      candidates(ri, R.logits, B, 1, true, R.qc + j, kDrafts, ix, with_sums);
      mk(ri, "cand");
      launch_k(k_sample_drafts, 1, tb, 0, s, (const CandRow*)R.qc, st, (const int*)R.bslot, B, (const SampleParams*)R.sp_s, j);
      mk(ri, "sample");
      if (j + 1 < kDrafts) {
        launch_k(k_next_draft, 1, tb, 0, s, (const St*)st, (const int*)R.bslot, B, j, R.dtok, R.dpos);
        launch_k(k_copy, (B * E + 255) / 256, 256, 0, s, R.hrows, (const float*)R.mtp_h, B * E);
      }
    }
  };
  switch (kind) {
    case kT1: case kT4: {  // B > 1: test passes (step_batch)
      const int T = kind == kT1 ? 1 : 4;
      upload_inputs(R);
      forward(ri, T, B, false, true, ix, with_sums);
      break;
    }
    case kM1: case kM4: {
      if (!sh.last) break;
      const int T = kind == kM1 ? 1 : 4;
      upload_inputs(R);
      launch_k(k_rows, dim3((E + 255) / 256, 1), 256, 0, s, R.hrows, R.pend_s, (const float*)R.hfin, T, E, (const St*)nullptr,
               (const int*)R.bslot);
      mtp_forward(ri, T, 1, false, ix, with_sums);
      break;
    }
    case kFirst: {
      if (!sh.last) break;
      candidates(ri, R.logits, B, 1, false, R.pc, 1, ix, with_sums);
      launch_k(k_sample_first, 1, tb, 0, s, (const CandRow*)R.pc, st, (const int*)R.bslot, B, (const SampleParams*)R.sp_s);
      launch_k(k_first, 1, tb, 0, s, st, (const int*)R.bslot, B, host_emit);
      launch_k(k_finish, 1, tb, 0, s, st, (const int*)R.bslot, B);
      break;
    }
    // A step drafts first (MTP passes, or the lookup tokens from the host), so the host can choose the drafts of
    // each step after it has seen the tokens of the step before. Drafts and acceptance share the RNG counter of
    // the step with different salts (independent draws). Every per-sequence value comes from the slot's state, so
    // consecutive steps may batch different slots.
    case kStep: case kLook: {
      if (!sh.last) {  // pipeline stage: the verify pass over this card's layers
        if (sh.first && with_sums) pp_recv_in(ri, B);  // tokens, positions and planes from the last card
        ph_ = "V.";
        forward(ri, 4, B, true, false, ix, with_sums);
        ph_ = "";
        break;
      }
      if (kind == kStep) drafts();
      else {
        ph_ = "L.";
        CK(cudaMemcpyAsync(R.dlook, R.hlook, kDrafts * sizeof(int), cudaMemcpyHostToDevice, s));
        launch_k(k_set_look, 1, 1, 0, s, st, (const int*)R.bslot, R.qc, (const int*)R.dlook);
        mk(ri, "set");
      }
      launch_k(k_prep_verify, 1, tb, 0, s, st, (const int*)R.bslot, B, R.dtok, R.dpos);
      if (m_.pp() && !sh.first && with_sums) pp_send_in(ri, B);  // the verify inputs to card 0
      ph_ = "V.";
      forward(ri, 4, B, true, false, ix, with_sums);
      ph_ = "S.";
      candidates(ri, R.logits, 4 * B, 4, false, R.pc, 1, ix, with_sums);
      mk(ri, "cand");
      launch_k(k_accept, 1, tb, 0, s, st, (const int*)R.bslot, B, (const CandRow*)R.pc, (const CandRow*)R.qc,
               (const SampleParams*)R.sp_s, R.plane_s, host_emit, (int)accept_block_on());
      launch_k(k_rows, dim3((E + 255) / 256, B), 256, 0, s, R.hrows, R.pend_s, (const float*)R.hfin, 4, E, (const St*)st,
               (const int*)R.bslot);
      mk(ri, "accept");
      ph_ = "C.";
      mtp_forward(ri, 4, B, false, ix, with_sums);
      launch_k(k_advance, 1, tb, 0, s, st, (const int*)R.bslot, B);
      launch_k(k_finish, 1, tb, 0, s, st, (const int*)R.bslot, B);
      ph_ = "";
      mk(ri, "end");
      break;
    }
    default: break;
  }
  if (ix > kNex) throw std::runtime_error("too many exchanges in one graph");
  if ((m_.tp() == 2 || m_.pp()) && with_sums) inc_counter(R.dstep, s);
  CK(cudaGetLastError());
}

// ---- pipeline split messages (see k_pp_send). Channel c < n_stages-1: stage c -> stage c+1 (sent by the stage's
// tensor-parallel rank 0); channel n_cards-1: last card -> the first stage (every card of it reads the message).
void Decoder::pp_send(int ri, int T, int B) {
  Rank& R = r_[ri];
  const int c = R.sh->stage;
  launch_k(k_pp_send, 1, 1024, 0, R.s, (const float*)R.x, B * T * m_.hp().n_embd, (const int*)nullptr, (const int*)R.dpos,
           (const int*)R.plane_s, (const int*)R.bslot, B, pp_data_ + (size_t)c * kPpSlot, pp_flags_ + c * 32, (const int*)R.dstep);
}
void Decoder::pp_recv(int ri, int T, int B) {
  Rank& R = r_[ri];
  const int c = R.sh->stage - 1;
  launch_k(k_pp_recv, 1, 1024, 0, R.s, R.x, B * T * m_.hp().n_embd, (int*)nullptr, R.dpos, R.plane_s, (const int*)R.bslot, B,
           (const float*)(pp_data_ + (size_t)c * kPpSlot), (const int*)(pp_flags_ + c * 32), (const int*)R.dstep, pp_err_);
}
void Decoder::pp_send_in(int ri, int B) {
  Rank& R = r_[ri];
  const int c = (int)r_.size() - 1;
  launch_k(k_pp_send, 1, 1024, 0, R.s, (const float*)nullptr, 0, (const int*)R.dtok, (const int*)R.dpos, (const int*)R.plane_s,
           (const int*)R.bslot, B, pp_data_ + (size_t)c * kPpSlot, pp_flags_ + c * 32, (const int*)R.dstep);
}
void Decoder::pp_recv_in(int ri, int B) {
  Rank& R = r_[ri];
  const int c = (int)r_.size() - 1;
  launch_k(k_pp_recv, 1, 1024, 0, R.s, (float*)nullptr, 0, R.dtok, R.dpos, R.plane_s, (const int*)R.bslot, B,
           (const float*)(pp_data_ + (size_t)c * kPpSlot), (const int*)(pp_flags_ + c * 32), (const int*)R.dstep, pp_err_);
}

// After speculative steps the non-last cards still hold the GDN plane of the last verify they ran (the last card
// accepted afterwards): copy the last card's plane of the current slot to them before anything else reads it.
void Decoder::pp_sync_planes() {
  if (!m_.pp() || !S().pp_stale) return;
  S().pp_stale = false;
  Rank& L = r_.back();
  CK(cudaSetDevice(L.sh->dev));
  int plane = 0;
  CK(cudaStreamSynchronize(L.s));
  CK(cudaMemcpy(&plane, L.dplane, sizeof(int), cudaMemcpyDeviceToHost));
  for (size_t ri = 0; ri + 1 < r_.size(); ri++) {
    CK(cudaSetDevice(r_[ri].sh->dev));
    set_int(r_[ri].dplane, plane, r_[ri].s);
    CK(cudaStreamSynchronize(r_[ri].s));
  }
}

void Decoder::warmup() {
  // One eager pass of every graph kind (and of the step for every batch size) without cross-card exchanges sizes
  // every lazy workspace before any capture. Then the states are cleared.
  const int cur = cur_;
  for (int k = 0; k < kKinds; k++)
    for (int B = 1; B <= (k == kStep || k == kT1 || k == kT4 ? n_slots() : 1); B++)
      for (int ri = 0; ri < (int)r_.size(); ri++) {
        Rank& R = r_[ri];
        CK(cudaSetDevice(R.sh->dev));
        for (int i = 0; i < kMaxRows + kMaxSeq; i++) R.hin[i] = 0;
        for (int b = 0; b < kMaxSeq; b++) R.hb[b] = b < B ? b : 0;
        enqueue(ri, (Kind)k, B, false);
        CK(cudaStreamSynchronize(R.s));
      }
  // one prefill pass without exchanges: loads the prefill kernels (lazy module loading can take longer than
  // the exchange timeout) and sizes their workspaces
  {
    select(0);
    std::vector<int> toks(32, 0);
    S().pos = 0;
    if (m_.pp()) prefill_batch_pp(toks.data(), 32, true, false, false);
    else prefill_batch(toks.data(), 32, true, false, false);
    S().pos = 0;
  }
  for (int s = 0; s < n_slots(); s++) reset_slot(s);
  select(cur);
  warm_ = true;
}


void Decoder::run(Kind k, int B) {
  if (!warm_) warmup();
  if (B < 1 || B > n_slots() || (B > 1 && k != kStep && k != kT1 && k != kT4)) throw std::runtime_error("Decoder::run: bad batch");
  GapProf& gp = gapprof();
  const bool gap = gp.on && (k == kStep || k == kLook) && r_.size() <= 2 && B == 1;
  std::chrono::steady_clock::time_point tw0, tw1;
  if (gap) {
    tw0 = std::chrono::steady_clock::now();
    if (gp.have_last) gp.between += std::chrono::duration<double, std::micro>(tw0 - gp.last_end).count();
  }
  for (int ri = 0; ri < (int)r_.size(); ri++) {
    Rank& R = r_[ri];
    CK(cudaSetDevice(R.sh->dev));
    if (use_graph && !R.graph[k][B - 1]) {
      cudaGraph_t g;
      CK(cudaStreamBeginCapture(R.s, cudaStreamCaptureModeThreadLocal));
      if (B == 1) R.prof_a[k] = prof::next_slot();
      enqueue(ri, k, B, true);
      if (B == 1) R.prof_b[k] = prof::next_slot();
      CK(cudaStreamEndCapture(R.s, &g));
      CK(cudaGraphInstantiate(&R.graph[k][B - 1], g, 0));
      CK(cudaGraphDestroy(g));
    }
  }
  for (int ri = 0; ri < (int)r_.size(); ri++) {
    Rank& R = r_[ri];
    CK(cudaSetDevice(R.sh->dev));
    if (gap) {
      if (!gp.e[ri][0]) { CK(cudaEventCreate(&gp.e[ri][0])); CK(cudaEventCreate(&gp.e[ri][1])); }
      CK(cudaEventRecord(gp.e[ri][0], R.s));
    }
    if (R.graph[k][B - 1]) CK(cudaGraphLaunch(R.graph[k][B - 1], R.s));
    else enqueue(ri, k, B, true);
    if (gap) CK(cudaEventRecord(gp.e[ri][1], R.s));
    cudaStreamQuery(R.s);  // push the work out of the WDDM queue so the peer can meet it
  }
  if (gap) tw1 = std::chrono::steady_clock::now();
  for (auto& R : r_) { CK(cudaSetDevice(R.sh->dev)); CK(cudaStreamSynchronize(R.s)); }
  if (gap) {
    const auto tw2 = std::chrono::steady_clock::now();
    gp.n++;
    gp.wall += std::chrono::duration<double, std::micro>(tw2 - tw0).count();
    gp.launch += std::chrono::duration<double, std::micro>(tw1 - tw0).count();
    for (size_t ri = 0; ri < r_.size(); ri++) {
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, gp.e[ri][0], gp.e[ri][1]));
      gp.gpu[ri] += ms * 1000.0;
    }
    gp.last_end = tw2;
    gp.have_last = true;
  }
  if (ar_err_ && *ar_err_) throw std::runtime_error("cross-card exchange timed out");
  if (pp_err_ && *pp_err_) throw std::runtime_error("pipeline exchange between the cards timed out");
  if (prof::on() && (k == kStep || k == kLook) && B == 1)
    for (auto& R : r_) { CK(cudaSetDevice(R.sh->dev)); prof::collect(R.prof_a[k], R.prof_b[k]); }
}
static bool branches() {
  static const bool v = [] { const char* e = getenv("Q27_BRANCH"); return !(e && e[0] == '0'); }();
  return v;
}
cudaStream_t Decoder::fork(int ri) {
  Rank& R = r_[ri];
  if (!branches()) return R.s;
  CK(cudaEventRecord(R.ev_fork, R.s));
  CK(cudaStreamWaitEvent(R.s2, R.ev_fork, 0));
  return R.s2;
}
void Decoder::join(int ri) {
  Rank& R = r_[ri];
  if (!branches()) return;
  CK(cudaEventRecord(R.ev_join, R.s2));
  CK(cudaStreamWaitEvent(R.s, R.ev_join, 0));
}
void Decoder::mk(int ri, const char* what) {
  if (prof::on()) prof::mark(r_[ri].s, (ph_ + what).c_str());
}

void Decoder::step(const int* tokens, int T, int pos) {
  if (T != 1 && T != 4) throw std::runtime_error("step: T must be 1 or 4");
  if (pos + T > S().n_ctx) throw std::runtime_error("context full");
  if (!warm_) warmup();
  pp_sync_planes();
  for (auto& R : r_) {
    for (int i = 0; i < kMaxT; i++) R.hin[i] = i < T ? tokens[i] : 0;
    R.hin[kMaxRows] = pos;
    R.hb[0] = cur_;
  }
  run(T == 1 ? kT1 : kT4);
}

void Decoder::step_batch(const int* slots, int B, const int* tokens, int T, const int* pos) {
  if (T != 1 && T != 4) throw std::runtime_error("step_batch: T must be 1 or 4");
  if (B < 1 || B > n_slots()) throw std::runtime_error("step_batch: bad batch size");
  if (!warm_) warmup();
  for (int b = 0; b < B; b++) {
    if (pos[b] + T > hs_[slots[b]].n_ctx) throw std::runtime_error("context full");
    if (m_.pp() && hs_[slots[b]].pp_stale) throw std::runtime_error("step_batch: slot after spec steps (pipeline split)");
  }
  for (auto& R : r_) {
    for (int i = 0; i < kMaxRows; i++) R.hin[i] = i < B * T ? tokens[i] : 0;
    for (int b = 0; b < kMaxSeq; b++) {
      R.hin[kMaxRows + b] = b < B ? pos[b] : 0;
      R.hb[b] = b < B ? slots[b] : 0;
    }
  }
  run(T == 1 ? kT1 : kT4, B);
  for (int b = 0; b < B; b++) hs_[slots[b]].last_n = 0;
}

void Decoder::logits_to_host(float* out, int t) {
  for (auto& R : r_) {
    if (R.sh->vocab_n == 0) continue;  // pipeline stage without the output layer
    CK(cudaSetDevice(R.sh->dev));
    CK(cudaMemcpy(out + R.sh->vocab0, R.logits + (size_t)t * R.sh->vocab_n, sizeof(float) * R.sh->vocab_n,
                  cudaMemcpyDeviceToHost));
  }
}

void Decoder::feed(const int* tokens, int n) {
  if (n < 1) return;
  S().last_n = 0;
  if (S().pos + n + 2 * kMaxT > S().n_ctx) throw std::runtime_error("context full");
  if (!warm_) warmup();
  pp_sync_planes();
  // Target pass, then the MTP pass over the same tokens (each MTP row pairs token p with the target
  // hidden of p-1). The last passes have one token, so the logits row 0 belongs to the last token.
  int p = 0;
  while (p < n) {
    const int T = (n - p > kMaxT) ? kMaxT : 1;
    for (auto& R : r_) {
      for (int i = 0; i < kMaxT; i++) R.hin[i] = i < T ? tokens[p + i] : 0;
      R.hin[kMaxRows] = S().pos + p;
      R.hb[0] = cur_;
    }
    run(T == 1 ? kT1 : kT4);
    run(T == 1 ? kM1 : kM4);
    p += T;
  }
  S().pos += n;
}

// The sampling parameters live in device memory per slot (sp_s), so a change needs no new graphs.
int Decoder::start(const SampleParams& sp, int rng_start) {
  if (S().pos < 1) throw std::runtime_error("start: nothing fed");
  if (S().pos + 2 * kMaxT > S().n_ctx) throw std::runtime_error("context full");
  if (!warm_) warmup();
  if (sp.top_k > kCand || sp.draft_top_k > kCand) throw std::runtime_error("start: top_k above " + std::to_string(kCand));
  sp_ = sp;
  for (auto& R : r_) {
    CK(cudaSetDevice(R.sh->dev));
    DState h{};
    h.P = S().pos;
    h.counter = rng_start;
    CK(cudaMemcpy(R.st, &h, sizeof(h), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(R.sp_s + cur_, &sp, sizeof(sp), cudaMemcpyHostToDevice));
    R.hb[0] = cur_;
  }
  run(kFirst);
  S().last_n = 1;
  S().row0 = 0;
  return emit_host_[1];
}

int Decoder::begin(const std::vector<int>& prompt, const SampleParams& sp) {
  if (prompt.empty()) throw std::runtime_error("empty prompt");
  if (!warm_) warmup();
  reset();
  prefill(prompt.data(), (int)prompt.size());
  return start(sp);
}

bool Decoder::kv_q8_from_env() {
  const char* e = getenv("Q27_KV");  // default q8_0 (user decision 2026-10-06); Q27_KV=f16 for f16
  if (!e || !*e) return true;
  std::string s(e);
  for (char& ch : s) ch = (char)tolower((unsigned char)ch);
  if (s == "q8_0" || s == "q8") return true;
  if (s == "f16" || s == "fp16") return false;
  throw std::runtime_error("Q27_KV=" + std::string(e) + ": use q8_0 (default) or f16");
}

size_t Decoder::kv_bytes_per_token_card(const Model& m, int card, bool kv_q8) {
  const Hparams& hp = m.hp();
  const Shard& sh = m.shards[card];
  int n_attn = 0;
  for (int il = sh.l0; il < sh.l1; il++) n_attn += hp.is_attn(il);
  return (size_t)(n_attn + (sh.last ? 1 : 0)) * 2 * kv_cache_bytes(sh.kvh, 1, kv_q8);
}

size_t Decoder::kv_bytes_per_token(const Model& m, bool kv_q8) {
  size_t b = 0;
  for (int c = 0; c < m.n_cards(); c++) b = std::max(b, kv_bytes_per_token_card(m, c, kv_q8));
  return b;
}

size_t Decoder::fixed_bytes(const Model& m, int card) {
  const Hparams& hp = m.hp();
  const Shard& sh = m.shards[card];
  int n_gdn = 0;
  for (int il = sh.l0; il < sh.l1; il++) n_gdn += !hp.is_attn(il);
  const size_t states = (size_t)n_gdn * 4 * ((size_t)sh.conv_channels() * (hp.conv_k - 1) + (size_t)sh.vh * hp.ssm_dim * hp.ssm_dim) * 4;
  return states + ((size_t)96 << 20);  // + activations, logits, workspaces, graphs
}

std::vector<int> Decoder::fit_slots(const Model& m, const std::vector<size_t>& reserve, bool kv_q8, int n_slots, int sub_ctx,
                                    int main_ctx) {
  if (n_slots < 1 || n_slots > kMaxSeq) throw std::runtime_error("fit_slots: 1 to " + std::to_string(kMaxSeq) + " slots");
  // rows of KV cache that fit on every card after the fixed part and the GDN states of every slot
  long long rows = 1LL << 40;
  for (int r = 0; r < m.n_cards(); r++) {
    const size_t per_tok = kv_bytes_per_token_card(m, r, kv_q8), fixed = fixed_bytes(m, r);
    const size_t states = fixed - ((size_t)96 << 20);  // per slot (fixed_bytes = states of one slot + 96 MB)
    CK(cudaSetDevice(m.shards[r].dev));
    size_t free_b, total_b;
    CK(cudaMemGetInfo(&free_b, &total_b));
    const long long avail = (long long)free_b - (long long)fixed - (long long)(n_slots - 1) * (long long)states -
                            (long long)(r < (int)reserve.size() ? reserve[r] : 0);
    if (per_tok > 0) rows = std::min(rows, avail / (long long)per_tok);
  }
  rows = std::max(0LL, rows);
  const long long ctx_train = m.hp().ctx_train;
  std::vector<int> ctx(n_slots);
  if (main_ctx > 0 && n_slots > 1) {  // a fixed first slot; the others share what is left
    const long long first = std::min<long long>({main_ctx, ctx_train, rows}) / 256 * 256;
    const long long rest = std::min(ctx_train, (rows - first) / (n_slots - 1)) / 256 * 256;
    ctx[0] = (int)first;
    for (int s = 1; s < n_slots; s++) ctx[s] = (int)rest;
    for (int c : ctx)
      if (c < 4096) throw std::runtime_error("not enough memory for " + std::to_string(n_slots) + " slots with a first slot of " +
                                             std::to_string(main_ctx) + " tokens");
    return ctx;
  }
  long long sub = std::min<long long>(sub_ctx, ctx_train);
  if (n_slots > 1 && rows - (n_slots - 1) * sub < sub) sub = rows / n_slots;  // short memory: equal shares
  sub = sub / 256 * 256;
  for (int s = 1; s < n_slots; s++) ctx[s] = (int)sub;
  ctx[0] = (int)(std::min(ctx_train, rows - (n_slots - 1) * sub) / 256 * 256);
  for (int c : ctx)
    if (c < 4096) throw std::runtime_error("not enough memory for " + std::to_string(n_slots) + " slots");
  return ctx;
}

int Decoder::fit_ctx(const Model& m, const std::vector<size_t>& reserve, bool kv_q8) {
  long long best = m.hp().ctx_train;
  for (int r = 0; r < m.n_cards(); r++) {
    const size_t per_tok = kv_bytes_per_token_card(m, r, kv_q8), fixed = fixed_bytes(m, r);
    CK(cudaSetDevice(m.shards[r].dev));
    size_t free_b, total_b;
    CK(cudaMemGetInfo(&free_b, &total_b));
    const long long avail = (long long)free_b - (long long)fixed - (long long)(r < (int)reserve.size() ? reserve[r] : 0);
    if (per_tok > 0) best = std::min(best, avail / (long long)per_tok);
  }
  return (int)std::max(0LL, best / 256 * 256);
}

void Decoder::draft_info(float* top1, float* pdraw) {
  Rank& R = m_.pp() ? r_.back() : r_[0];
  CK(cudaSetDevice(R.sh->dev));
  CandRow q[kDrafts];
  DState st;
  CK(cudaMemcpy(q, R.qc, sizeof(q), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&st, R.st, sizeof(st), cudaMemcpyDeviceToHost));
  for (int j = 0; j < kDrafts; j++) {
    top1[j] = q[j].n > 0 ? q[j].p[0] : 0.f;
    pdraw[j] = 0.f;
    for (int i = 0; i < q[j].n; i++) if (q[j].id[i] == st.d[j]) pdraw[j] = q[j].p[i];
  }
}

int Decoder::spec_step(int* out, const int* look) {
  if (S().pos + 2 * kMaxT > S().n_ctx) throw std::runtime_error("context full");
  if (look) {
    const int V = m_.hp().vocab;
    for (auto& R : r_)
      for (int j = 0; j < kDrafts; j++) R.hlook[j] = look[j] >= 0 && look[j] < V ? look[j] : 0;
  }
  for (auto& R : r_) R.hb[0] = cur_;
  run(look ? kLook : kStep);
  if (m_.pp()) S().pp_stale = true;
  const int n = emit_host_[0];
  for (int i = 0; i < n; i++) out[i] = emit_host_[1 + i];
  S().pos += n;
  S().last_n = n;
  S().row0 = 0;
  return n;
}

void Decoder::spec_step_batch(const int* slots, int B, int (*out)[kMaxT], int* n) {
  if (B < 1 || B > n_slots()) throw std::runtime_error("spec_step_batch: bad batch size");
  for (int b = 0; b < B; b++) {
    const int s = slots[b];
    if (s < 0 || s >= n_slots()) throw std::runtime_error("spec_step_batch: no slot " + std::to_string(s));
    for (int c = 0; c < b; c++)
      if (slots[c] == s) throw std::runtime_error("spec_step_batch: slot twice in one batch");
    if (hs_[s].pos + 2 * kMaxT > hs_[s].n_ctx) throw std::runtime_error("context full");
    if (hs_[s].last_n < 1) throw std::runtime_error("spec_step_batch: slot not started");
  }
  for (auto& R : r_)
    for (int b = 0; b < kMaxSeq; b++) R.hb[b] = b < B ? slots[b] : 0;
  run(kStep, B);
  for (int b = 0; b < B; b++) {
    SlotHost& h = hs_[slots[b]];
    const int k = emit_host_[8 * b];
    n[b] = k;
    for (int i = 0; i < k; i++) out[b][i] = emit_host_[8 * b + 1 + i];
    h.pos += k;
    h.last_n = k;
    h.row0 = b * kMaxT;
    if (m_.pp()) h.pp_stale = true;
  }
}


// ---------------------------------------------------------------- prefill (batched prompt reading)
void Decoder::prefill_alloc() {
  const Hparams& hp = m_.hp();
  const int E = hp.n_embd, MB = pmb_;
  pr_.resize(r_.size());
  for (int ri = 0; ri < (int)r_.size(); ri++) {
    Rank& R = r_[ri];
    PRank& P = pr_[ri];
    const Shard& sh = *R.sh;
    CK(cudaSetDevice(sh.dev));
    P.tok = alloc<int>(R, MB);
    CK(cudaHostAlloc(&P.htok, (MB + 4) * sizeof(int), cudaHostAllocDefault));
    P.x = alloc<float>(R, (size_t)MB * E); P.h = alloc<float>(R, (size_t)MB * E);
    P.m_out = alloc<float>(R, (size_t)MB * E);
    if (sh.last) {  // final hidden rows and the MTP pass: the last card only (every card without a pipeline split)
      P.hfin = alloc<float>(R, (size_t)MB * E); P.hrows = alloc<float>(R, (size_t)MB * E);
      P.cat = alloc<float>(R, (size_t)MB * 2 * E);
    }
    P.qkv = alloc<float>(R, (size_t)MB * sh.conv_channels()); P.z = alloc<float>(R, (size_t)MB * sh.vh * hp.ssm_dim);
    P.ab = alloc<float>(R, (size_t)2 * MB * sh.vh); P.g = alloc<float>(R, (size_t)MB * sh.vh); P.beta = alloc<float>(R, (size_t)MB * sh.vh);
    P.conv = alloc<float>(R, (size_t)MB * sh.conv_channels());
    P.o = alloc<float>(R, (size_t)MB * std::max(sh.vh * hp.ssm_dim, sh.qh * hp.head_dim));
    P.fg = alloc<float>(R, (size_t)MB * sh.ff); P.fu = alloc<float>(R, (size_t)MB * sh.ff);
    P.qg = alloc<float>(R, (size_t)MB * 2 * sh.qh * hp.head_dim);
    P.k = alloc<float>(R, (size_t)MB * sh.kvh * hp.head_dim); P.v = alloc<float>(R, (size_t)MB * sh.kvh * hp.head_dim);
    P.qn = alloc<float>(R, (size_t)MB * sh.qh * hp.head_dim);
    const int kmax = std::max({2 * E, sh.ff, sh.vh * hp.ssm_dim, sh.qh * hp.head_dim});
    P.xq = alloc<int8_t>(R, (size_t)MB * kmax); P.xd = alloc<float>(R, (size_t)MB * kmax / 32);
    P.xs = alloc<float>(R, (size_t)MB * kmax / 16);
  }
  if (m_.pp()) {  // the batch's residual stream between the cards
    CK(cudaHostAlloc(&pp_xfer_, sizeof(float) * (size_t)MB * E, cudaHostAllocPortable));
    for (auto& R : r_) {
      CK(cudaSetDevice(R.sh->dev));
      cudaEvent_t e;
      CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
      ev_pp_.push_back(e);
    }
    // pipelined prompt reading: two buffers per stage boundary; ev_sent_ lives on the sending card (the stage's
    // tensor-parallel rank 0), ev_recvd_ on the receiving one (an event is recorded on a stream of the device it was
    // created on)
    const int nb = m_.n_stages() - 1;
    pp_xf_.resize(nb);
    ev_sent_.resize(nb);
    ev_recvd_.resize(nb);
    for (int c = 0; c < nb; c++)
      for (int k = 0; k < 2; k++) {
        CK(cudaHostAlloc(&pp_xf_[c][k], sizeof(float) * (size_t)MB * E, cudaHostAllocPortable));
        CK(cudaSetDevice(r_[m_.stage_card(c)].sh->dev));
        CK(cudaEventCreateWithFlags(&ev_sent_[c][k], cudaEventDisableTiming));
        CK(cudaSetDevice(r_[m_.stage_card(c + 1)].sh->dev));
        CK(cudaEventCreateWithFlags(&ev_recvd_[c][k], cudaEventDisableTiming));
      }
  }
  if (m_.tp() == 2) {
    CK(cudaHostAlloc(&pex_data_, sizeof(__nv_bfloat16) * 2 * 2 * (size_t)MB * E, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&pex_flags_, sizeof(int) * 2 * 2 * (size_t)MB * 32, cudaHostAllocMapped | cudaHostAllocPortable));
    memset(pex_flags_, 0, sizeof(int) * 2 * 2 * (size_t)MB * 32);
  }
}

void Decoder::pf_sum(int ri, int M, bool exchange, const float* w, float* h) {
  Rank& R = r_[ri];
  PRank& P = pr_[ri];
  const Hparams& hp = m_.hp();
  const int E = hp.n_embd;
  if (R.sh->tp == 1 || !exchange) {
    sum_norm_rows(P.x, P.m_out, E, M, nullptr, w, hp.eps, h, P.xq, P.xd, P.xs, R.s);
    return;
  }
  const int token = ++P.token;  // both cards make the same sequence of exchanges
  const int slot = token & 1;
  PfExchange ex;
  ex.mine = pex_data_ + ((size_t)slot * 2 + ri) * pmb_ * E;
  ex.other = pex_data_ + ((size_t)slot * 2 + (1 - ri)) * pmb_ * E;
  ex.flag_mine = pex_flags_ + ((size_t)slot * 2 + ri) * pmb_ * 32;
  ex.flag_other = pex_flags_ + ((size_t)slot * 2 + (1 - ri)) * pmb_ * 32;
  ex.token = token;
  ex.err = ar_err_;
  sum_norm_rows(P.x, P.m_out, E, M, &ex, w, hp.eps, h, P.xq, P.xd, P.xs, R.s);
}

// One layer of the target model over M rows (x, and the q8_1 input of the layer in xq/xd/xs, are ready).
void Decoder::pf_layer(int ri, int il, int M, int& ig, int& ia, bool exchange) {
  Rank& R = r_[ri];
  PRank& P = pr_[ri];
  const Shard& sh = *R.sh;
  const Hparams& hp = m_.hp();
  const int E = hp.n_embd, D = hp.ssm_dim;
  const float eps = hp.eps;
  cudaStream_t s = R.s;
  const Layer& L = sh.layers[il];
  if (!L.attn) {
    const int C = sh.conv_channels(), H = sh.vh, KH = sh.kh;
    qgemm(L.qkv, P.xq, P.xd, P.xs, P.qkv, M, s);
    qgemm(L.gate, P.xq, P.xd, P.xs, P.z, M, s);
    bf16_pair_gemm(L.alpha, L.beta, P.h, P.ab, P.ab + (size_t)M * H, H, E, M, s);
    gdn_conv_prefill(P.qkv, L.conv_w, R.conv_st[ig], R.dplane, P.conv, C, M, 2 * KH, eps, P.ab, P.ab + (size_t)M * H, L.ssm_a,
                     L.dt_bias, P.g, P.beta, H, s);
    gdn_step(P.conv, P.conv + KH * D, P.conv + 2 * KH * D, C, P.g, P.beta, R.ssm_st[ig], R.dplane, P.o, H, KH, M,
             1.0f / sqrtf((float)D), false, s, true);
    gated_rmsnorm_q8(P.o, L.ssm_norm, P.z, P.xq, P.xd, M * H, eps, s, P.xs);
    qgemm(L.ssm_out, P.xq, P.xd, P.xs, P.m_out, M, s);
    ig++;
  } else {
    const float theta_scale = powf(hp.rope_base, -2.0f / hp.rope_dims);
    qgemm(L.wq, P.xq, P.xd, P.xs, P.qg, M, s);
    qgemm(L.wk, P.xq, P.xd, P.xs, P.k, M, s);
    qgemm(L.wv, P.xq, P.xd, P.xs, P.v, M, s);
    attn_prep(P.qg, P.k, P.v, L.q_norm, L.k_norm, P.qn, R.kc[ia], R.vc[ia], R.dpos, M, eps, theta_scale, sh.qh, sh.kvh, S().n_ctx,
              kv_q8_, s, nullptr, 0, rope_dev(ri, 0), R.ddelta);
    attn_prefill(P.qn, P.qg, R.kc[ia], R.vc[ia], P.o, R.dpos, M, 1.0f / sqrtf((float)hp.head_dim), sh.qh, sh.kvh, S().n_ctx, kv_q8_, s);
    quantize_q8_1(P.o, P.xq, P.xd, sh.qh * hp.head_dim, M, s, P.xs);
    qgemm(L.wo, P.xq, P.xd, P.xs, P.m_out, M, s);
    ia++;
  }
  pf_sum(ri, M, exchange, L.post_norm, nullptr);
  qgemm(L.ffn_gate, P.xq, P.xd, P.xs, P.fg, M, s);
  qgemm(L.ffn_up, P.xq, P.xd, P.xs, P.fu, M, s);
  swiglu_q8(P.fg, P.fu, P.xq, P.xd, M * sh.ff, s, P.xs);
  qgemm(L.ffn_down, P.xq, P.xd, P.xs, P.m_out, M, s);
  const bool last = il + 1 == hp.n_layer;
  if (!last && il + 1 == sh.l1) { pf_sum(ri, M, exchange, sh.next_norm, nullptr); return; }  // next layer: next card
  const Layer* N = last ? nullptr : &sh.layers[il + 1];
  pf_sum(ri, M, exchange, last ? sh.output_norm : N->attn_norm, last ? P.hfin : (N->attn ? nullptr : P.h));
}

// MTP block over the M rows of the batch: row t pairs token t with the target hidden of the token before it.
void Decoder::pf_mtp(int ri, int M, bool exchange) {
  Rank& R = r_[ri];
  PRank& P = pr_[ri];
  const Shard& sh = *R.sh;
  const Hparams& hp = m_.hp();
  const int E = hp.n_embd;
  const float eps = hp.eps;
  cudaStream_t s = R.s;
  CK(cudaMemcpyAsync(P.hrows, R.pend_h, sizeof(float) * E, cudaMemcpyDeviceToDevice, s));
  if (M > 1) CK(cudaMemcpyAsync(P.hrows + E, P.hfin, sizeof(float) * (size_t)(M - 1) * E, cudaMemcpyDeviceToDevice, s));
  CK(cudaMemcpyAsync(R.pend_h, P.hfin + (size_t)(M - 1) * E, sizeof(float) * E, cudaMemcpyDeviceToDevice, s));
  get_rows((uint32_t)m_.tok_embd_type, R.sh->embd, m_.tok_embd_row_bytes, P.tok, M, P.x, E, s, img_.empty() ? nullptr : img_[ri]);
  rmsnorm(P.x, sh.enorm, P.cat, E, M, eps, s, 2 * E);
  rmsnorm(P.hrows, sh.hnorm, P.cat + E, E, M, eps, s, 2 * E);
  quantize_q8_1(P.cat, P.xq, P.xd, 2 * E, M, s, P.xs);
  qgemm(sh.eh_proj, P.xq, P.xd, P.xs, P.x, M, s);
  rmsnorm_q8(P.x, sh.mtp.attn_norm, nullptr, P.xq, P.xd, E, M, eps, s, P.xs);
  const Layer& L = sh.mtp;
  const float theta_scale = powf(hp.rope_base, -2.0f / hp.rope_dims);
  qgemm(L.wq, P.xq, P.xd, P.xs, P.qg, M, s);
  qgemm(L.wk, P.xq, P.xd, P.xs, P.k, M, s);
  qgemm(L.wv, P.xq, P.xd, P.xs, P.v, M, s);
  attn_prep(P.qg, P.k, P.v, L.q_norm, L.k_norm, P.qn, R.mkc, R.mvc, R.dpos, M, eps, theta_scale, sh.qh, sh.kvh, S().n_ctx, kv_q8_, s,
            nullptr, 0, rope_dev(ri, 0), R.ddelta);
  attn_prefill(P.qn, P.qg, R.mkc, R.mvc, P.o, R.dpos, M, 1.0f / sqrtf((float)hp.head_dim), sh.qh, sh.kvh, S().n_ctx, kv_q8_, s);
  quantize_q8_1(P.o, P.xq, P.xd, sh.qh * hp.head_dim, M, s, P.xs);
  qgemm(L.wo, P.xq, P.xd, P.xs, P.m_out, M, s);
  pf_sum(ri, M, exchange, L.post_norm, nullptr);
  qgemm(L.ffn_gate, P.xq, P.xd, P.xs, P.fg, M, s);
  qgemm(L.ffn_up, P.xq, P.xd, P.xs, P.fu, M, s);
  swiglu_q8(P.fg, P.fu, P.xq, P.xd, M * sh.ff, s, P.xs);
  qgemm(L.ffn_down, P.xq, P.xd, P.xs, P.m_out, M, s);
  pf_sum(ri, M, exchange, sh.shared_head_norm, nullptr);
}

void Decoder::prefill_batch(const int* tokens, int M, bool last, bool all_logits, bool exchange) {
  const Hparams& hp = m_.hp();
  const int E = hp.n_embd;
  const int nr = (int)r_.size();
  for (int ri = 0; ri < nr; ri++) {
    Rank& R = r_[ri];
    PRank& P = pr_[ri];
    CK(cudaSetDevice(R.sh->dev));
    memcpy(P.htok, tokens, sizeof(int) * M);
    P.htok[M] = S().pos;
    CK(cudaMemcpyAsync(P.tok, P.htok, sizeof(int) * M, cudaMemcpyHostToDevice, R.s));
    CK(cudaMemcpyAsync(R.dpos, P.htok + M, sizeof(int), cudaMemcpyHostToDevice, R.s));
    upload_rope(ri, M);
    get_rows((uint32_t)m_.tok_embd_type, R.sh->embd, m_.tok_embd_row_bytes, P.tok, M, P.x, E, R.s, img_.empty() ? nullptr : img_[ri]);
    rmsnorm_q8(P.x, R.sh->layers[0].attn_norm, P.h, P.xq, P.xd, E, M, hp.eps, R.s, P.xs);
  }
  // Layer by layer on both cards, so the cross-card sums of one layer are queued on both before the next.
  std::vector<int> ig(nr, 0), ia(nr, 0);
  for (int il = 0; il < hp.n_layer; il++)
    for (int ri = 0; ri < nr; ri++) {
      CK(cudaSetDevice(r_[ri].sh->dev));
      pf_layer(ri, il, M, ig[ri], ia[ri], exchange);
      cudaStreamQuery(r_[ri].s);
    }
  for (int ri = 0; ri < nr; ri++) {
    Rank& R = r_[ri];
    PRank& P = pr_[ri];
    const Shard& sh = *R.sh;
    CK(cudaSetDevice(sh.dev));
    gdn_flip_plane(R.dplane, R.s);
    if (last) qgemv(sh.output, P.xq + (size_t)(M - 1) * E, P.xd + (size_t)(M - 1) * (E / 32), R.logits, 1, R.s);
    if (all_logits) {
      if (!P.plog) {
        CK(cudaMalloc(&P.plog, sizeof(float) * (size_t)pmb_ * sh.vocab_n));
        R.allocs.push_back(P.plog);
      }
      qgemm(sh.output, P.xq, P.xd, P.xs, P.plog, M, R.s);
    }
    pf_mtp(ri, M, exchange);
    cudaStreamQuery(R.s);
  }
  for (auto& R : r_) { CK(cudaSetDevice(R.sh->dev)); CK(cudaStreamSynchronize(R.s)); }
  if (ar_err_ && *ar_err_) throw std::runtime_error("cross-card exchange timed out (prefill)");
  S().pos += M;
}

// Pipeline split: one batch card by card. Card c runs its layers over the M rows; its residual rows go to card c+1
// through pp_xfer_ (device -> host on card c's stream, then host -> device on card c+1's stream after an event). The
// last card computes the logits and the MTP pass. (Cards work one after the other on a batch; the next batch starts
// when the last card is done.)
// Hybrid split: the first stage's two cards run each layer together (cross-card sums when `exchange`), queued layer by
// layer on both so the sums of one layer are queued on both cards before the next; the stage's rank 0 passes the rows on.
void Decoder::prefill_batch_pp(const int* tokens, int M, bool last, bool all_logits, bool exchange) {
  const Hparams& hp = m_.hp();
  const int E = hp.n_embd;
  const int nr = (int)r_.size();
  for (int st = 0; st < m_.n_stages(); st++) {
    std::vector<int> cards;
    for (int ri = 0; ri < nr; ri++)
      if (r_[ri].sh->stage == st) cards.push_back(ri);
    for (int ri : cards) {
      Rank& R = r_[ri];
      PRank& P = pr_[ri];
      const Shard& sh = *R.sh;
      CK(cudaSetDevice(sh.dev));
      memcpy(P.htok, tokens, sizeof(int) * M);
      P.htok[M] = S().pos;
      CK(cudaMemcpyAsync(P.tok, P.htok, sizeof(int) * M, cudaMemcpyHostToDevice, R.s));
      CK(cudaMemcpyAsync(R.dpos, P.htok + M, sizeof(int), cudaMemcpyHostToDevice, R.s));
      upload_rope(ri, M);
      if (sh.first) {
        get_rows((uint32_t)m_.tok_embd_type, sh.embd, m_.tok_embd_row_bytes, P.tok, M, P.x, E, R.s, img_.empty() ? nullptr : img_[ri]);
      } else {
        CK(cudaStreamWaitEvent(R.s, ev_pp_[m_.stage_card(st - 1)], 0));
        CK(cudaMemcpyAsync(P.x, pp_xfer_, sizeof(float) * (size_t)M * E, cudaMemcpyHostToDevice, R.s));
      }
      rmsnorm_q8(P.x, sh.layers[sh.l0].attn_norm, P.h, P.xq, P.xd, E, M, hp.eps, R.s, P.xs);
    }
    std::vector<int> ig(nr, 0), ia(nr, 0);
    for (int il = r_[cards[0]].sh->l0; il < r_[cards[0]].sh->l1; il++)
      for (int ri : cards) {
        CK(cudaSetDevice(r_[ri].sh->dev));
        pf_layer(ri, il, M, ig[ri], ia[ri], exchange && r_[ri].sh->tp == 2);
        cudaStreamQuery(r_[ri].s);
      }
    for (int ri : cards) {
      Rank& R = r_[ri];
      PRank& P = pr_[ri];
      const Shard& sh = *R.sh;
      CK(cudaSetDevice(sh.dev));
      gdn_flip_plane(R.dplane, R.s);
      if (!sh.last) {
        if (sh.tp_rank == 0) {
          CK(cudaMemcpyAsync(pp_xfer_, P.x, sizeof(float) * (size_t)M * E, cudaMemcpyDeviceToHost, R.s));
          CK(cudaEventRecord(ev_pp_[ri], R.s));
        }
        cudaStreamQuery(R.s);
        continue;
      }
      if (last) qgemv(sh.output, P.xq + (size_t)(M - 1) * E, P.xd + (size_t)(M - 1) * (E / 32), R.logits, 1, R.s);
      if (all_logits) {
        if (!P.plog) {
          CK(cudaMalloc(&P.plog, sizeof(float) * (size_t)pmb_ * sh.vocab_n));
          R.allocs.push_back(P.plog);
        }
        qgemm(sh.output, P.xq, P.xd, P.xs, P.plog, M, R.s);
      }
      pf_mtp(ri, M, false);
      cudaStreamQuery(R.s);
    }
  }
  for (auto& R : r_) { CK(cudaSetDevice(R.sh->dev)); CK(cudaStreamSynchronize(R.s)); }
  if (ar_err_ && *ar_err_) throw std::runtime_error("cross-card exchange timed out (prefill)");
  S().pos += M;
}

// Pipelined prompt reading for the layer split: one host thread per card enqueues that card's part of every batch.
// Card c waits (host: the producer has recorded the event; device: cudaStreamWaitEvent) for batch b's rows of card c-1,
// so card c reads batch b while card c-1 already reads batch b+1. Two buffers per boundary (batch parity); the sender
// reuses one only after the receiver recorded that it copied it. All inputs of the call (tokens, batch positions,
// IMRoPE rows) sit in one pinned buffer, so no staging is overwritten while a card is behind.
void Decoder::prefill_pp(const int* tokens, int n, const int* rope3) {
  const Hparams& hp = m_.hp();
  const int E = hp.n_embd, nr = (int)r_.size(), MB = pmb_;
  const int nb = (n + MB - 1) / MB;
  const size_t need = (size_t)n + nb + (rope3 ? 3 * (size_t)n : 0);
  if (need > pp_stage_n_) {
    if (pp_stage_) CK(cudaFreeHost(pp_stage_));
    pp_stage_n_ = std::max(need, (size_t)1 << 20);
    CK(cudaHostAlloc(&pp_stage_, sizeof(int) * pp_stage_n_, cudaHostAllocPortable));
  }
  int* s_tok = pp_stage_;
  int* s_pos = pp_stage_ + n;
  int* s_rope = s_pos + nb;
  memcpy(s_tok, tokens, sizeof(int) * n);
  for (int b = 0; b < nb; b++) s_pos[b] = S().pos + b * MB;
  if (rope3) memcpy(s_rope, rope3, sizeof(int) * 3 * (size_t)n);
  batch_rope_ = rope3;  // rope_dev() only tests it for null
  for (int ri = 0; ri < nr; ri++)
    if (rope3 && !pr_[ri].rope) { CK(cudaSetDevice(r_[ri].sh->dev)); pr_[ri].rope = alloc<int>(r_[ri], (size_t)3 * pmb_); }

  std::mutex mu;
  std::condition_variable cv;
  std::vector<int> sent(nr, -1), recvd(nr, -1);  // per boundary: last batch whose event was recorded
  bool failed = false;
  std::string err;
  auto wait_for = [&](const std::vector<int>& v, int c, int b) {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return failed || v[c] >= b; });
    if (failed) throw std::runtime_error("prefill: another card failed");
  };
  auto mark = [&](std::vector<int>& v, int c, int b) {
    { std::lock_guard<std::mutex> lk(mu); v[c] = b; }
    cv.notify_all();
  };
  auto worker = [&](int ri) {
    try {
      Rank& R = r_[ri];
      PRank& P = pr_[ri];
      const Shard& sh = *R.sh;
      CK(cudaSetDevice(sh.dev));
      for (int b = 0; b < nb; b++) {
        const int r0 = b * MB, M = std::min(MB, n - r0), k = b & 1;
        CK(cudaMemcpyAsync(P.tok, s_tok + r0, sizeof(int) * M, cudaMemcpyHostToDevice, R.s));
        CK(cudaMemcpyAsync(R.dpos, s_pos + b, sizeof(int), cudaMemcpyHostToDevice, R.s));
        if (rope3) CK(cudaMemcpyAsync(P.rope, s_rope + 3 * (size_t)r0, sizeof(int) * 3 * M, cudaMemcpyHostToDevice, R.s));
        if (sh.first) {
          get_rows((uint32_t)m_.tok_embd_type, sh.embd, m_.tok_embd_row_bytes, P.tok, M, P.x, E, R.s, img_.empty() ? nullptr : img_[ri]);
        } else {
          const int c = sh.stage - 1;  // boundary from the previous stage
          wait_for(sent, c, b);
          CK(cudaStreamWaitEvent(R.s, ev_sent_[c][k], 0));
          CK(cudaMemcpyAsync(P.x, pp_xf_[c][k], sizeof(float) * (size_t)M * E, cudaMemcpyHostToDevice, R.s));
          CK(cudaEventRecord(ev_recvd_[c][k], R.s));
          mark(recvd, c, b);
        }
        rmsnorm_q8(P.x, sh.layers[sh.l0].attn_norm, P.h, P.xq, P.xd, E, M, hp.eps, R.s, P.xs);
        int ig = 0, ia = 0;
        // a tensor-parallel stage (hybrid split): cross-card sums with the other card's thread
        for (int il = sh.l0; il < sh.l1; il++) {
          pf_layer(ri, il, M, ig, ia, sh.tp == 2);
          cudaStreamQuery(R.s);
        }
        gdn_flip_plane(R.dplane, R.s);
        if (!sh.last) {
          const int c = sh.stage;  // boundary to the next stage
          // the buffer of batch b-2: the next stage must have copied it. Both cards of a tensor-parallel stage wait
          // here, so neither queues the next batch (whose sums would wait for the other card) while the other waits.
          if (b >= 2) wait_for(recvd, c, b - 2);
          if (sh.tp_rank == 0) {
            if (b >= 2) CK(cudaStreamWaitEvent(R.s, ev_recvd_[c][k], 0));
            CK(cudaMemcpyAsync(pp_xf_[c][k], P.x, sizeof(float) * (size_t)M * E, cudaMemcpyDeviceToHost, R.s));
            CK(cudaEventRecord(ev_sent_[c][k], R.s));
            mark(sent, c, b);
          }
        } else {
          if (b == nb - 1) qgemv(sh.output, P.xq + (size_t)(M - 1) * E, P.xd + (size_t)(M - 1) * (E / 32), R.logits, 1, R.s);
          pf_mtp(ri, M, false);
        }
        cudaStreamQuery(R.s);
      }
      CK(cudaStreamSynchronize(R.s));
    } catch (const std::exception& e) {
      { std::lock_guard<std::mutex> lk(mu); if (!failed) err = e.what(); failed = true; }
      cv.notify_all();
    }
  };
  std::vector<std::thread> th;
  for (int ri = 0; ri < nr; ri++) th.emplace_back(worker, ri);
  for (auto& t : th) t.join();
  batch_rope_ = nullptr;
  if (failed) throw std::runtime_error("prefill (layer split): " + err);
  if (ar_err_ && *ar_err_) throw std::runtime_error("cross-card exchange timed out (prefill, hybrid split)");
  S().pos += n;
}

void Decoder::prefill(const int* tokens, int n, const int* rope3) {
  if (n < 1) return;
  S().last_n = 0;
  bool img_rows = false;
  for (int i = 0; i < n; i++) img_rows |= tokens[i] < 0;
  if (img_rows && img_.empty()) throw std::runtime_error("prefill: image rows without set_image");
  if (n < kPrefillMin && !rope3 && !img_rows) { feed(tokens, n); return; }
  if (S().pos + n + 2 * kMaxT > S().n_ctx) throw std::runtime_error("context full");
  if (!warm_) warmup();
  pp_sync_planes();
  // layer split: pipelined over the cards (Q27_PP_PIPE=0: one batch at a time through all cards)
  static const bool pipe = [] { const char* e = getenv("Q27_PP_PIPE"); return !(e && e[0] == '0'); }();
  if (m_.pp() && pipe && r_.size() > 1) { S().last_n = 0; prefill_pp(tokens, n, rope3); return; }
  static const bool ov = [] { const char* e = getenv("Q27_PF_OVERLAP"); return !(e && e[0] == '0'); }();
  int done = 0;
  while (done < n) {
    const int M = std::min(pmb_, n - done);
    batch_rope_ = rope3 ? rope3 + 3 * (size_t)done : nullptr;
    if (m_.pp()) prefill_batch_pp(tokens + done, M, done + M == n, false, true);
    else if (ov && M >= 64) prefill_batch_ov(tokens + done, M, done + M == n, false);
    else prefill_batch(tokens + done, M, done + M == n, false, true);
    done += M;
  }
  batch_rope_ = nullptr;
}

void Decoder::upload_rope(int ri, int M) {
  PRank& P = pr_[ri];
  if (!batch_rope_) return;
  if (!P.rope) {
    P.rope = alloc<int>(r_[ri], (size_t)3 * pmb_);
    CK(cudaHostAlloc(&P.hrope, sizeof(int) * 3 * (size_t)pmb_, cudaHostAllocDefault));
  }
  memcpy(P.hrope, batch_rope_, sizeof(int) * 3 * (size_t)M);
  CK(cudaMemcpyAsync(P.rope, P.hrope, sizeof(int) * 3 * (size_t)M, cudaMemcpyHostToDevice, r_[ri].s));
}

const int* Decoder::rope_dev(int ri, int r0) const { return batch_rope_ ? pr_[ri].rope + 3 * (size_t)r0 : nullptr; }

void Decoder::set_image(const float* src, int rows, int src_dev) {
  const int E = m_.hp().n_embd;
  if (rows > img_cap_) {
    for (int ri = 0; ri < (int)img_.size(); ri++) { CK(cudaSetDevice(r_[ri].sh->dev)); CK(cudaFree(img_[ri])); }
    img_.assign(r_.size(), nullptr);
    img_cap_ = std::max(rows, 1024);
    for (int ri = 0; ri < (int)r_.size(); ri++) {
      CK(cudaSetDevice(r_[ri].sh->dev));
      CK(cudaMalloc(&img_[ri], sizeof(float) * (size_t)img_cap_ * E));
    }
  }
  for (int ri = 0; ri < (int)r_.size(); ri++) {
    const int dev = r_[ri].sh->dev;
    CK(cudaSetDevice(dev));
    if (dev == src_dev) CK(cudaMemcpy(img_[ri], src, sizeof(float) * (size_t)rows * E, cudaMemcpyDeviceToDevice));
    else CK(cudaMemcpyPeer(img_[ri], dev, src, src_dev, sizeof(float) * (size_t)rows * E));
  }
  // the copies run on the legacy stream, which the non-blocking compute streams do not wait for
  for (auto& R : r_) { CK(cudaSetDevice(R.sh->dev)); CK(cudaDeviceSynchronize()); }
}

void Decoder::set_rope_delta(int delta) {
  S().rope_delta = delta;
  for (auto& R : r_) {
    CK(cudaSetDevice(R.sh->dev));
    set_int(R.ddelta, delta, R.s);
    CK(cudaStreamSynchronize(R.s));
  }
}

void Decoder::prefill_logits(const int* tokens, int M) {
  if (M < 1 || M > pmb_) throw std::runtime_error("prefill_logits: bad M");
  if (S().pos + M + 2 * kMaxT > S().n_ctx) throw std::runtime_error("context full");
  if (!warm_) warmup();
  pp_sync_planes();
  static const bool ov = [] { const char* e = getenv("Q27_PF_OVERLAP"); return !(e && e[0] == '0'); }();
  if (m_.pp()) prefill_batch_pp(tokens, M, true, true, true);
  else if (ov && M >= 64) prefill_batch_ov(tokens, M, true, true);
  else prefill_batch(tokens, M, true, true, true);
}

void Decoder::prefill_logits_to_host(float* out, int t) {
  for (int ri = 0; ri < (int)r_.size(); ri++) {
    Rank& R = r_[ri];
    if (R.sh->vocab_n == 0) continue;
    CK(cudaSetDevice(R.sh->dev));
    CK(cudaMemcpy(out + R.sh->vocab0, pr_[ri].plog + (size_t)t * R.sh->vocab_n, sizeof(float) * R.sh->vocab_n,
                  cudaMemcpyDeviceToHost));
  }
}

// ---------------------------------------------------------------- prefill with overlapped cross-card sums
// The batch is split into two halves A and B. Both run on the compute stream in the order
//   A(p), B(p), norm A(p), A(p+1), norm B(p), B(p+1), ...
// where part p ends with a row-split GEMM (a partial sum). While one half computes, the other half's exchange
// runs on a second stream that uses only the copy engine: BF16 copy to pinned host memory, a flag written by a
// stream memory operation, a wait for the peer's flag, and a copy of the peer's rows back (cuStreamWaitValue32).
// Then norm A(p) adds both partials (BF16 wire, as the decode sum) and runs the next RMSNorm + q8_1.
// GDN: half A reads the states of plane *dplane and writes plane flip(dplane); half B reads that plane
// (dplane2) and writes flip(dplane2); at the end dplane = flip(dplane2). Attention: B reads A's K/V rows.
namespace {
typedef CUresult(CUDAAPI* PFN_wait32_t)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
typedef CUresult(CUDAAPI* PFN_write32_t)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
PFN_wait32_t p_wait32 = nullptr;
PFN_write32_t p_write32 = nullptr;
void load_memops() {
  if (p_wait32) return;
  cudaDriverEntryPointQueryResult q;
  CK(cudaGetDriverEntryPoint("cuStreamWaitValue32", (void**)&p_wait32, cudaEnableDefault, &q));
  CK(cudaGetDriverEntryPoint("cuStreamWriteValue32", (void**)&p_write32, cudaEnableDefault, &q));
  if (!p_wait32 || !p_write32) throw std::runtime_error("stream memory operations not available");
}
}  // namespace

constexpr int kPfParts = 130;
// Test switch: Q27_PF_NOEX=1 skips the cross-card exchange in prompt reading (wrong results; shows the compute time).
static bool pf_noex() {
  static const bool v = [] { const char* e = getenv("Q27_PF_NOEX"); return e && e[0] == '1'; }();
  return v;
}  // 64 layers x (block, FFN) + MTP (attention, FFN)

void Decoder::pf2_alloc() {
  const Hparams& hp = m_.hp();
  const int E = hp.n_embd, MB = pmb_;
  gdn_idx_.assign(hp.n_layer, -1);
  attn_idx_.assign(hp.n_layer, -1);
  for (int il = 0, ig = 0, ia = 0; il < hp.n_layer; il++) (hp.is_attn(il) ? attn_idx_[il] = ia++ : gdn_idx_[il] = ig++);
  if (m_.pp()) return;  // the overlapped prompt reading is for the tensor-parallel split only
  for (int ri = 0; ri < (int)r_.size(); ri++) {
    Rank& R = r_[ri];
    PRank& P = pr_[ri];
    CK(cudaSetDevice(R.sh->dev));
    CK(cudaStreamCreateWithFlags(&P.sx, cudaStreamNonBlocking));
    for (int h = 0; h < 2; h++) {
      CK(cudaEventCreateWithFlags(&P.ev_part[h], cudaEventDisableTiming));
      CK(cudaEventCreateWithFlags(&P.ev_recv[h], cudaEventDisableTiming));
    }
    P.sendbuf = alloc<__nv_bfloat16>(R, (size_t)MB * E);
    P.recvbuf = alloc<__nv_bfloat16>(R, (size_t)MB * E);
    if (m_.tp() == 2 && wire_q8()) P.ef = alloc<float>(R, (size_t)MB * E);
    P.dpos2 = alloc<int>(R, 2);
    P.dplane2 = alloc<int>(R, 1);
  }
  if (m_.tp() == 2) {
    // [2 halves][2 slots][2 ranks][MB/2 rows][E] and flags [2 halves][2 slots][2 ranks][32]
    CK(cudaHostAlloc(&pex2_data_, sizeof(__nv_bfloat16) * 2 * 2 * 2 * (size_t)(MB / 2) * E, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&pex2_flags_, sizeof(int) * 2 * 2 * 2 * 32, cudaHostAllocMapped | cudaHostAllocPortable));
    memset(pex2_flags_, 0, sizeof(int) * 2 * 2 * 2 * 32);
    load_memops();
  }
}

// Part p of half hv (rows r0 .. r0+Mh-1): from the half's q8_1 input to the partial sum in m_out.
void Decoder::pf2_part(int ri, int p, const PfHalf& hv) {
  Rank& R = r_[ri];
  PRank& P = pr_[ri];
  const Shard& sh = *R.sh;
  const Hparams& hp = m_.hp();
  const int E = hp.n_embd, D = hp.ssm_dim, Mh = hv.Mh;
  const size_t r0 = hv.r0;
  const float eps = hp.eps;
  cudaStream_t s = R.s;
  int8_t* xq = hv.xq;
  float *xd = hv.xd, *xs = hv.xs;
  float* m_out = P.m_out + r0 * E;
  auto attention = [&](const Layer& L, void* kc, void* vc) {
    const float theta_scale = powf(hp.rope_base, -2.0f / hp.rope_dims);
    float* qg = P.qg + r0 * 2 * sh.qh * hp.head_dim;
    float* k = P.k + r0 * sh.kvh * hp.head_dim;
    float* v = P.v + r0 * sh.kvh * hp.head_dim;
    float* qn = P.qn + r0 * sh.qh * hp.head_dim;
    float* o = P.o + r0 * std::max(sh.vh * hp.ssm_dim, sh.qh * hp.head_dim);
    qgemm(L.wq, xq, xd, xs, qg, Mh, s);
    mk(ri, "attn.q");
    qgemm(L.wk, xq, xd, xs, k, Mh, s);
    qgemm(L.wv, xq, xd, xs, v, Mh, s);
    mk(ri, "attn.kv");
    attn_prep(qg, k, v, L.q_norm, L.k_norm, qn, kc, vc, hv.dpos, Mh, eps, theta_scale, sh.qh, sh.kvh, S().n_ctx, kv_q8_, s,
              nullptr, 0, rope_dev(ri, (int)r0), R.ddelta);
    mk(ri, "attn.prep");
    attn_prefill(qn, qg, kc, vc, o, hv.dpos, Mh, 1.0f / sqrtf((float)hp.head_dim), sh.qh, sh.kvh, S().n_ctx, kv_q8_, s,
                 S().pos + (int)r0);
    mk(ri, "attn.fa");
    quantize_q8_1(o, xq, xd, sh.qh * hp.head_dim, Mh, s, xs);
    mk(ri, "attn.quant");
    qgemm(L.wo, xq, xd, xs, m_out, Mh, s);
    mk(ri, "attn.o");
  };
  auto ffn = [&](const Layer& L) {
    float* fg = P.fg + r0 * sh.ff;
    float* fu = P.fu + r0 * sh.ff;
    qgemm(L.ffn_gate, xq, xd, xs, fg, Mh, s);
    mk(ri, "ffn.gate");
    qgemm(L.ffn_up, xq, xd, xs, fu, Mh, s);
    mk(ri, "ffn.up");
    swiglu_q8(fg, fu, xq, xd, Mh * sh.ff, s, xs);
    mk(ri, "ffn.swiglu");
    qgemm(L.ffn_down, xq, xd, xs, m_out, Mh, s);
    mk(ri, "ffn.down");
  };
  if (p < 2 * hp.n_layer) {
    const int il = p / 2;
    const Layer& L = sh.layers[il];
    if (p % 2) { ffn(L); return; }
    if (L.attn) { attention(L, R.kc[attn_idx_[il]], R.vc[attn_idx_[il]]); return; }
    const int C = sh.conv_channels(), H = sh.vh, KH = sh.kh, ig = gdn_idx_[il];
    float* qkv = P.qkv + r0 * C;
    float* z = P.z + r0 * H * D;
    float* ab = P.ab + r0 * 2 * H;
    float* g = P.g + r0 * H;
    float* beta = P.beta + r0 * H;
    float* conv = P.conv + r0 * C;
    float* o = P.o + r0 * std::max(sh.vh * hp.ssm_dim, sh.qh * hp.head_dim);
    qgemm(L.qkv, xq, xd, xs, qkv, Mh, s);
    mk(ri, "gdn.qkv");
    qgemm(L.gate, xq, xd, xs, z, Mh, s);
    mk(ri, "gdn.z");
    bf16_pair_gemm(L.alpha, L.beta, P.h + r0 * E, ab, ab + (size_t)Mh * H, H, E, Mh, s);
    mk(ri, "gdn.ab");
    gdn_conv_prefill(qkv, L.conv_w, R.conv_st[ig], hv.dplane, conv, C, Mh, 2 * KH, eps, ab, ab + (size_t)Mh * H, L.ssm_a, L.dt_bias, g,
                     beta, H, s);
    mk(ri, "gdn.conv");
    gdn_step(conv, conv + KH * D, conv + 2 * KH * D, C, g, beta, R.ssm_st[ig], hv.dplane, o, H, KH, Mh, 1.0f / sqrtf((float)D),
             false, s, true);
    mk(ri, "gdn.step");
    gated_rmsnorm_q8(o, L.ssm_norm, z, xq, xd, Mh * H, eps, s, xs);
    mk(ri, "gdn.gnorm");
    qgemm(L.ssm_out, xq, xd, xs, m_out, Mh, s);
    mk(ri, "gdn.out");
    return;
  }
  if (p == 2 * hp.n_layer) {  // MTP: inputs (token embedding, target hidden of the previous token), then attention
    float* hrows = P.hrows + r0 * E;
    if (r0 == 0) {
      CK(cudaMemcpyAsync(hrows, R.pend_h, sizeof(float) * E, cudaMemcpyDeviceToDevice, s));
      if (Mh > 1) CK(cudaMemcpyAsync(hrows + E, P.hfin, sizeof(float) * (size_t)(Mh - 1) * E, cudaMemcpyDeviceToDevice, s));
    } else {
      CK(cudaMemcpyAsync(hrows, P.hfin + (r0 - 1) * E, sizeof(float) * (size_t)Mh * E, cudaMemcpyDeviceToDevice, s));
    }
    float* x = P.x + r0 * E;
    float* cat = P.cat + r0 * 2 * E;
    get_rows((uint32_t)m_.tok_embd_type, R.sh->embd, m_.tok_embd_row_bytes, P.tok + r0, Mh, x, E, s, img_.empty() ? nullptr : img_[ri]);
    rmsnorm(x, sh.enorm, cat, E, Mh, eps, s, 2 * E);
    rmsnorm(hrows, sh.hnorm, cat + E, E, Mh, eps, s, 2 * E);
    quantize_q8_1(cat, xq, xd, 2 * E, Mh, s, xs);
    qgemm(sh.eh_proj, xq, xd, xs, x, Mh, s);
    rmsnorm_q8(x, sh.mtp.attn_norm, nullptr, xq, xd, E, Mh, eps, s, xs);
    attention(sh.mtp, R.mkc, R.mvc);
    return;
  }
  ffn(sh.mtp);
}

// Exchange of half hv's partial (part p) on the copy-engine stream.
void Decoder::pf2_send(int ri, const PfHalf& hv, int p) {
  const bool hv_first = p == 0 || p == 2 * m_.hp().n_layer;  // first exchange of the target pass or of the MTP pass
  Rank& R = r_[ri];
  PRank& P = pr_[ri];
  const int E = m_.hp().n_embd;
  const size_t r0 = hv.r0, n = (size_t)hv.Mh * E;
  CK(cudaEventRecord(P.ev_part[hv.half], R.s));
  if (m_.tp() == 1 || pf_noex()) return;
  const int token = ++P.tok2[hv.half];
  const int slot = token & 1;
  const size_t rows_cap = pmb_ / 2;
  __nv_bfloat16* mine = pex2_data_ + (((size_t)hv.half * 2 + slot) * 2 + ri) * rows_cap * E;
  __nv_bfloat16* other = pex2_data_ + (((size_t)hv.half * 2 + slot) * 2 + (1 - ri)) * rows_cap * E;
  int* fm = pex2_flags_ + (((size_t)hv.half * 2 + slot) * 2 + ri) * 32;
  int* fo = pex2_flags_ + (((size_t)hv.half * 2 + slot) * 2 + (1 - ri)) * 32;
  cudaStream_t x = P.sx;
  CK(cudaStreamWaitEvent(x, P.ev_part[hv.half], 0));
  const bool q8 = wire_q8();
  const size_t rb = q8 ? (size_t)E + 2 * E / wire_qb() : (size_t)E * 2;  // wire bytes per row
  uint8_t* sb = (uint8_t*)P.sendbuf + r0 * rb;
  if (q8) to_q8_wire(P.m_out + r0 * E, ef_off() ? nullptr : P.ef + r0 * E, hv_first, sb, E, hv.Mh, x);
  else to_bf16(P.m_out + r0 * E, P.sendbuf + r0 * E, n, x);
  CK(cudaMemcpyAsync(mine, sb, hv.Mh * rb, cudaMemcpyDeviceToHost, x));
  if (p_write32((CUstream)x, (CUdeviceptr)fm, (cuuint32_t)token, 0) != CUDA_SUCCESS) throw std::runtime_error("cuStreamWriteValue32");
  if (p_wait32((CUstream)x, (CUdeviceptr)fo, (cuuint32_t)token, CU_STREAM_WAIT_VALUE_EQ) != CUDA_SUCCESS)
    throw std::runtime_error("cuStreamWaitValue32");
  CK(cudaMemcpyAsync((uint8_t*)P.recvbuf + r0 * rb, other, hv.Mh * rb, cudaMemcpyHostToDevice, x));
  CK(cudaEventRecord(P.ev_recv[hv.half], x));
  cudaStreamQuery(x);
}

// Sum of part p for half hv (own partial + received partial), then the next RMSNorm (+ q8_1 input of part p+1).
void Decoder::pf2_norm(int ri, int p, const PfHalf& hv) {
  Rank& R = r_[ri];
  PRank& P = pr_[ri];
  const Shard& sh = *R.sh;
  const Hparams& hp = m_.hp();
  const int E = hp.n_embd;
  const size_t r0 = hv.r0;
  const float* w;
  float* h = nullptr;
  if (p < 2 * hp.n_layer) {
    const int il = p / 2;
    if (p % 2 == 0) w = sh.layers[il].post_norm;
    else if (il + 1 == hp.n_layer) { w = sh.output_norm; h = P.hfin + r0 * E; }
    else { w = sh.layers[il + 1].attn_norm; if (!sh.layers[il + 1].attn) h = P.h + r0 * E; }
  } else {
    w = p == 2 * hp.n_layer ? sh.mtp.post_norm : sh.shared_head_norm;
  }
  const bool ex = m_.tp() == 2 && !pf_noex();
  if (ex) CK(cudaStreamWaitEvent(R.s, P.ev_recv[hv.half], 0));
  if (ex && wire_q8()) {
    const size_t rb = (size_t)E + 2 * E / wire_qb();
    add_norm_rows_q8(P.x + r0 * E, (const uint8_t*)P.sendbuf + r0 * rb, (const uint8_t*)P.recvbuf + r0 * rb, E, hv.Mh, w, hp.eps, h,
                     hv.xq, hv.xd, hv.xs, R.s);
  } else
  add_norm_rows(P.x + r0 * E, P.m_out + r0 * E, ex ? P.recvbuf + r0 * E : nullptr, E, hv.Mh, w, hp.eps, h, hv.xq, hv.xd,
                hv.xs, R.s);
  mk(ri, "sum");
}

void Decoder::prefill_batch_ov(const int* tokens, int M, bool last, bool all_logits) {
  const Hparams& hp = m_.hp();
  const int E = hp.n_embd;
  const int nr = (int)r_.size();
  const int MA = (M / 2 + 15) / 16 * 16, MBh = M - MA;
  std::vector<std::array<PfHalf, 2>> hv(nr);
  for (int ri = 0; ri < nr; ri++) {
    Rank& R = r_[ri];
    PRank& P = pr_[ri];
    const Shard& sh = *R.sh;
    CK(cudaSetDevice(sh.dev));
    const int kmax = std::max({2 * E, sh.ff, sh.vh * hp.ssm_dim, sh.qh * hp.head_dim});
    memcpy(P.htok, tokens, sizeof(int) * M);
    P.htok[M] = S().pos;
    P.htok[M + 1] = S().pos + MA;
    CK(cudaMemcpyAsync(P.tok, P.htok, sizeof(int) * M, cudaMemcpyHostToDevice, R.s));
    CK(cudaMemcpyAsync(P.dpos2, P.htok + M, 2 * sizeof(int), cudaMemcpyHostToDevice, R.s));
    flip_plane_to(P.dplane2, R.dplane, R.s);  // half B reads the plane half A writes
    for (int h = 0; h < 2; h++) {
      PfHalf& v = hv[ri][h];
      v.half = h;
      v.r0 = h ? MA : 0;
      v.Mh = h ? MBh : MA;
      v.dpos = P.dpos2 + h;
      v.dplane = h ? P.dplane2 : R.dplane;
      const size_t off = h ? (size_t)(pmb_ / 2) : 0;
      v.xq = P.xq + off * kmax;
      v.xd = P.xd + off * kmax / 32;
      v.xs = P.xs + off * kmax / 16;
    }
    upload_rope(ri, M);
    ph_ = "P.";
    if (prof::on()) { prof::eager(true); mk(ri, "start"); }
    get_rows((uint32_t)m_.tok_embd_type, R.sh->embd, m_.tok_embd_row_bytes, P.tok, M, P.x, E, R.s, img_.empty() ? nullptr : img_[ri]);
    for (int h = 0; h < 2; h++)
      rmsnorm_q8(P.x + (size_t)hv[ri][h].r0 * E, sh.layers[0].attn_norm, P.h + (size_t)hv[ri][h].r0 * E, hv[ri][h].xq, hv[ri][h].xd, E,
                 hv[ri][h].Mh, hp.eps, R.s, hv[ri][h].xs);
  }
  auto each = [&](auto fn) {
    for (int ri = 0; ri < nr; ri++) {
      CK(cudaSetDevice(r_[ri].sh->dev));
      fn(ri);
      cudaStreamQuery(r_[ri].s);
    }
  };
  each([&](int ri) {
    pf2_part(ri, 0, hv[ri][0]); pf2_send(ri, hv[ri][0], 0);
    pf2_part(ri, 0, hv[ri][1]); pf2_send(ri, hv[ri][1], 0);
  });
  for (int p = 0; p < kPfParts; p++) {
    each([&](int ri) {
      for (int h = 0; h < 2; h++) {
        const PfHalf& v = hv[ri][h];
        pf2_norm(ri, p, v);
        if (p == 2 * hp.n_layer - 1) {  // output norm done: logits of this half's rows
          Rank& R = r_[ri];
          PRank& P = pr_[ri];
          const Shard& sh = *R.sh;
          if (last && h == 1) qgemv(sh.output, v.xq + (size_t)(v.Mh - 1) * E, v.xd + (size_t)(v.Mh - 1) * (E / 32), R.logits, 1, R.s);
          if (all_logits) {
            if (!P.plog) { CK(cudaMalloc(&P.plog, sizeof(float) * (size_t)pmb_ * sh.vocab_n)); R.allocs.push_back(P.plog); }
            qgemm(sh.output, v.xq, v.xd, v.xs, P.plog + (size_t)v.r0 * sh.vocab_n, v.Mh, R.s);
          }
        }
        if (p + 1 < kPfParts) { pf2_part(ri, p + 1, v); pf2_send(ri, v, p + 1); }
      }
    });
  }
  for (int ri = 0; ri < nr; ri++) {
    Rank& R = r_[ri];
    PRank& P = pr_[ri];
    CK(cudaSetDevice(R.sh->dev));
    CK(cudaMemcpyAsync(R.pend_h, P.hfin + (size_t)(M - 1) * E, sizeof(float) * E, cudaMemcpyDeviceToDevice, R.s));
    flip_plane_to(R.dplane, P.dplane2, R.s);
  }
  for (auto& R : r_) { CK(cudaSetDevice(R.sh->dev)); CK(cudaStreamSynchronize(R.s)); }
  for (auto& P : pr_) CK(cudaStreamSynchronize(P.sx));
  if (prof::on())
    for (auto& R : r_) { CK(cudaSetDevice(R.sh->dev)); prof::collect(prof::eager_base(), prof::next_slot()); prof::eager(false); }
  ph_ = "";
  S().pos += M;
}

// ---------------------------------------------------------------- prompt cache support
namespace {
// dst = plane *plane of planes (plane_elems floats each)
__global__ void copy_plane_kernel(const float* __restrict__ planes, const int* __restrict__ plane, size_t plane_elems,
                                  float* __restrict__ dst) {
  const float* src = planes + (size_t)(*plane) * plane_elems;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < plane_elems; i += (size_t)gridDim.x * blockDim.x)
    dst[i] = src[i];
}
}  // namespace

// Layout of a saved state (per card): for each GDN layer conv state then SSM state, then the MTP input hidden.
// The largest over the cards (a pipeline split gives the cards different numbers of GDN layers).
size_t Decoder::state_bytes() const {
  const Hparams& hp = m_.hp();
  size_t b = 0;
  for (const Rank& R : r_) {
    const Shard& sh = *R.sh;
    const size_t per_layer = (size_t)sh.conv_channels() * (hp.conv_k - 1) + (size_t)sh.vh * hp.ssm_dim * hp.ssm_dim;
    b = std::max(b, (R.conv_st.size() * per_layer + hp.n_embd) * sizeof(float));
  }
  return b;
}

void Decoder::state_save(const std::vector<uint8_t*>& host) {
  if (host.size() != r_.size()) throw std::runtime_error("state_save: one buffer per card");
  pp_sync_planes();
  const Hparams& hp = m_.hp();
  const size_t sb = state_bytes();
  for (int ri = 0; ri < (int)r_.size(); ri++) {
    Rank& R = r_[ri];
    CK(cudaSetDevice(R.sh->dev));
    const size_t conv_n = (size_t)R.sh->conv_channels() * (hp.conv_k - 1), ssm_n = (size_t)R.sh->vh * hp.ssm_dim * hp.ssm_dim;
    CK(cudaStreamWaitEvent(R.s, ev_saved_[ri], 0));  // the previous save has left the staging buffer
    float* p = stage_[ri];
    for (size_t ig = 0; ig < R.conv_st.size(); ig++) {
      copy_plane_kernel<<<64, 256, 0, R.s>>>(R.conv_st[ig], R.dplane, conv_n, p);
      copy_plane_kernel<<<256, 256, 0, R.s>>>(R.ssm_st[ig], R.dplane, ssm_n, p + conv_n);
      p += conv_n + ssm_n;
    }
    CK(cudaMemcpyAsync(p, R.pend_h, sizeof(float) * hp.n_embd, cudaMemcpyDeviceToDevice, R.s));
    CK(cudaGetLastError());
    CK(cudaEventRecord(ev_staged_[ri], R.s));
    CK(cudaStreamWaitEvent(ss_[ri], ev_staged_[ri], 0));
    CK(cudaMemcpyAsync(host[ri], stage_[ri], sb, cudaMemcpyDeviceToHost, ss_[ri]));
    CK(cudaEventRecord(ev_saved_[ri], ss_[ri]));
    if (stage_of_.size() != r_.size()) stage_of_.assign(r_.size(), nullptr);
    stage_of_[ri] = host[ri];
  }
}

void Decoder::state_wait() {
  for (int ri = 0; ri < (int)r_.size(); ri++) { CK(cudaSetDevice(r_[ri].sh->dev)); CK(cudaStreamSynchronize(ss_[ri])); }
}

void Decoder::state_load(const std::vector<uint8_t*>& host, int pos) {
  if (host.size() != r_.size()) throw std::runtime_error("state_load: one buffer per card");
  if (pos < 1 || pos + 2 * kMaxT > S().n_ctx) throw std::runtime_error("state_load: bad position");
  if (!warm_) warmup();
  state_wait();
  const Hparams& hp = m_.hp();
  for (int ri = 0; ri < (int)r_.size(); ri++) {
    Rank& R = r_[ri];
    CK(cudaSetDevice(R.sh->dev));
    const size_t conv_n = (size_t)R.sh->conv_channels() * (hp.conv_k - 1), ssm_n = (size_t)R.sh->vh * hp.ssm_dim * hp.ssm_dim;
    // The last saved state is still in the VRAM staging buffer (the usual case in an agent loop: the next request
    // restarts at the last checkpoint): copy from there instead of from host memory (about 1 ms instead of 23 ms).
    // Q27_STAGE_HIT=0 always reads host memory.
    static const bool hit_on = [] { const char* e = getenv("Q27_STAGE_HIT"); return !(e && e[0] == '0'); }();
    const bool hit = hit_on && ri < (int)stage_of_.size() && stage_of_[ri] == host[ri];
    const float* p = hit ? stage_[ri] : (const float*)host[ri];
    const cudaMemcpyKind kind = hit ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    for (size_t ig = 0; ig < R.conv_st.size(); ig++) {
      CK(cudaMemcpyAsync(R.conv_st[ig], p, conv_n * sizeof(float), kind, R.s));
      CK(cudaMemcpyAsync(R.ssm_st[ig], p + conv_n, ssm_n * sizeof(float), kind, R.s));
      p += conv_n + ssm_n;
    }
    CK(cudaMemcpyAsync(R.pend_h, p, sizeof(float) * hp.n_embd, kind, R.s));
    set_int(R.dplane, 0, R.s);
  }
  for (auto& R : r_) { CK(cudaSetDevice(R.sh->dev)); CK(cudaStreamSynchronize(R.s)); }
  S().pos = pos;
  S().last_n = 0;
  S().pp_stale = false;  // every card reads plane 0 now
}

void Decoder::keep_from_last_step(int k) {
  if (k < 1 || k > S().last_n) throw std::runtime_error("keep_from_last_step: bad count");
  if (k == S().last_n) return;
  // last_n > 1 only after a verify pass: the state after verify token k-1 (the old pending token, then the accepted
  // drafts) is in plane k-1, its final hidden in hfin[row0 + k-1] (row0: the slot's rows in that pass). Call it before
  // any other pass overwrites hfin.
  const int E = m_.hp().n_embd;
  for (auto& R : r_) {
    CK(cudaSetDevice(R.sh->dev));
    set_int(R.dplane, k - 1, R.s);
    CK(cudaMemcpyAsync(R.pend_h, R.hfin + (size_t)(S().row0 + k - 1) * E, sizeof(float) * E, cudaMemcpyDeviceToDevice, R.s));
    CK(cudaStreamSynchronize(R.s));
  }
  S().pos -= S().last_n - k;
  S().last_n = k;
  S().pp_stale = false;  // the plane was set on every card
}

// Host layout per card: for each cache (K and V of each attention layer, then MTP K and V) the int8 or f16 values
// [kvh][p1-p0][row], then (q8_0) the scales [kvh][p1-p0][16 bytes].
void Decoder::kv_copy(int ri, uint8_t* host, int p0, int p1, bool to_host) {
  Rank& R = r_[ri];
  const int kvh = R.sh->kvh, n = p1 - p0;
  const size_t row = kv_q8_ ? 256 : 512;
  std::vector<void*> caches;
  for (size_t ia = 0; ia < R.kc.size(); ia++) { caches.push_back(R.kc[ia]); caches.push_back(R.vc[ia]); }
  if (R.mkc) {  // the MTP layer's cache: on the last card of a pipeline split
    caches.push_back(R.mkc);
    caches.push_back(R.mvc);
  }
  uint8_t* h = host;
  auto copy = [&](uint8_t* dev, size_t rb) {  // rows [p0, p1) of every head; dev = start of head 0, row bytes rb
    uint8_t* d = dev + (size_t)p0 * rb;
    if (to_host) CK(cudaMemcpy2DAsync(h, n * rb, d, (size_t)S().n_ctx * rb, n * rb, kvh, cudaMemcpyDeviceToHost, R.s));
    else CK(cudaMemcpy2DAsync(d, (size_t)S().n_ctx * rb, h, n * rb, n * rb, kvh, cudaMemcpyHostToDevice, R.s));
    h += (size_t)kvh * n * rb;
  };
  for (void* c : caches) {
    copy((uint8_t*)c, row);
    if (kv_q8_) copy((uint8_t*)c + (size_t)kvh * S().n_ctx * 256, 16);
  }
  CK(cudaStreamSynchronize(R.s));
}

// One thread per card: copies from pageable host memory are staged by the driver and block the calling thread,
// so the two cards' links are used at the same time only from two threads.
void Decoder::kv_to_host(const std::vector<uint8_t*>& host, int p0, int p1) {
  if (p0 < 0 || p1 > S().n_ctx || p0 >= p1) return;
  std::vector<std::thread> th;
  std::vector<std::string> err(r_.size());
  for (int ri = 0; ri < (int)r_.size(); ri++)
    th.emplace_back([&, ri] {
      try {
        CK(cudaSetDevice(r_[ri].sh->dev));
        kv_copy(ri, host[ri], p0, p1, true);
      } catch (const std::exception& e) {
        err[ri] = e.what();
      }
    });
  for (auto& t : th) t.join();
  for (auto& e : err)
    if (!e.empty()) throw std::runtime_error(e);
}

void Decoder::kv_from_host(const std::vector<const uint8_t*>& host, int p0, int p1) {
  if (p0 < 0 || p1 > S().n_ctx || p0 >= p1) return;
  std::vector<std::thread> th;
  std::vector<std::string> err(r_.size());
  for (int ri = 0; ri < (int)r_.size(); ri++)
    th.emplace_back([&, ri] {
      try {
        CK(cudaSetDevice(r_[ri].sh->dev));
        kv_copy(ri, const_cast<uint8_t*>(host[ri]), p0, p1, false);
      } catch (const std::exception& e) {
        err[ri] = e.what();
      }
    });
  for (auto& t : th) t.join();
  for (auto& e : err)
    if (!e.empty()) throw std::runtime_error(e);
}

}  // namespace q27
