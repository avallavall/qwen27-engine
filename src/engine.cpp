#include "engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <ctime>
#include <stdexcept>

namespace q27 {

using clk = std::chrono::steady_clock;
static double ms_between(clk::time_point a, clk::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

// ---------------------------------------------------------------- Job
void Job::push(GenEvent e) {
  {
    std::lock_guard<std::mutex> l(mu_);
    q_.push_back(std::move(e));
  }
  cv_.notify_one();
}

bool Job::pop(std::vector<GenEvent>& out, std::chrono::milliseconds timeout) {
  std::unique_lock<std::mutex> l(mu_);
  if (!cv_.wait_for(l, timeout, [&] { return !q_.empty(); })) return false;
  while (!q_.empty()) {
    out.push_back(std::move(q_.front()));
    q_.pop_front();
  }
  return true;
}

// ---------------------------------------------------------------- host states
static size_t g_states = 0;  // HostState objects alive (in use or pooled); the worker thread owns them

Engine::HostState::~HostState() {
  for (auto* p : card)
    if (p) cudaFreeHost(p);
  g_states--;
}

// Host states are pinned buffers (one per card); released ones go to a free list for reuse.
std::shared_ptr<Engine::HostState> Engine::new_state() {
  HostState* h = nullptr;
  if (!free_.empty()) {
    h = free_.back();
    free_.pop_back();
  } else {
    make_room(sbytes_ * ncards_);
    h = new HostState();
    g_states++;
    h->card.assign(ncards_, nullptr);
    for (int c = 0; c < ncards_; c++) {
      if (cudaHostAlloc((void**)&h->card[c], sbytes_, cudaHostAllocPortable) != cudaSuccess) {
        delete h;
        throw std::runtime_error("cudaHostAlloc failed for a checkpoint");
      }
    }
  }
  return std::shared_ptr<HostState>(h, [this](HostState* p) { free_.push_back(p); });
}

size_t Engine::ram_used() const {
  size_t b = g_states * sbytes_ * ncards_;
  for (const Seq& s : swapped_)
    for (const auto& v : s.kv) b += v.size();
  return b;
}

// Free host memory until `bytes` more fit in the budget: the least recently used swapped sequence first, then the
// checkpoints of the slots, free slots and the least recently used first (each slot's first checkpoint, at the end of
// the system turn, is kept as long as possible).
void Engine::make_room(size_t bytes) {
  const size_t limit = opt_.cache_ram_mb << 20;
  std::vector<Slot*> order;
  for (Slot& s : slots_) order.push_back(&s);
  std::sort(order.begin(), order.end(), [](const Slot* a, const Slot* b) {
    if ((a->phase == Slot::kFree) != (b->phase == Slot::kFree)) return a->phase == Slot::kFree;
    return a->live.used < b->live.used;
  });
  for (int guard = 0; guard < 1000 && ram_used() + bytes > limit; guard++) {
    if (!free_.empty()) {
      delete free_.back();
      free_.pop_back();
      continue;
    }
    if (!swapped_.empty()) {
      auto lru = swapped_.begin();
      for (auto it = swapped_.begin(); it != swapped_.end(); ++it)
        if (it->used < lru->used) lru = it;
      log("cache: drop a swapped sequence of %zu tokens (RAM budget)", lru->toks.size());
      swapped_.erase(lru);
      continue;
    }
    bool dropped = false;
    for (Slot* s : order)
      if (s->live.ckpts.size() > 2) { s->live.ckpts.erase(s->live.ckpts.begin() + 1); dropped = true; break; }
    if (dropped) continue;
    for (Slot* s : order)
      if (!s->live.ckpts.empty()) { s->live.ckpts.erase(s->live.ckpts.begin()); dropped = true; break; }
    if (!dropped) break;
  }
}

// ---------------------------------------------------------------- Engine
Engine::Engine(const Model& m, Decoder& dec, const Tokenizer& tok, EngineOptions opt, VisionEncoder* venc)
    : m_(m), dec_(dec), tok_(tok), opt_(opt), venc_(venc) {
  sbytes_ = dec_.state_bytes();
  ncards_ = dec_.n_cards();
  kv_tok_bytes_ = Decoder::kv_bytes_per_token(m_, dec_.kv_q8());
  im_start_ = tok_.find("<|im_start|>");
  slots_.resize(dec_.n_slots());
  for (int i = 0; i < dec_.n_slots(); i++) {
    slots_[i].id = i;
    slots_[i].n_ctx = dec_.n_ctx(i);
  }
  if (venc_) {
    cudaSetDevice(venc_->device());
    if (cudaStreamCreateWithFlags(&vstream_, cudaStreamNonBlocking) != cudaSuccess)
      throw std::runtime_error("cannot create the vision stream");
  }
  th_ = std::thread([this] { worker(); });
}

void Engine::load_image(const ImageSpan& im) {
  if (img_loaded_ && img_hash_ == im.hash) return;
  if (!venc_) throw std::runtime_error("image input without a vision encoder");
  const auto t0 = clk::now();
  cudaSetDevice(venc_->device());
  const float* emb = venc_->encode(im.rgb->data(), im.plan.src_w, im.plan.src_h, im.plan, vstream_);
  if (cudaStreamSynchronize(vstream_) != cudaSuccess) throw std::runtime_error("vision encoder failed");
  const auto t1 = clk::now();
  dec_.set_image(emb, im.plan.n_tokens, venc_->device());
  img_loaded_ = true;
  img_hash_ = im.hash;
  log("image %dx%d -> %dx%d tokens: encoder %.0f ms, copy %.0f ms", im.plan.src_w, im.plan.src_h, im.plan.nx, im.plan.ny,
      ms_between(t0, t1), ms_between(t1, clk::now()));
}

Engine::~Engine() {
  {
    std::lock_guard<std::mutex> l(qmu_);
    stop_ = true;
  }
  qcv_.notify_all();
  if (th_.joinable()) th_.join();
}

int Engine::max_ctx() const {
  int c = 0;
  for (const Slot& s : slots_) c = std::max(c, s.n_ctx);
  return c;
}

int Engine::capacity() const { return max_ctx() - 2 * Decoder::kMaxT - 1; }

void Engine::submit(std::shared_ptr<Job> j) {
  {
    std::lock_guard<std::mutex> l(qmu_);
    queue_.push_back(std::move(j));
  }
  qcv_.notify_one();
}

int Engine::queued() {
  std::lock_guard<std::mutex> l(qmu_);
  return (int)queue_.size() + active_;
}

void Engine::log(const char* fmt, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  std::time_t t = std::time(nullptr);
  char ts[32];
  std::strftime(ts, sizeof(ts), "%H:%M:%S", std::localtime(&t));
  fprintf(stderr, "%s %s\n", ts, buf);
  fflush(stderr);
}

// ---------------------------------------------------------------- scheduling
void Engine::worker() {
  for (;;) {
    {
      std::unique_lock<std::mutex> l(qmu_);
      if (active_ == 0) qcv_.wait(l, [&] { return stop_ || !queue_.empty(); });
      if (stop_) break;
    }
    admit();
    // drop the jobs cancelled before they produced anything
    for (Slot& s : slots_)
      if (s.phase == Slot::kPrefill && s.job->cancel) {
        log("%s cancelled while reading the prompt (%d of %zu tokens read)", s.job->req.tag.c_str(), s.pos,
            s.job->req.prompt.size());
        s.job.reset();
        s.phase = Slot::kFree;
        s.live.used = ++clock_;
        std::lock_guard<std::mutex> l(qmu_);
        active_--;
      }
    bool decoding = false;
    Slot* pf = nullptr;  // the prompt to advance: the one that started first
    for (Slot& s : slots_) {
      if (s.phase == Slot::kDecode) decoding = true;
      if (s.phase == Slot::kPrefill && (!pf || s.t0 < pf->t0)) pf = &s;
    }
    if (pf) {
      Slot& s = *pf;
      try {
        if (prefill_some(s, decoding && opt_.busy_chunk > 0 ? opt_.busy_chunk : dec_.prefill_chunk())) start_gen(s);
      } catch (const std::exception& ex) {
        fail_job(s, ex.what());
      }
    }
    decode_step();
  }
  for (Slot& s : slots_) s.live = Seq{};
  swapped_.clear();
  for (HostState* h : free_) delete h;
  free_.clear();
}

// Usable prefix of P in a cached sequence: the whole sequence if P extends it, else the last checkpoint inside the common
// prefix. The last prompt token is always read again (its logits start the generation).
int Engine::reuse_len(const Seq& q, const std::vector<int>& P) const {
  const int limit = (int)P.size() - 1;
  int k = 0;
  const int m = std::min((int)q.toks.size(), limit);
  while (k < m && q.toks[k] == P[k]) k++;
  if (k == (int)q.toks.size()) return k;
  int best = 0;
  for (const Ckpt& c : q.ckpts)
    if (c.pos <= k) best = std::max(best, c.pos);
  return best;
}

// The free slot for prompt P, among those with room for it: the most tokens reused against the tokens of the slot's
// sequence that the prompt would drop (score 2 * reused - live length: a short shared prefix, such as the system
// prompt, does not evict a long conversation while a slot with a short one is free); then the smallest slot (large
// slots stay free for long prompts); then the least recently used. A prompt that continues a sequence in host RAM
// gets it back in prepare(), into whichever slot this picks.
int Engine::pick_slot(const std::vector<int>& P) {
  const int need = (int)P.size() + 2 * Decoder::kMaxT + 1;
  int best = -1;
  long long best_score = 0;
  for (const Slot& s : slots_) {
    if (s.phase != Slot::kFree || s.n_ctx < need) continue;
    const long long score = 2LL * reuse_len(s.live, P) - (long long)s.live.toks.size();
    if (best < 0) { best = s.id; best_score = score; continue; }
    const Slot& b = slots_[best];
    bool better;
    if (score != best_score) better = score > best_score;
    else if (s.n_ctx != b.n_ctx) better = s.n_ctx < b.n_ctx;
    else better = s.live.used < b.live.used;
    if (better) { best = s.id; best_score = score; }
  }
  return best;
}

// Queued jobs into free slots, in arrival order; a job that fits no free slot now (a long prompt while the large slot
// is busy) waits and the ones behind it may go first.
void Engine::admit() {
  for (;;) {
    std::shared_ptr<Job> j;
    int slot = -1;
    {
      std::lock_guard<std::mutex> l(qmu_);
      for (auto it = queue_.begin(); it != queue_.end(); ++it) {
        if ((*it)->cancel) { j = *it; queue_.erase(it); break; }
        const int s = pick_slot((*it)->req.prompt);
        if (s >= 0) { j = *it; slot = s; queue_.erase(it); active_++; break; }
      }
    }
    if (!j) return;
    if (slot < 0) continue;  // cancelled while queued: nothing to answer
    Slot& s = slots_[slot];
    s.job = j;
    try {
      begin_job(s);
    } catch (const std::exception& ex) {
      fail_job(s, ex.what());
    }
  }
}

void Engine::begin_job(Slot& s) {
  GenRequest& R = s.job->req;
  const int n = (int)R.prompt.size();
  s.t0 = clk::now();
  s.phase = Slot::kPrefill;
  if (n < 1) throw std::runtime_error("empty prompt");
  if (n + 2 * Decoder::kMaxT + 1 > s.n_ctx) throw std::runtime_error("prompt longer than the context");
  dec_.select(s.id);
  s.reuse = prepare(s, R.prompt);
  s.pos = s.reuse;
  // checkpoint positions of the prompt
  const std::vector<int>& P = R.prompt;
  std::vector<int> bnd;  // positions of <|im_start|> (message starts)
  for (int i = 0; i < n; i++)
    if (P[i] == im_start_) bnd.push_back(i);
  std::vector<int>& cps = s.cps;
  cps.clear();
  if (bnd.size() >= 2) {
    cps.push_back(bnd[1]);               // end of the first turn (the system turn when there is one)
    cps.push_back(bnd[bnd.size() - 2]);  // start of the last message
  }
  if (!bnd.empty()) cps.push_back(bnd.back());  // start of the generation prompt
  // Near the end of a long last message: a request that changes only the end of that message (a regenerate, a new
  // question about the same long document) restarts here instead of at the last 16k checkpoint (llama.cpp keeps a
  // checkpoint shortly before the end of each prompt for the same reason).
  if (bnd.size() >= 2) {
    const int near_end = (bnd.back() - 512) / 256 * 256;
    if (near_end > bnd[bnd.size() - 2] + 1024) cps.push_back(near_end);
  }
  for (const ImageSpan& im : R.images) cps.push_back(im.start + im.plan.n_tokens + 1);  // after <|vision_end|>: a new
                                                                                       // question on the same image
  for (int p = opt_.ckpt_every; p < n; p += opt_.ckpt_every) cps.push_back(p);
  std::sort(cps.begin(), cps.end());
  cps.erase(std::unique(cps.begin(), cps.end()), cps.end());
  s.ci = 0;
  // Text rows use position = cache row - delta; with images every row gets explicit positions (R.rope).
  if (R.images.empty() && dec_.rope_delta() != 0) dec_.set_rope_delta(0);
}

// One prefill call of up to max_tokens prompt tokens (stopping at the next checkpoint or image boundary).
bool Engine::prefill_some(Slot& s, int max_tokens) {
  GenRequest& R = s.job->req;
  const std::vector<int>& P = R.prompt;
  const int n = (int)P.size();
  dec_.select(s.id);
  int& pos = s.pos;
  if (pos < n) {
    std::vector<int>& cps = s.cps;
    while (s.ci < cps.size() && cps[s.ci] <= pos) s.ci++;
    int next = std::min(n, pos + std::max(1, max_tokens));
    if (s.ci < cps.size() && cps[s.ci] < next) next = cps[s.ci];
    // a segment holds the rows of at most one image (the decoder has one image buffer), with any text around it
    const ImageSpan* im = nullptr;
    for (const ImageSpan& sp : R.images) {
      const int e = sp.start + sp.plan.n_tokens;
      if (e <= pos) continue;
      if (sp.start >= next) break;
      if (!im) { im = &sp; continue; }
      next = sp.start;  // a second image: it starts the next segment
      break;
    }
    std::vector<int> ids(P.begin() + pos, P.begin() + next);
    if (im) {
      load_image(*im);
      const int a = std::max(pos, im->start), b = std::min(next, im->start + im->plan.n_tokens);
      for (int i = a; i < b; i++) ids[i - pos] = -1 - (i - im->start);  // decoder input: row of the image buffer
    }
    dec_.prefill(ids.data(), next - pos, R.rope.empty() ? nullptr : R.rope.data() + 3 * (size_t)pos);
    s.live.toks.insert(s.live.toks.end(), P.begin() + pos, P.begin() + next);
    pos = next;
    if (s.ci < cps.size() && cps[s.ci] == pos) add_ckpt(s, pos);
  }
  if (pos < n) return false;
  // decode positions after the prompt: cache row - delta, the last prompt row being a text row
  if (!R.rope.empty()) dec_.set_rope_delta(n - (R.rope[3 * (size_t)(n - 1)] + 1));
  return true;
}

// Right after the last prefill call (its logits are the decoder's row 0): the first token.
void Engine::start_gen(Slot& s) {
  GenRequest& R = s.job->req;
  dec_.select(s.id);
  s.t1 = clk::now();
  s.parser = std::make_unique<StreamParser>(tok_, R.thinking, R.tools);
  s.n_gen = s.draft_n = s.draft_acc = s.look_n = s.look_acc = 0;
  s.finish = "length";
  s.raw.clear();
  s.gen_ids.clear();
  s.max_gen = R.max_tokens < 0 ? s.n_ctx : R.max_tokens;
  s.phase = Slot::kDecode;
  if (s.max_gen <= 0) { finish_job(s); return; }
  s.pending = dec_.start(R.sp, R.rng_start);
  const bool stop = consume(s, s.pending);
  if (opt_.lookup_min > 0) {
    sync_lookup(s);
    s.look.push(s.pending);
  }
  if (stop) finish_job(s);  // the pending token is not in the caches: the live sequence ends before it
}

bool Engine::consume(Slot& s, int t) {
  GenRequest& R = s.job->req;
  s.n_gen++;
  if (tok_.is_eog(t)) { s.finish = "stop"; return true; }
  s.gen_ids.push_back(t);
  ParseDelta d = s.parser->push(t);
  if (!d.empty()) s.job->push(GenEvent{GenEvent::kDelta, std::move(d)});
  if (!R.stop.empty()) {
    const size_t old = s.raw.size();
    s.raw += tok_.piece(t);
    for (const std::string& st : R.stop) {
      if (st.empty()) continue;
      const size_t from = old >= st.size() ? old - st.size() + 1 : 0;
      if (s.raw.find(st, from) != std::string::npos) { s.finish = "stop"; return true; }
    }
  }
  if (s.n_gen >= s.max_gen) { s.finish = "length"; return true; }
  return false;
}

// One speculative step for every generating slot: a batched step, or (one slot, prompt lookup on) a single step that
// may use lookup drafts.
void Engine::decode_step() {
  std::vector<Slot*> run;
  for (Slot& s : slots_) {
    if (s.phase != Slot::kDecode) continue;
    if (s.job->cancel) { s.finish = "cancel"; finish_job(s); continue; }
    if (dec_.position(s.id) + 2 * Decoder::kMaxT + 1 > s.n_ctx) { s.finish = "length"; finish_job(s); continue; }
    run.push_back(&s);
  }
  if (run.empty()) return;
  int out[Decoder::kMaxSeq][Decoder::kMaxT], cnt[Decoder::kMaxSeq];
  bool looked = false;
  try {
    if (run.size() == 1 && opt_.lookup_min > 0) {
      Slot& s = *run[0];
      dec_.select(s.id);
      int look[Decoder::kDrafts];
      const LookupHit h = s.look.propose(look, Decoder::kDrafts);
      looked = h.n > 0 && h.match >= opt_.lookup_min;
      for (int i = h.n; looked && i < Decoder::kDrafts; i++) look[i] = look[h.n - 1];
      cnt[0] = dec_.spec_step(out[0], looked ? look : nullptr);
    } else {
      int ids[Decoder::kMaxSeq];
      for (size_t b = 0; b < run.size(); b++) ids[b] = run[b]->id;
      dec_.spec_step_batch(ids, (int)run.size(), out, cnt);
    }
  } catch (const std::exception& ex) {
    for (Slot* s : run) fail_job(*s, ex.what());
    return;
  }
  for (size_t b = 0; b < run.size(); b++) {
    Slot& s = *run[b];
    const int k = cnt[b];
    s.draft_n += Decoder::kDrafts;
    s.draft_acc += k - 1;
    if (looked) { s.look_n++; s.look_acc += k - 1; }
    int used = k;
    bool stop = false;
    for (int i = 0; i < k; i++)
      if (consume(s, out[b][i])) { used = i + 1; stop = true; break; }
    if (opt_.lookup_min > 0) s.look.push(out[b], used);
    try {
      if (used < k) { dec_.select(s.id); dec_.keep_from_last_step(used); }
    } catch (const std::exception& ex) {
      fail_job(s, ex.what());
      continue;
    }
    s.live.toks.push_back(s.pending);
    for (int i = 0; i + 1 < used; i++) s.live.toks.push_back(out[b][i]);
    s.pending = out[b][used - 1];
    if (stop) finish_job(s);
  }
}

void Engine::finish_job(Slot& s) {
  GenRequest& R = s.job->req;
  const auto t2 = clk::now();
  const int n = (int)R.prompt.size();
  if ((int)s.live.toks.size() != dec_.position(s.id)) {
    fail_job(s, "internal: token list and decoder position differ");
    return;
  }
  ParseDelta last = s.parser ? s.parser->finish() : ParseDelta{};
  if (!last.empty()) s.job->push(GenEvent{GenEvent::kDelta, std::move(last)});
  s.live.used = ++clock_;
  GenEvent e;
  e.kind = GenEvent::kDone;
  const bool tools = s.parser && !s.parser->tool_calls().empty();
  e.finish_reason = s.finish == "stop" && tools ? "tool_calls" : s.finish;
  if (s.finish == "cancel") e.finish_reason = "stop";
  if (s.parser) {
    e.reasoning = s.parser->reasoning();
    e.content = s.parser->content();
    e.tool_calls = s.parser->tool_calls();
  }
  e.raw = tok_.decode(s.gen_ids);
  const double pms = ms_between(s.t0, s.t1), gms = ms_between(s.t1, t2);
  const int pn = n - s.reuse;
  e.timings = ojson{
      {"cache_n", s.reuse},
      {"prompt_n", pn},
      {"prompt_ms", pms},
      {"prompt_per_token_ms", pn > 0 ? pms / pn : 0.0},
      {"prompt_per_second", pms > 0 ? 1e3 * pn / pms : 0.0},
      {"predicted_n", s.n_gen},
      {"predicted_ms", gms},
      {"predicted_per_token_ms", s.n_gen > 0 ? gms / s.n_gen : 0.0},
      {"predicted_per_second", gms > 0 ? 1e3 * s.n_gen / gms : 0.0},
  };
  if (s.draft_n > 0) {
    e.timings["draft_n"] = s.draft_n;
    e.timings["draft_n_accepted"] = s.draft_acc;
    if (opt_.lookup_min > 0) {  // own fields: steps that used prompt lookup drafts, their accepted drafts
      e.timings["lookup_steps"] = s.look_n;
      e.timings["lookup_accepted"] = s.look_acc;
    }
  }
  e.usage = ojson{
      {"completion_tokens", s.n_gen},
      {"prompt_tokens", n},
      {"total_tokens", n + s.n_gen},
      {"prompt_tokens_details", ojson{{"cached_tokens", s.reuse}}},
  };
  int others = 0;
  for (const Slot& o : slots_) others += o.id != s.id && o.phase == Slot::kDecode;
  log("%s slot %d prompt %d (cached %d) %.0f ms %.0f t/s | gen %d %.0f ms %.1f t/s, drafts %d/%d (lookup steps %d, %d/%d) | "
      "%s | ctx %d%s", R.tag.c_str(), s.id, n, s.reuse, pms, pms > 0 ? 1e3 * pn / pms : 0.0, s.n_gen, gms,
      gms > 0 ? 1e3 * s.n_gen / gms : 0.0, s.draft_acc, s.draft_n, s.look_n, s.look_acc, s.look_n * Decoder::kDrafts,
      s.finish.c_str(), dec_.position(s.id), others ? (" | " + std::to_string(others) + " other(s) generating").c_str() : "");
  s.job->push(std::move(e));
  s.job.reset();
  s.parser.reset();
  s.phase = Slot::kFree;
  std::lock_guard<std::mutex> l(qmu_);
  active_--;
}

// The slot's decoder state is unknown after an error: its live sequence is dropped and the slot reset.
void Engine::fail_job(Slot& s, const std::string& why) {
  if (!s.job) return;
  log("%s slot %d error: %s", s.job->req.tag.c_str(), s.id, why.c_str());
  s.live = Seq{};
  try {
    dec_.select(s.id);
    dec_.reset();
  } catch (const std::exception& ex2) {
    // a sticky CUDA error (e.g. an illegal address) makes every later call fail: stop the process
    log("fatal: the GPU state cannot be recovered (%s); exiting", ex2.what());
    std::_Exit(3);
  }
  GenEvent e;
  e.kind = GenEvent::kError;
  e.code = 500;
  e.err_type = "server_error";
  e.message = why;
  s.job->push(std::move(e));
  s.job.reset();
  s.parser.reset();
  s.phase = Slot::kFree;
  std::lock_guard<std::mutex> l(qmu_);
  active_--;
}

// ---------------------------------------------------------------- prompt cache
void Engine::add_ckpt(Slot& s, int pos) {
  dec_.select(s.id);
  if (pos != dec_.position()) return;
  for (const Ckpt& c : s.live.ckpts)
    if (c.pos == pos) return;
  if ((int)s.live.ckpts.size() >= opt_.max_ckpts && !s.live.ckpts.empty())
    s.live.ckpts.erase(s.live.ckpts.begin() + (s.live.ckpts.size() > 1 ? 1 : 0));
  auto st = new_state();
  dec_.state_save(st->card);
  s.live.ckpts.push_back({pos, st});
  std::sort(s.live.ckpts.begin(), s.live.ckpts.end(), [](const Ckpt& a, const Ckpt& b) { return a.pos < b.pos; });
}

// Copy the slot's live sequence to host RAM: KV rows, the state at its end, its checkpoints (shared). `held`: host bytes
// the caller holds outside swapped_ (a sequence taken out to be loaded), counted against the budget.
// make_room can drop swapped sequences and live checkpoints: callers must not keep iterators or indexes into them.
void Engine::swap_out_live(Slot& s, size_t held) {
  dec_.select(s.id);
  const int L = (int)s.live.toks.size();
  const size_t kvb = kv_tok_bytes_ * (size_t)L, need = kvb * ncards_ + sbytes_ * ncards_ + held;
  // larger than the whole budget: do not empty the cache for a copy that cannot fit
  if (need > (opt_.cache_ram_mb << 20)) {
    log("cache: sequence of %d tokens is larger than the RAM budget, not saved", L);
    return;
  }
  make_room(need);
  if (ram_used() + need > (opt_.cache_ram_mb << 20)) {
    log("cache: sequence of %d tokens does not fit the RAM budget, not saved", L);
    return;
  }
  const auto t0 = clk::now();
  Seq q;
  q.toks = s.live.toks;
  q.ckpts = s.live.ckpts;
  q.used = ++clock_;
  if (q.ckpts.empty() || q.ckpts.back().pos != L) {
    auto st = new_state();
    dec_.state_save(st->card);
    q.ckpts.push_back({L, st});
  }
  q.kv.resize(ncards_);
  std::vector<uint8_t*> ptr;
  for (auto& v : q.kv) {
    v.resize(kvb);
    ptr.push_back(v.data());
  }
  dec_.kv_to_host(ptr, 0, L);
  dec_.state_wait();
  swapped_.push_back(std::move(q));
  log("cache: saved a sequence of %d tokens from slot %d to RAM in %.0f ms (%zu MB in use)", L, s.id,
      ms_between(t0, clk::now()), ram_used() >> 20);
}

int Engine::prepare(Slot& s, const std::vector<int>& P) {
  dec_.select(s.id);
  Seq& live = s.live;
  const int n = (int)P.size();
  const int limit = n - 1;  // the last prompt token is always read (its logits start the generation)
  auto lcp = [&](const std::vector<int>& a) {
    int k = 0;
    const int m = std::min((int)a.size(), limit);
    while (k < m && a[k] == P[k]) k++;
    return k;
  };
  auto best_ckpt = [](const std::vector<Ckpt>& c, int k) {
    int b = -1;
    for (int i = 0; i < (int)c.size(); i++)
      if (c[i].pos <= k) b = i;
    return b;
  };
  const int L = (int)live.toks.size();
  const int ml = lcp(live.toks);
  int reuse_live = 0, ci_live = -1;
  if (ml == L) reuse_live = L;
  else {
    ci_live = best_ckpt(live.ckpts, ml);
    reuse_live = ci_live >= 0 ? live.ckpts[ci_live].pos : 0;
  }
  auto best = swapped_.end();
  int reuse_sw = 0, ci_sw = -1;
  for (auto it = swapped_.begin(); it != swapped_.end(); ++it) {
    if ((int)it->toks.size() > s.n_ctx) continue;  // from a larger slot: does not fit this one
    const int ci = best_ckpt(it->ckpts, lcp(it->toks));
    if (ci >= 0 && it->ckpts[ci].pos > reuse_sw) { reuse_sw = it->ckpts[ci].pos; best = it; ci_sw = ci; }
  }
  if (best != swapped_.end() && reuse_sw > reuse_live) {
    // Take the sequence out of the list first: swap_out_live can drop swapped sequences to make room, and `best`
    // would then point to a freed list node (heap corruption, seen when a ~150k-token sequence filled the budget).
    Seq q = std::move(*best);
    swapped_.erase(best);
    size_t held = 0;
    for (const auto& v : q.kv) held += v.size();
    if (L >= opt_.min_swap_tokens) swap_out_live(s, held);
    dec_.select(s.id);
    const auto t0 = clk::now();
    std::vector<const uint8_t*> ptr;
    for (auto& v : q.kv) ptr.push_back(v.data());
    dec_.kv_from_host(ptr, 0, (int)q.toks.size());  // whole block: the host layout is per head, [toks.size()] rows
    dec_.state_load(q.ckpts[ci_sw].st->card, reuse_sw);
    live = Seq{};
    live.toks.assign(q.toks.begin(), q.toks.begin() + reuse_sw);
    for (const Ckpt& c : q.ckpts)
      if (c.pos <= reuse_sw) live.ckpts.push_back(c);
    log("cache: loaded a sequence from RAM into slot %d, reuse %d of %zu tokens, %.0f ms", s.id, reuse_sw, q.toks.size(),
        ms_between(t0, clk::now()));
    return reuse_sw;
  }
  if (reuse_live < L) {
    // Hold the restart state: swap_out_live can drop live checkpoints to make room, ci_live among them.
    const Ckpt restart = ci_live >= 0 ? live.ckpts[ci_live] : Ckpt{0, nullptr};
    if (L >= opt_.min_swap_tokens && 2 * (size_t)reuse_live < (size_t)L) swap_out_live(s);
    dec_.select(s.id);
    if (reuse_live > 0) dec_.state_load(restart.st->card, reuse_live);
    live.toks.resize(reuse_live);
    while (!live.ckpts.empty() && live.ckpts.back().pos > reuse_live) live.ckpts.pop_back();
    if (reuse_live > 0 && (live.ckpts.empty() || live.ckpts.back().pos != reuse_live)) live.ckpts.push_back(restart);
    log("cache: slot %d: prefix %d of %d live tokens matches, restart at %d", s.id, ml, L, reuse_live);
  }
  if (reuse_live == 0) {
    dec_.reset();
    live.toks.clear();
    live.ckpts.clear();
  }
  return reuse_live;
}

// Bring the slot's lookup index to its live tokens: cut it back to the common prefix, then add the rest.
void Engine::sync_lookup(Slot& s) {
  const std::vector<int>& a = s.look.tokens();
  const std::vector<int>& b = s.live.toks;
  size_t k = 0;
  const size_t m = std::min(a.size(), b.size());
  while (k < m && a[k] == b[k]) k++;
  s.look.truncate((int)k);
  s.look.push(b.data() + k, (int)(b.size() - k));
}

}  // namespace q27
