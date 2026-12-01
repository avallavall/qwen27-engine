// Generation test for the MTP speculative loop.
// Usage: q27_gen <model.gguf> <llama_base.bin> [devices=0,1] [prompt_tokens=400] [gen=200] [mode=all|greedy|sample]
// The prompt is the first prompt_tokens tokens of the reference file (llama-perplexity base or q27ref).
//  greedy: plain decoding (argmax, one token per pass) vs speculative decoding at temp 0, with MTP drafts and with
//          prompt lookup drafts, on the file prompt and on a repeated prompt. The token sequences must be identical.
//  replay: prompt lookup on recorded agent prompts (see the replay block below).
//  sample: speculative decoding at temp 1.0, top-k 20, top-p 0.95 (production settings); prints ms per
//          step, tokens per step and tok/s.
//  depth:  q27_gen <model> <tokens> <devices> <depths, e.g. 30000,100000,150000> <gen> depth [runs=2]
//          feeds the token file up to each depth, then generates `gen` tokens (sample settings) `runs`
//          times and prints ms per step at that depth. Generated tokens stay in the context.
#include "common.cuh"
#include "lookup.h"
#include "model.h"
#include "prof.h"
#include "reffile.h"
#include "tokenizer.h"

#include <sstream>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace q27;
using clk = std::chrono::steady_clock;

static std::vector<int> parse_devs(const std::string& d) {
  std::vector<int> v;
  size_t a = 0;
  while (a <= d.size()) { size_t b = d.find(',', a); if (b == std::string::npos) b = d.size(); v.push_back(std::stoi(d.substr(a, b - a))); a = b + 1; }
  return v;
}

int main(int argc, char** argv) try {
  if (argc < 3) { fprintf(stderr, "usage: q27_gen <model.gguf> <llama_base.bin> [devices] [prompt] [gen] [mode]\n"); return 1; }
  const std::vector<int> devs = parse_devs(argc > 3 ? argv[3] : "0,1");
  const int np = argc > 4 ? atoi(argv[4]) : 400;
  const int ngen = argc > 5 ? atoi(argv[5]) : 200;
  const std::string mode = argc > 6 ? argv[6] : "all";

  if (mode == "depth") {
    const RefFile ref = read_ref(argv[2]);
    std::vector<int> depths;
    for (const std::string& x : {std::string(argc > 4 ? argv[4] : "30000")}) {
      size_t a = 0;
      while (a <= x.size()) { size_t b = x.find(',', a); if (b == std::string::npos) b = x.size(); depths.push_back(std::stoi(x.substr(a, b - a))); a = b + 1; }
    }
    const int runs = argc > 7 ? atoi(argv[7]) : 2;
    const int max_d = *std::max_element(depths.begin(), depths.end());
    if (max_d > (int)ref.tokens.size()) throw std::runtime_error("token file too short");
    Model model(argv[1], devs);
    Decoder dec(model, max_d + (int)depths.size() * runs * (ngen + 16) + 64, Decoder::kv_q8_from_env());
    printf("n_ctx %d\n", dec.n_ctx());
    dec.reset();
    int src = 0;  // next token of the file to feed
    for (int D : depths) {
      const int n = D - dec.position();
      if (n > 0) {
        auto t0 = clk::now();
        dec.prefill(ref.tokens.data() + src, n);
        const double s = std::chrono::duration<double>(clk::now() - t0).count();
        printf("fed %d tokens to depth %d in %.1f s (%.0f t/s)\n", n, dec.position(), s, n / s);
        prof::report("prefill batch");
        src += n;
      }
      for (int run = 0; run < runs; run++) {
        SampleParams sp;
        sp.seed = 2000 + run;
        const int d0 = dec.position();
        std::vector<int> toks;
        toks.push_back(dec.start(sp));
        int steps = 0;
        auto t1 = clk::now();
        while ((int)toks.size() < ngen) {
          int out[4];
          const int k = dec.spec_step(out);
          for (int i = 0; i < k; i++) toks.push_back(out[i]);
          steps++;
        }
        const double ms = std::chrono::duration<double, std::milli>(clk::now() - t1).count();
        const int gen = (int)toks.size() - 1;
        printf("depth %d run %d: %d tokens in %d steps: %.2f ms/step, %.2f tok/step, %.1f tok/s\n", d0, run, gen, steps,
               ms / steps, (double)gen / steps, gen / (ms / 1000.0));
        fflush(stdout);
      }
    }
    return 0;
  }
  if (mode == "accept") {
    // Draft acceptance on fixed prompts: q27_gen <model> <tokens file | text.txt> <devices> <prompt> <gen> accept [n=16]
    // n prompts of `prompt` tokens spread over the input, one fresh generation of `gen` tokens each (sample settings,
    // random counter fixed per prompt), so two settings (e.g. Q27_DRAFT_VOCAB) see the same prompts and draws.
    Model model(argv[1], devs);
    std::vector<int> toks;
    const std::string src = argv[2];
    if (src.size() > 4 && src.compare(src.size() - 4, 4, ".txt") == 0) {
      std::ifstream f(src, std::ios::binary);
      std::stringstream ss;
      ss << f.rdbuf();
      Tokenizer tok(*model.g_);
      toks = tok.encode(ss.str(), false);
    } else {
      const RefFile r = read_ref(src);
      toks.assign(r.tokens.begin(), r.tokens.end());
    }
    const int R = argc > 7 ? atoi(argv[7]) : 16;
    if ((int)toks.size() < np + R) throw std::runtime_error("input too short");
    Decoder dec(model, np + ngen + 64, Decoder::kv_q8_from_env());
    const int stride = ((int)toks.size() - np) / R;
    SampleParams sp;
    long tok_sum = 0, step_sum = 0;
    double ms_sum = 0;
    // Q27_DRAFTLOG=<file>: one line per step: the drafts' top-1 and drawn-token probabilities, then the tokens emitted
    // (draft statistics for the draft-length study; slows the run)
    FILE* dlog = getenv("Q27_DRAFTLOG") ? fopen(getenv("Q27_DRAFTLOG"), "w") : nullptr;
    for (int i = 0; i < R; i++) {
      dec.reset();
      dec.prefill(toks.data() + (size_t)i * stride, np);
      dec.start(sp, 1000 + i * 7919);
      int n_out = 1, steps = 0;
      auto t1 = clk::now();
      while (n_out < ngen) {
        int out[4];
        float t1p[3], pd[3];
        const int n = dec.spec_step(out);
        if (dlog) dec.draft_info(t1p, pd);
        n_out += n;
        steps++;
        if (dlog) fprintf(dlog, "%d %.4f %.4f %.4f %.4f %.4f %.4f %d\n", i, t1p[0], t1p[1], t1p[2], pd[0], pd[1], pd[2], n);
      }
      ms_sum += std::chrono::duration<double, std::milli>(clk::now() - t1).count();
      tok_sum += n_out - 1;
      step_sum += steps;
    }
    if (dlog) fclose(dlog);
    printf("accept: %d prompts x %d tokens: %.3f tok/step, %.2f ms/step, %.1f tok/s\n", R, ngen, (double)tok_sum / step_sum,
           ms_sum / step_sum, tok_sum / (ms_sum / 1000.0));
    return 0;
  }
  if (mode == "replay") {
    // Prompt lookup on recorded agent prompts:
    //   q27_gen <model> <prompts.bin> <devices> <n_prompts> <gen> replay [runs=2] [mins=0,12]
    // prompts.bin from lookup_sim (int32 count, then per prompt int32 length and the tokens). Each prompt is read
    // once (state saved before its last token); each run then generates up to `gen` tokens (until the end of the
    // turn) per setting, from the same state and random counter (sample settings). A setting is the lookup minimum
    // match length (0 = MTP drafts only); settings alternate inside a run, so drift hits them alike. Setting 0 also
    // records what the lookup would have proposed at each step (shadow): per match-length bucket, tokens per MTP
    // step against the tokens the lookup draft would have given (lookup_policy.py needs this to choose).
    std::ifstream f(argv[2], std::ios::binary);
    int32_t cnt = 0;
    f.read((char*)&cnt, 4);
    std::vector<std::vector<int>> prompts;
    for (int i = 0; i < cnt; i++) {
      int32_t len = 0;
      f.read((char*)&len, 4);
      std::vector<int> t(std::max(0, len));
      f.read((char*)t.data(), (std::streamsize)t.size() * 4);
      if (!f || len < 2) throw std::runtime_error("bad prompts file");
      prompts.push_back(std::move(t));
    }
    const int nuse = std::min(np, (int)prompts.size());
    const int runs = argc > 7 ? atoi(argv[7]) : 2;
    std::vector<int> mins;
    {
      const std::string x = argc > 8 ? argv[8] : "0,12";
      size_t a = 0;
      while (a <= x.size()) { size_t b = x.find(',', a); if (b == std::string::npos) b = x.size(); mins.push_back(std::stoi(x.substr(a, b - a))); a = b + 1; }
    }
    int max_len = 0;
    for (int i = 0; i < nuse; i++) max_len = std::max(max_len, (int)prompts[i].size());
    Model model(argv[1], devs);
    Tokenizer tok(*model.g_);
    Decoder dec(model, max_len + ngen + 64, Decoder::kv_q8_from_env());
    std::vector<uint8_t*> H(dec.n_cards());
    for (auto& h : H) CK(cudaHostAlloc(&h, dec.state_bytes(), cudaHostAllocPortable));
    struct Acc { double ms = 0; long tok = 0, steps = 0, look = 0, look_tok = 0; };
    std::vector<Acc> acc(mins.size());
    constexpr int NB = 7;
    const int edges[NB + 1] = {0, 3, 6, 8, 12, 16, 32, 65};  // match length buckets [edges[b], edges[b+1])
    long sh_steps[NB] = {};
    double sh_mtp[NB] = {}, sh_look[NB] = {};
    SampleParams sp;
    for (int p = 0; p < nuse; p++) {
      const std::vector<int>& P = prompts[p];
      const int n = (int)P.size();
      dec.reset();
      const auto t0 = clk::now();
      dec.prefill(P.data(), n - 1);
      dec.state_save(H);
      dec.state_wait();
      printf("prompt %d: %d tokens, read in %.1f s |", p, n, std::chrono::duration<double>(clk::now() - t0).count());
      NgramLookup L;
      L.push(P.data(), n);
      for (int run = 0; run < runs; run++)
        for (size_t si = 0; si < mins.size(); si++) {
          const int mn = mins[si];
          dec.state_load(H, n - 1);
          dec.feed(&P[n - 1], 1);
          L.truncate(n);
          std::vector<int> gen;
          gen.push_back(dec.start(sp, 1000 + 7919 * p + 104729 * run));
          L.push(gen[0]);
          struct Shadow { int at, n, match, k; int t[3]; };
          std::vector<Shadow> shadow;
          long steps = 0, look = 0, look_tok = 0;
          bool done = tok.is_eog(gen[0]);
          const auto t1 = clk::now();
          while (!done && (int)gen.size() < ngen) {
            int out[4], prop[3];
            const LookupHit h = L.propose(prop, 3);
            const bool use = mn > 0 && h.n > 0 && h.match >= mn;
            for (int i = h.n; use && i < 3; i++) prop[i] = prop[h.n - 1];
            const int k = dec.spec_step(out, use ? prop : nullptr);
            if (mn == 0 && h.n > 0) shadow.push_back({(int)gen.size(), h.n, h.match, k, {prop[0], prop[1], prop[2]}});
            for (int i = 0; i < k && !done; i++) {
              gen.push_back(out[i]);
              L.push(out[i]);
              done = tok.is_eog(out[i]);
            }
            steps++;
            if (use) { look++; look_tok += k; }
          }
          const double ms = std::chrono::duration<double, std::milli>(clk::now() - t1).count();
          Acc& A = acc[si];
          A.ms += ms; A.tok += (long)gen.size() - 1; A.steps += steps; A.look += look; A.look_tok += look_tok;
          printf(" min %d: %d tok %.1f tok/s (%ld/%ld lookup)", mn, (int)gen.size() - 1, (gen.size() - 1) / (ms / 1000.0),
                 look, steps);
          for (const Shadow& s : shadow) {
            int m = 0;
            while (m < s.n && s.at + m < (int)gen.size() && s.t[m] == gen[s.at + m]) m++;
            int b = 0;
            while (b + 1 < NB && s.match >= edges[b + 1]) b++;
            sh_steps[b]++;
            sh_mtp[b] += s.k;
            sh_look[b] += std::min(m, 3) + 1;
          }
          fflush(stdout);
        }
      printf("\n");
    }
    printf("totals over %d prompts x %d runs:\n", nuse, runs);
    for (size_t si = 0; si < mins.size(); si++) {
      const Acc& A = acc[si];
      printf("  lookup min %2d: %ld tokens, %.1f tok/s, %.2f ms/step, %.3f tok/step, lookup steps %.1f%% (%.3f tok/step)\n",
             mins[si], A.tok, A.tok / (A.ms / 1000.0), A.ms / std::max(1L, A.steps), (double)A.tok / std::max(1L, A.steps),
             100.0 * A.look / std::max(1L, A.steps), (double)A.look_tok / std::max(1L, A.look));
    }
    if (sh_steps[0] + sh_steps[1] + sh_steps[NB - 1] > 0) {
      printf("shadow (MTP steps that had a lookup proposal): match length, steps, tok/step with MTP, with lookup\n");
      for (int b = 0; b < NB; b++)
        if (sh_steps[b])
          printf("  %2d-%-2d %7ld  %.3f  %.3f\n", edges[b], edges[b + 1] - 1, sh_steps[b], sh_mtp[b] / sh_steps[b],
                 sh_look[b] / sh_steps[b]);
    }
    for (auto& h : H) cudaFreeHost(h);
    return 0;
  }
  if (mode == "leak") {
    // Isolation of the batch slots: slot 0 reads text A with forced 4-token passes (Decoder::step_batch) next to slot 1,
    // which reads text B in one run and text C in another. Every kernel keeps the sequences apart (a GEMV column, an
    // attention or GDN sequence reads only its own input), so slot 0's logits must be bit-identical in both runs.
    // q27_gen <model> <tokens> <devices> <prompt> 0 leak
    const RefFile ref = read_ref(argv[2]);
    if ((size_t)3 * np > ref.tokens.size()) throw std::runtime_error("token file too short");
    Model model(argv[1], devs);
    Decoder dec(model, std::vector<int>(2, np + 64), Decoder::kv_q8_from_env());
    const int V = model.hp().vocab;
    auto run = [&](size_t other) {
      std::vector<uint64_t> h;
      for (int s = 0; s < 2; s++) { dec.select(s); dec.reset(); }
      std::vector<float> lg(V);
      const int slots[2] = {0, 1};
      for (int p = 0; p + 4 <= np; p += 4) {
        int toks[8], pos[2] = {p, p};
        for (int t = 0; t < 4; t++) { toks[t] = ref.tokens[p + t]; toks[4 + t] = ref.tokens[other + p + t]; }
        dec.step_batch(slots, 2, toks, 4, pos);
        uint64_t x = 1469598103934665603ull;
        for (int t = 0; t < 4; t++) {
          dec.logits_to_host(lg.data(), t);
          for (int j = 0; j < V; j++) { uint32_t u; memcpy(&u, &lg[j], 4); x = (x ^ u) * 1099511628211ull; }
        }
        h.push_back(x);
      }
      return h;
    };
    const std::vector<uint64_t> h1 = run((size_t)np), h2 = run((size_t)2 * np);
    int diff = -1;
    for (size_t i = 0; i < h1.size(); i++) if (h1[i] != h2[i]) { diff = (int)i; break; }
    printf("leak test, %zu passes: slot 0 logits %s", h1.size(), diff < 0 ? "bit-identical whatever slot 1 reads\n" : "DIFFER");
    if (diff >= 0) printf(" from pass %d (positions %d..%d)\n", diff, 4 * diff, 4 * diff + 3);
    return 0;
  }
  if (mode == "batch") {
    // Several sequences decoded together (Decoder::spec_step_batch) against each one alone (spec_step).
    // q27_gen <model> <tokens> <devices> <prompt> <gen> batch [B=2]
    // Slot b reads its own prompt (tokens [b * np, (b+1) * np) of the file). Greedy: the tokens of each slot must match
    // its single-sequence run (the batched GEMVs only change the summation order, about 1e-6). Then production sampling:
    // ms per step and total tokens per second, batched against one sequence at a time.
    const int B = argc > 7 ? atoi(argv[7]) : 2;
    const RefFile ref = read_ref(argv[2]);
    if ((size_t)B * np > ref.tokens.size()) throw std::runtime_error("token file too short for the prompts");
    Model model(argv[1], devs);
    Decoder dec(model, std::vector<int>(B, np + ngen + 64), Decoder::kv_q8_from_env());
    std::vector<std::vector<int>> prompts(B);
    // BATCH_SAME=1: every slot reads the first prompt (the slots of one batch must then give the same greedy tokens)
    const bool same = getenv("BATCH_SAME") && getenv("BATCH_SAME")[0] == '1';
    for (int b = 0; b < B; b++) {
      const size_t o = same ? 0 : (size_t)b * np;
      prompts[b].assign(ref.tokens.begin() + o, ref.tokens.begin() + o + np);
    }
    // plain greedy decoding (one token per pass) of each slot: the reference tokens and the top-1 / top-2 logit gaps
    const int V = model.hp().vocab;
    std::vector<std::vector<int>> plain(B);
    std::vector<std::vector<float>> gaps(B);
    for (int b = 0; b < B; b++) {
      dec.select(b);
      dec.reset();
      int p = 0;
      while (p < np) { const int T = (np - p > 4) ? 4 : 1; dec.step(prompts[b].data() + p, T, p); p += T; }
      std::vector<float> lg(V);
      for (int i = 0; i < ngen; i++) {
        dec.logits_to_host(lg.data(), 0);
        const int t = (int)(std::max_element(lg.begin(), lg.end()) - lg.begin());
        float second = -1e30f;
        for (int j = 0; j < V; j++) if (j != t && lg[j] > second) second = lg[j];
        plain[b].push_back(t);
        gaps[b].push_back(lg[t] - second);
        dec.step(t, np + i);
      }
    }
    // Logits check: the first verify pass of every slot, alone and in the batch (greedy, so the drafts are the same).
    // After a step the logits rows hold the verify pass (the catch-up pass does not write them).
    {
      SampleParams sp;
      sp.temp = 0.f;
      std::vector<std::vector<float>> alone(B);
      std::vector<std::vector<int>> toks_alone(B);
      for (int b = 0; b < B; b++) {
        dec.select(b);
        dec.begin(prompts[b], sp);
        int out[4];
        const int n = dec.spec_step(out);
        toks_alone[b].assign(out, out + n);
        alone[b].resize((size_t)4 * V);
        for (int t = 0; t < 4; t++) dec.logits_to_host(alone[b].data() + (size_t)t * V, t);
      }
      int slots[Decoder::kMaxSeq];
      for (int b = 0; b < B; b++) { slots[b] = b; dec.select(b); dec.begin(prompts[b], sp); }
      int out[Decoder::kMaxSeq][Decoder::kMaxT], cnt[Decoder::kMaxSeq];
      dec.spec_step_batch(slots, B, out, cnt);
      std::vector<float> lg(V);
      for (int b = 0; b < B; b++) {
        double md = 0, mx = 0, kld = 0;
        // rows 0 .. n-1 read the same tokens in both runs (the pending token and the accepted drafts); later rows read
        // rejected drafts, which may differ
        const int rows = std::min(cnt[b], (int)toks_alone[b].size());
        for (int t = 0; t < rows; t++) {
          dec.logits_to_host(lg.data(), 4 * b + t);
          const float* a = alone[b].data() + (size_t)t * V;
          double ma = -1e30, mb = -1e30;
          for (int j = 0; j < V; j++) {
            md = std::max(md, (double)fabsf(lg[j] - a[j]));
            mx = std::max(mx, (double)fabsf(lg[j]));
            ma = std::max(ma, (double)a[j]);
            mb = std::max(mb, (double)lg[j]);
          }
          double sa = 0, sb = 0;
          for (int j = 0; j < V; j++) { sa += exp(a[j] - ma); sb += exp(lg[j] - mb); }
          double k = 0;  // KL(alone || batched)
          for (int j = 0; j < V; j++) {
            const double pa = exp(a[j] - ma) / sa;
            if (pa > 0) k += pa * ((a[j] - ma - log(sa)) - (lg[j] - mb - log(sb)));
          }
          kld += k;
        }
        const bool same_toks = cnt[b] == (int)toks_alone[b].size() && std::equal(out[b], out[b] + cnt[b], toks_alone[b].begin());
        printf("logits check slot %d: first verify pass alone vs batched, %d rows: mean KLD %.6f, max abs diff %.4f (max |logit| %.1f), "
               "tokens %s\n", b, rows, rows ? kld / rows : 0.0, md, mx, same_toks ? "same" : "different");
      }
    }
    for (const float temp : {0.f, 1.f}) {
      SampleParams sp;
      sp.temp = temp;
      // one sequence at a time
      std::vector<std::vector<int>> single(B);
      double single_ms = 0;
      int single_steps = 0;
      for (int b = 0; b < B; b++) {
        dec.select(b);
        sp.seed = 7 + b;
        single[b].push_back(dec.begin(prompts[b], sp));
        const auto t0 = clk::now();
        while ((int)single[b].size() < ngen) {
          int out[4];
          const int n = dec.spec_step(out);
          for (int i = 0; i < n; i++) single[b].push_back(out[i]);
          single_steps++;
        }
        single_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        single[b].resize(ngen);
      }
      // all together
      std::vector<std::vector<int>> batched(B);
      for (int b = 0; b < B; b++) {
        dec.select(b);
        sp.seed = 7 + b;
        batched[b].push_back(dec.begin(prompts[b], sp));
      }
      int steps = 0;
      const auto t0 = clk::now();
      for (;;) {
        int slots[Decoder::kMaxSeq], nb = 0;
        for (int b = 0; b < B; b++)
          if ((int)batched[b].size() < ngen) slots[nb++] = b;
        if (nb == 0) break;
        int out[Decoder::kMaxSeq][Decoder::kMaxT], cnt[Decoder::kMaxSeq];
        dec.spec_step_batch(slots, nb, out, cnt);
        for (int i = 0; i < nb; i++)
          for (int k = 0; k < cnt[i]; k++) batched[slots[i]].push_back(out[i][k]);
        steps++;
      }
      const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
      int total = 0;
      for (int b = 0; b < B; b++) {
        batched[b].resize(ngen);
        total += ngen - 1;
        int diff = -1;
        for (int i = 0; i < ngen; i++) if (single[b][i] != batched[b][i]) { diff = i; break; }
        if (temp == 0.f)
          printf("greedy slot %d: single vs batched over %d tokens: %s", b, ngen, diff < 0 ? "IDENTICAL" : "DIFFERENT");
        else
          printf("sampled slot %d (seed %d): single vs batched over %d tokens: %s", b, 7 + b, ngen, diff < 0 ? "same tokens" : "different");
        if (diff >= 0) printf(" (first difference at %d: %d vs %d)", diff, single[b][diff], batched[b][diff]);
        if (temp == 0.f) {  // against plain decoding, with the logit gap where they part
          auto first_diff = [&](const std::vector<int>& v) { for (int i = 0; i < ngen; i++) if (v[i] != plain[b][i]) return i; return -1; };
          const int ds = first_diff(single[b]), db = first_diff(batched[b]);
          printf(" | vs plain: single %d, batched %d", ds, db);
          if (db >= 0) printf(" (plain gap there %.5f)", gaps[b][db]);
          if (ds >= 0) printf(" (single: plain gap there %.5f)", gaps[b][ds]);
          if (same && b > 0) {
            int d0 = -1;
            for (int i = 0; i < ngen; i++) if (batched[b][i] != batched[0][i]) { d0 = i; break; }
            printf(" | vs batched slot 0: %s", d0 < 0 ? "same" : ("differs at " + std::to_string(d0)).c_str());
          }
        }
        printf("\n");
      }
      printf("%s: one at a time %.2f ms/step, %.1f tok/s total | %d together %.2f ms/step, %.1f tok/s total (%.2fx)\n",
             temp == 0.f ? "greedy" : "sample", single_ms / single_steps, total / (single_ms / 1000.0), B, ms / steps,
             total / (ms / 1000.0), (single_ms / ms));
    }
    return 0;
  }
  const RefFile ref = read_ref(argv[2]);
  if (np > (int)ref.tokens.size()) throw std::runtime_error("prompt longer than the token file");
  std::vector<int> prompt(ref.tokens.begin(), ref.tokens.begin() + np);

  Model model(argv[1], devs);
  Decoder dec(model, np + ngen + 64, Decoder::kv_q8_from_env());
  const int V = model.hp().vocab;

  if (mode == "all" || mode == "greedy") {
    // Plain greedy decoding against speculative greedy decoding: MTP drafts, then prompt lookup drafts (match length
    // >= 3, so most steps use them). Second prompt: the first half of the prompt twice, so the model copies and the
    // lookup drafts are long and mostly right.
    std::vector<int> half(prompt.begin(), prompt.begin() + np / 2), twice = half;
    twice.insert(twice.end(), half.begin(), half.end());
    for (const std::vector<int>* pr : {&prompt, &twice}) {
      const int n0 = (int)pr->size();
      std::vector<int> plain;
      std::vector<float> gap;  // top-1 minus top-2 logit at each plain step
      {
        dec.reset();
        int p = 0;
        while (p < n0) {
          const int T = (n0 - p > 4) ? 4 : 1;
          dec.step(pr->data() + p, T, p);
          p += T;
        }
        std::vector<float> lg(V);
        for (int i = 0; i < ngen; i++) {
          dec.logits_to_host(lg.data(), 0);
          const int t = (int)(std::max_element(lg.begin(), lg.end()) - lg.begin());
          float second = -1e30f;
          for (int j = 0; j < V; j++) if (j != t && lg[j] > second) second = lg[j];
          gap.push_back(lg[t] - second);
          plain.push_back(t);
          dec.step(t, n0 + i);
        }
      }
      for (const int look_min : {0, 3}) {
        std::vector<int> spec;
        SampleParams sp; sp.temp = 0.f;
        spec.push_back(dec.begin(*pr, sp));
        NgramLookup L;
        L.push(pr->data(), n0);
        L.push(spec[0]);
        int steps = 0, look_steps = 0;
        while ((int)spec.size() < ngen) {
          int out[4], look[3];
          const LookupHit h = look_min > 0 ? L.propose(look, 3) : LookupHit{};
          const bool use = h.n > 0 && h.match >= look_min;
          for (int i = h.n; use && i < 3; i++) look[i] = look[h.n - 1];
          const int n = dec.spec_step(out, use ? look : nullptr);
          for (int i = 0; i < n; i++) { spec.push_back(out[i]); L.push(out[i]); }
          steps++;
          look_steps += use;
        }
        spec.resize(ngen);
        int first_diff = -1;
        for (int i = 0; i < ngen; i++) if (plain[i] != spec[i]) { first_diff = i; break; }
        printf("greedy (%s prompt, %s drafts): plain vs speculative over %d tokens: %s", pr == &prompt ? "file" : "repeated",
               look_min ? "lookup" : "MTP", ngen, first_diff < 0 ? "IDENTICAL" : "DIFFERENT");
        if (first_diff >= 0) {
          printf(" (first difference at %d: %d vs %d, plain top-1/top-2 logit gap %.5f", first_diff, plain[first_diff],
                 spec[first_diff], gap[first_diff]);
          float mg = 1e30f;
          for (int i = 0; i < first_diff; i++) mg = std::min(mg, gap[i]);
          printf(", smallest gap before it %.5f)", mg);
        }
        printf("; speculative steps %d (lookup %d), tokens per step %.2f\n", steps, look_steps, (double)(ngen - 1) / steps);
      }
    }
  }
  if (mode == "all" || mode == "sample") {
    SampleParams sp;  // temp 1.0, top-k 20, top-p 0.95, draft top-k 10
    for (int run = 0; run < 3; run++) {
      sp.seed = 1000 + run;
      std::vector<int> toks;
      auto t0 = clk::now();
      toks.push_back(dec.begin(prompt, sp));
      prof::report("prompt (prefill batches)");
      const double t_prompt = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
      int steps = 0;
      auto t1 = clk::now();
      while ((int)toks.size() < ngen) {
        int out[4];
        const int n = dec.spec_step(out);
        for (int i = 0; i < n; i++) toks.push_back(out[i]);
        steps++;
      }
      const double ms = std::chrono::duration<double, std::milli>(clk::now() - t1).count();
      const int gen = (int)toks.size() - 1;
      printf("sample run %d: prompt %d tok in %.0f ms | %d tokens in %d steps: %.2f ms/step, %.2f tok/step, %.1f tok/s\n",
             run, np, t_prompt, gen, steps, ms / steps, (double)gen / steps, gen / (ms / 1000.0));
      prof::report("sample step");
    }
  }
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
