// Prompt lookup on recorded Qwen Code turns (CPU only): how often would a lookup draft have been right?
// Usage: lookup_sim <model.gguf> <samples.jsonl> <out prefix> [max_cand=16] [max_samples=0]
//                   [dump.bin count min_len max_len]
// The dump option writes `count` prompts (min_len..max_len tokens, recorded output of 100+ tokens, spread evenly over
// the samples) for `q27_gen ... replay`: int32 count, then per prompt int32 length and the tokens.
// samples.jsonl: from bench\lookup_data.py. Each sample is rendered with the chat template (prompt = the context
// with the generation prompt; output = the rest of the rendering with the recorded assistant turn) and tokenized.
// Then, at every output position i, NgramLookup proposes up to 7 tokens from prompt + output[0, i).
// Writes <prefix>.pos: uint8 [match length (0..64), leading tokens right (0..7), tokens proposed (0..7), region]
// per output position (region: 0 reasoning, 1 content, 2 tool call), and <prefix>.idx: int32 [file, sample,
// prompt tokens, output tokens] per sample. bench\lookup_policy.py reads both.
#include <atomic>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "chat_template.h"
#include "gguf.h"
#include "lookup.h"
#include "tokenizer.h"

using q27::ojson;

namespace {
struct Job { int file, sample; ojson msgs, out; };
struct Res { int file = 0, sample = 0, np = 0, no = 0; std::vector<uint8_t> pos; std::vector<int> prompt; bool ok = false; };
}  // namespace

int main(int argc, char** argv) try {
  if (argc < 4) {
    fprintf(stderr, "usage: lookup_sim <model.gguf> <samples.jsonl> <out prefix> [max_cand=16] [max_samples=0]\n");
    return 1;
  }
  const int max_cand = argc > 4 ? atoi(argv[4]) : 16;
  const int max_samples = argc > 5 ? atoi(argv[5]) : 0;
  const std::string dump = argc > 9 ? argv[6] : "";
  const int dump_n = argc > 9 ? atoi(argv[7]) : 0, dump_min = argc > 9 ? atoi(argv[8]) : 0,
            dump_max = argc > 9 ? atoi(argv[9]) : 0;
  q27::GGUF g(argv[1]);
  q27::Tokenizer tok(g);
  const int t_end_think = tok.find("</think>"), t_call = tok.find("<tool_call>"), t_call_end = tok.find("</tool_call>");

  std::ifstream in(argv[2], std::ios::binary);
  std::string line;
  std::getline(in, line);
  const ojson head = ojson::parse(line);
  const ojson sys_msg = ojson{{"role", "system"}, {"content", head["system"]}};
  const ojson tools = head["tools"];
  std::vector<Job> jobs;
  int fi = 0;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    const ojson f = ojson::parse(line);
    const ojson& msgs = f["msgs"];
    int si = 0;
    for (const auto& s : f["samples"]) {
      Job j{fi, si++, ojson::array(), msgs[s["out"].get<int>()]};
      j.msgs.push_back(sys_msg);
      for (const auto& i : s["ctx"]) j.msgs.push_back(msgs[i.get<int>()]);
      jobs.push_back(std::move(j));
    }
    fi++;
  }
  if (max_samples > 0 && (int)jobs.size() > max_samples) {  // spread the subset over all files
    std::vector<Job> sub;
    for (int i = 0; i < max_samples; i++) sub.push_back(std::move(jobs[(size_t)i * jobs.size() / max_samples]));
    jobs.swap(sub);
  }
  fprintf(stderr, "%zu samples from %d files\n", jobs.size(), fi);

  std::vector<Res> res(jobs.size());
  std::atomic<int> next{0}, skipped{0};
  auto work = [&]() {
    q27::NgramLookup L(max_cand);
    for (int k; (k = next++) < (int)jobs.size();) {
      Job& j = jobs[k];
      Res& r = res[k];
      r.file = j.file;
      r.sample = j.sample;
      try {
        q27::TemplateOptions po, fo;
        fo.add_generation_prompt = false;
        const ojson ctx = q27::normalize_messages(j.msgs);
        ojson full = j.msgs;
        full.push_back(j.out);
        const std::string prompt = q27::render_chat(ctx, tools, po);
        std::string all = q27::render_chat(q27::normalize_messages(full), tools, fo);
        if (all.compare(0, prompt.size(), prompt) != 0) { skipped++; continue; }
        std::string out = all.substr(prompt.size());
        const size_t e = out.rfind("<|im_end|>");
        if (e != std::string::npos) out.resize(e + 10);  // keep the end token: the model writes it too
        const std::vector<int> P = tok.encode(prompt, true), O = tok.encode(out, true);
        r.np = (int)P.size();
        r.no = (int)O.size();
        if (!dump.empty() && r.np >= dump_min && r.np <= dump_max && r.no >= 100) r.prompt = P;
        r.pos.resize((size_t)4 * O.size());
        L.clear();
        L.push(P.data(), (int)P.size());
        int region = 0;
        int buf[8];
        for (size_t i = 0; i < O.size(); i++) {
          const q27::LookupHit h = L.propose(buf, 7);
          int m = 0;
          while (m < h.n && i + m < O.size() && buf[m] == O[i + m]) m++;
          uint8_t* q = &r.pos[4 * i];
          q[0] = (uint8_t)h.match;
          q[1] = (uint8_t)m;
          q[2] = (uint8_t)h.n;
          q[3] = (uint8_t)region;
          const int t = O[i];
          if (t == t_end_think) region = 1;
          else if (t == t_call) region = 2;
          else if (t == t_call_end) region = 1;
          L.push(t);
        }
        r.ok = true;
      } catch (const std::exception&) {
        skipped++;
      }
    }
  };
  std::vector<std::thread> th;
  const int nt = std::max(1u, std::thread::hardware_concurrency());
  for (int i = 0; i < nt; i++) th.emplace_back(work);
  for (auto& t : th) t.join();

  std::ofstream fp(std::string(argv[3]) + ".pos", std::ios::binary), fx(std::string(argv[3]) + ".idx", std::ios::binary);
  long long n_out = 0, n_prompt = 0, n_hit = 0, n_m1 = 0;
  int n_ok = 0;
  for (const Res& r : res) {
    if (!r.ok) continue;
    n_ok++;
    const int idx[4] = {r.file, r.sample, r.np, r.no};
    fx.write((const char*)idx, sizeof(idx));
    fp.write((const char*)r.pos.data(), r.pos.size());
    n_out += r.no;
    n_prompt += r.np;
    for (int i = 0; i < r.no; i++) { n_hit += r.pos[4 * i + 2] > 0; n_m1 += r.pos[4 * i + 1] > 0; }
  }
  fprintf(stderr, "%d samples used, %d skipped; prompt tokens %lld, output tokens %lld\n", n_ok, (int)skipped, n_prompt,
          n_out);
  fprintf(stderr, "positions with a proposal %.1f%%, first proposed token right %.1f%% of all positions\n",
          100.0 * n_hit / std::max(1LL, n_out), 100.0 * n_m1 / std::max(1LL, n_out));
  if (!dump.empty()) {
    std::vector<const Res*> el;
    for (const Res& r : res) if (r.ok && !r.prompt.empty()) el.push_back(&r);
    const int n = std::min(dump_n, (int)el.size());
    std::ofstream fd(dump, std::ios::binary);
    const int32_t cnt = n;
    fd.write((const char*)&cnt, 4);
    for (int i = 0; i < n; i++) {
      const Res& r = *el[(size_t)i * el.size() / n];
      const int32_t len = (int32_t)r.prompt.size();
      fd.write((const char*)&len, 4);
      fd.write((const char*)r.prompt.data(), (std::streamsize)len * 4);
    }
    fprintf(stderr, "wrote %d of %zu eligible prompts to %s\n", n, el.size(), dump.c_str());
  }
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
