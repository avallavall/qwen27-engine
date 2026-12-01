// Bench and check the decode GEMV on real tensors of the model.
// Usage: bench_gemv <model.gguf> [device=1] [out_dir=bench/out]
// For every (type, shape) group of supported main-model tensors: upload and repack several tensors
// (more than the 32 MB L2 in total), time 1/2/4 columns, and write the first tensor's inputs and
// outputs to <out_dir>/check_<type>_<K>x<N>.bin for tools/check_gemv.py.
#include "common.cuh"
#include "gguf.h"
#include "qmat.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace q27;

int main(int argc, char** argv) try {
  if (argc < 2) { fprintf(stderr, "usage: bench_gemv <model.gguf> [device] [out_dir]\n"); return 1; }
  const int dev = argc > 2 ? atoi(argv[2]) : 1;
  const std::string out_dir = argc > 3 ? argv[3] : "bench/out";
  CK(cudaSetDevice(dev));
  GGUF g(argv[1]);

  // Optional filter: BENCH_ONLY=<type>:<K>:<N>[:<nc>], for example IQ3_S:17408:5120:1
  std::string only_type; int64_t only_k = 0, only_n = 0; int only_nc = 0;
  if (const char* f = getenv("BENCH_ONLY")) {
    char tb[32] = {0}; long long k = 0, n = 0; int nc = 0;
    if (sscanf(f, "%31[^:]:%lld:%lld:%d", tb, &k, &n, &nc) >= 3) { only_type = tb; only_k = k; only_n = n; only_nc = nc; }
  }
  std::map<std::tuple<int, int64_t, int64_t>, std::vector<const GTensor*>> groups;
  for (const auto& t : g.tensors()) {
    if (t.name.rfind("blk.", 0) != 0) continue;  // blk.64 included: it has the only Q6_K tensors
    if (t.n_dims != 2 || !qmat_supported(t.type) || t.ne[1] % 8 || t.ne[0] % 256) continue;
    if (!only_type.empty() && (only_type != gtype_name(t.type) || only_k != t.ne[0] || only_n != t.ne[1])) continue;
    groups[{(int)t.type, t.ne[0], t.ne[1]}].push_back(&t);
  }

  size_t scratch_bytes = 0;
  for (const auto& t : g.tensors()) scratch_bytes = std::max(scratch_bytes, (size_t)t.nbytes);
  scratch_bytes = std::min(scratch_bytes, (size_t)256 << 20);
  void* scratch; CK(cudaMalloc(&scratch, scratch_bytes));
  cudaStream_t s; CK(cudaStreamCreate(&s));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

  const int NCMAX = 16;  // columns timed (a batch of 4 sequences x 4 tokens); the check file keeps 4
  const int NCHK = 4;
  int64_t kmax = 0, nmax = 0;
  for (auto& kv : groups) { kmax = std::max(kmax, std::get<1>(kv.first)); nmax = std::max(nmax, std::get<2>(kv.first)); }
  float *x, *xd, *xs, *y, *y2; int8_t* xq;
  CK(cudaMalloc(&x, sizeof(float) * NCMAX * kmax));
  CK(cudaMalloc(&xd, sizeof(float) * NCMAX * kmax / 32));
  CK(cudaMalloc(&xs, sizeof(float) * NCMAX * kmax / 16));
  CK(cudaMalloc(&xq, NCMAX * kmax));
  CK(cudaMalloc(&y, sizeof(float) * NCMAX * nmax));
  CK(cudaMalloc(&y2, sizeof(float) * NCMAX * nmax));

  printf("%-8s %6s %6s %3s %4s %10s %9s %9s\n", "type", "K", "N", "nc", "mats", "us/matrix", "GB/s", "GB/s_gguf");
  for (auto& [key, list] : groups) {
    const GType type = (GType)std::get<0>(key);
    const int K = (int)std::get<1>(key), N = (int)std::get<2>(key);
    // enough matrices to exceed L2 several times
    std::vector<QMat> mats;
    size_t total = 0, total_gguf = 0;
    for (const GTensor* t : list) {
      mats.push_back(qmat_upload(*t, 0, N, scratch, scratch_bytes, s));
      total += mats.back().bytes;
      total_gguf += t->nbytes;
      if (total > ((size_t)160 << 20) && mats.size() >= 4) break;
    }
    CK(cudaStreamSynchronize(s));

    // activations: normal values with 1% outliers x5, fixed seed
    std::vector<float> hx((size_t)NCMAX * K);
    std::mt19937 rng(1234 + K);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    for (auto& v : hx) { v = nd(rng); if (ud(rng) < 0.01f) v *= 5.f; }
    CK(cudaMemcpy(x, hx.data(), sizeof(float) * hx.size(), cudaMemcpyHostToDevice));
    quantize_q8_1(x, xq, xd, K, NCMAX, s, xs);

    auto timed = [&](const char* what, int nc, auto&& fn) {
      for (auto& m : mats) fn(m);
      const int rounds = 10;
      CK(cudaEventRecord(e0, s));
      for (int r = 0; r < rounds; r++)
        for (auto& m : mats) fn(m);
      CK(cudaEventRecord(e1, s));
      CK(cudaEventSynchronize(e1));
      float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
      const double sec = ms / 1e3 / rounds;
      printf("%-8s %6d %6d %3d %4zu %10.1f %9.1f %9.1f %s\n", gtype_name(type), K, N, nc, mats.size(),
             sec * 1e6 / mats.size(), total / sec / 1e9, total_gguf / sec / 1e9, what);
    };
    for (int nc : {1, 2, 4, 8, 12, 16}) {
      if (only_nc && nc != only_nc) continue;
      timed("gemv", nc, [&](const QMat& m) { qgemv(m, xq, xd, y, nc, s); });
    }
    if (N % 128 == 0 && !getenv("BENCH_NO_GEMM"))
      for (int M : {8, 16}) {
        if (only_nc && M != only_nc) continue;
        timed("gemm", M, [&](const QMat& m) { qgemm(m, xq, xd, xs, y, M, s); });
      }
    // the 8-column kernel against two 4-column runs (the same per-column sums: expect equal values)
    {
      qgemv(mats[0], xq, xd, y, 8, s);
      qgemv(mats[0], xq, xd, y2, 4, s);
      qgemv(mats[0], xq + (size_t)4 * K, xd + (size_t)4 * (K / 32), y2 + (size_t)4 * N, 4, s);
      CK(cudaStreamSynchronize(s));
      std::vector<float> a((size_t)8 * N), b((size_t)8 * N);
      CK(cudaMemcpy(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost));
      double md = 0, mr = 0;
      for (size_t i = 0; i < a.size(); i++) { md = std::max(md, (double)fabsf(a[i] - b[i])); mr = std::max(mr, (double)fabsf(b[i])); }
      printf("  check nc 8 vs 2 x 4: max abs diff %.3g (max |y| %.3g)\n", md, mr);
      // 16 columns (two column groups in one launch) against two 8-column launches: the same sums, expect 0
      qgemv(mats[0], xq, xd, y, 16, s);
      qgemv(mats[0], xq, xd, y2, 8, s);
      qgemv(mats[0], xq + (size_t)8 * K, xd + (size_t)8 * (K / 32), y2 + (size_t)8 * N, 8, s);
      CK(cudaStreamSynchronize(s));
      std::vector<float> c((size_t)16 * N), d((size_t)16 * N);
      CK(cudaMemcpy(c.data(), y, c.size() * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(d.data(), y2, d.size() * 4, cudaMemcpyDeviceToHost));
      double m16 = 0;
      for (size_t i = 0; i < c.size(); i++) m16 = std::max(m16, (double)fabsf(c[i] - d[i]));
      printf("  check nc 16 vs 2 x 8: max abs diff %.3g\n", m16);
    }

    // check data for the first matrix, 4 columns
    qgemv(mats[0], xq, xd, y, NCHK, s);
    CK(cudaStreamSynchronize(s));
    std::vector<int8_t> hq((size_t)NCHK * K);
    std::vector<float> hd((size_t)NCHK * K / 32), hy((size_t)NCHK * N);
    CK(cudaMemcpy(hq.data(), xq, hq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hd.data(), xd, hd.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hy.data(), y, hy.size() * 4, cudaMemcpyDeviceToHost));
    const std::string fn = out_dir + "/check_" + gtype_name(type) + "_" + std::to_string(K) + "x" + std::to_string(N) + ".bin";
    FILE* f = fopen(fn.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + fn);
    const std::string& name = list[0]->name;
    int32_t hdr[4] = {(int32_t)name.size(), N, K, NCHK};
    fwrite(hdr, 4, 4, f);
    fwrite(name.data(), 1, name.size(), f);
    fwrite(hq.data(), 1, hq.size(), f);
    fwrite(hd.data(), 4, hd.size(), f);
    fwrite(hy.data(), 4, hy.size(), f);
    fclose(f);

    for (auto& m : mats) qmat_free(m);
  }
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
