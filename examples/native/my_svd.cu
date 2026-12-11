// Template: your SVD with your own CUDA kernel (real float32/float64 matrices, GPU only).
//
//     python -m svdlab check examples/native/my_svd.cu --device cuda --compare torch
//
// One-sided Jacobi: each round of a sweep rotates n/2 disjoint column pairs; one thread
// block per pair computes <w_p,w_p>, <w_q,w_q>, <w_p,w_q> and applies the rotation to the
// columns p, q of W and V. W and V are stored transposed as (n, m) and (n, n) so threads
// read and write each column contiguously. The host loops over rounds and sweeps.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <tuple>
#include <vector>

using torch::Tensor;
constexpr int THREADS = 256;

template <typename T>
__global__ void rotate_pairs(T* wt, T* vt, int64_t m, int64_t n, const int64_t* P, const int64_t* Q, T tol,
                             T* correlation) {
  const int64_t p = P[blockIdx.x], q = Q[blockIdx.x];
  T* wp = wt + p * m;
  T* wq = wt + q * m;
  __shared__ T sa[THREADS], sb[THREADS], sg[THREADS];
  __shared__ T c, s;
  T a = 0, b = 0, g = 0;
  for (int64_t i = threadIdx.x; i < m; i += blockDim.x) {
    T x = wp[i], y = wq[i];
    a += x * x; b += y * y; g += x * y;
  }
  sa[threadIdx.x] = a; sb[threadIdx.x] = b; sg[threadIdx.x] = g;
  __syncthreads();
  for (int half = blockDim.x / 2; half > 0; half /= 2) {
    if (threadIdx.x < half) {
      sa[threadIdx.x] += sa[threadIdx.x + half];
      sb[threadIdx.x] += sb[threadIdx.x + half];
      sg[threadIdx.x] += sg[threadIdx.x + half];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    T alpha = sa[0], beta = sb[0], gamma = sg[0];
    T denom = sqrt(alpha) * sqrt(beta);
    T corr = denom > 0 ? fabs(gamma) / denom : T(0);
    correlation[blockIdx.x] = corr;
    if (corr > tol) {
      T zeta = (beta - alpha) / (2 * gamma);
      T t = (zeta >= 0 ? T(1) : T(-1)) / (fabs(zeta) + sqrt(1 + zeta * zeta));
      c = 1 / sqrt(1 + t * t);
      s = c * t;
    } else {
      c = 1; s = 0;
    }
  }
  __syncthreads();
  if (s == 0) return;
  for (int64_t i = threadIdx.x; i < m; i += blockDim.x) {
    T x = wp[i], y = wq[i];
    wp[i] = c * x - s * y;
    wq[i] = s * x + c * y;
  }
  T* vp = vt + p * n;
  T* vq = vt + q * n;
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    T x = vp[i], y = vq[i];
    vp[i] = c * x - s * y;
    vq[i] = s * x + c * y;
  }
}

static Tensor complete_null_columns(Tensor u, Tensor keep) {
  u = torch::where(keep.unsqueeze(0), u, torch::zeros_like(u));
  Tensor missing = torch::nonzero(~keep).flatten().cpu();
  auto acc = missing.accessor<int64_t, 1>();
  for (int64_t i = 0; i < missing.size(0); ++i) {
    int64_t j = acc[i];
    int64_t row = (1 - u.square().sum(1)).argmax().item<int64_t>();
    Tensor col = torch::zeros({u.size(0)}, u.options());
    col.index_put_({row}, 1);
    for (int pass = 0; pass < 2; ++pass) {
      col = col - torch::mv(u, torch::mv(u.t(), col));
    }
    u.select(1, j).copy_(col / col.square().sum().sqrt());
  }
  return u;
}

std::tuple<Tensor, Tensor, Tensor> svd(Tensor a, int64_t rank) {
  TORCH_CHECK(a.is_cuda(), "this example runs on the GPU: use --device cuda");
  TORCH_CHECK(a.dim() == 2 && !a.is_complex(), "this example supports real float32/float64 matrices");
  const bool wide = a.size(0) < a.size(1);
  // Store W transposed as (n, m) so each column is contiguous in memory.
  Tensor wt = wide ? a.contiguous().clone() : a.t().contiguous();
  const int64_t n = wt.size(0), m = wt.size(1);
  Tensor vt = torch::eye(n, wt.options());

  // Round-robin schedule packed into a single H2D transfer: [2, num_rounds, pairs_per_round].
  const int64_t pairs_per_round = n / 2;
  const int64_t num_players = n + n % 2;
  const int64_t num_rounds = pairs_per_round > 0 ? num_players - 1 : 0;
  if (pairs_per_round > 0) {
    std::vector<int64_t> players(num_players);
    std::iota(players.begin(), players.end(), 0);
    std::vector<int64_t> host_pairs(2 * num_rounds * pairs_per_round);
    int64_t* host_p = host_pairs.data();
    int64_t* host_q = host_pairs.data() + num_rounds * pairs_per_round;
    for (int64_t r = 0; r < num_rounds; ++r) {
      int64_t idx = 0;
      for (int64_t i = 0; i < num_players / 2; ++i) {
        int64_t x = players[i], y = players[num_players - 1 - i];
        if (std::max(x, y) < n) {
          host_p[r * pairs_per_round + idx] = std::min(x, y);
          host_q[r * pairs_per_round + idx] = std::max(x, y);
          ++idx;
        }
      }
      std::rotate(players.begin() + 1, players.end() - 1, players.end());
    }
    Tensor schedule = torch::tensor(host_pairs, torch::kInt64).to(wt.device());
    const int64_t* all_p = schedule.data_ptr<int64_t>();
    const int64_t* all_q = all_p + num_rounds * pairs_per_round;
    Tensor correlation = torch::empty({num_rounds * pairs_per_round}, wt.options());
    auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(wt.scalar_type(), "jacobi_svd", [&] {
      const scalar_t tol = 10 * std::numeric_limits<scalar_t>::epsilon();
      scalar_t* wt_ptr = wt.data_ptr<scalar_t>();
      scalar_t* vt_ptr = vt.data_ptr<scalar_t>();
      scalar_t* corr_ptr = correlation.data_ptr<scalar_t>();
      for (int sweep = 0; sweep < 60; ++sweep) {
        for (int64_t r = 0; r < num_rounds; ++r) {
          const int64_t offset = r * pairs_per_round;
          rotate_pairs<scalar_t><<<pairs_per_round, THREADS, 0, stream>>>(
              wt_ptr, vt_ptr, m, n, all_p + offset, all_q + offset, tol, corr_ptr + offset);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        if (correlation.max().item<double>() <= tol) break;
      }
    });
  }

  const int64_t k = std::min(rank, n);
  Tensor sigma = wt.square().sum(1).sqrt();
  Tensor order = sigma.argsort(0, /*descending=*/true).narrow(0, 0, k);
  sigma = sigma.index_select(0, order);
  Tensor ut = wt.index_select(0, order);
  Tensor vh = vt.index_select(0, order);
  const double eps = wt.scalar_type() == torch::kDouble
      ? std::numeric_limits<double>::epsilon()
      : static_cast<double>(std::numeric_limits<float>::epsilon());
  Tensor keep = k > 0 ? (sigma > eps * sigma[0]) : torch::ones({0}, sigma.options().dtype(torch::kBool));
  ut = ut / torch::where(keep, sigma, torch::ones_like(sigma)).unsqueeze(1);
  Tensor u = ut.t().contiguous();
  if (!keep.all().item<bool>()) {
    u = complete_null_columns(u, keep);
    sigma = torch::where(keep, sigma, torch::zeros_like(sigma));
  }
  if (wide) return {vh.t().contiguous(), sigma, u.t().contiguous()};
  return {u, sigma, vh};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("svd", &svd, "one-sided Jacobi SVD with a CUDA kernel"); }
