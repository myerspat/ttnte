#pragma once

#include "ttnte/cad/patch_math.cuh"
#include <ATen/Dispatch.h>
#include <torch/torch.h>

namespace ttnte::cad::patch {

inline std::tuple<torch::Tensor, torch::Tensor> launch_knot_insert_cpu(
  const torch::Tensor& Pw, // (n0+1, n1+1, ..., nk+1, ..., nd+1, dim)
  const torch::Tensor& U,  // knot vector for direction `dir`
  const torch::Tensor& X,  // knots to insert, length r+1
  int64_t p,               // degree in direction `dir`
  int64_t a, int64_t b,    // span indices
  int64_t dir)             // which parametric direction to insert along
{

  // Check they are on the same device
  TORCH_CHECK(U.device() == X.device(), "U and X must be on the same device");
  TORCH_CHECK(U.device() == Pw.device(), "U and Pw must be on the same device");

  // Check data type match
  TORCH_CHECK(U.scalar_type() == X.scalar_type(),
    "U, and X must be the same scalar type");

  TORCH_CHECK(
    Pw.dim() >= 2, "Pw must have at least one parametric dim + component dim");
  TORCH_CHECK(dir < Pw.dim() - 1, "dir must index a parametric dimension");

  const int64_t n_param_dims = Pw.dim() - 1; // number of parametric axes
  const int64_t dim = Pw.size(-1);           // spatial components (e.g. 4)
  const int64_t n = Pw.size(dir) - 1;        // control points along dir
  const int64_t r = X.size(0) - 1;           // r+1 knots to insert

  // Build output shape: same as Pw except dir axis grows by r+1
  auto out_shape = Pw.sizes().vec();
  out_shape[dir] += (r + 1);
  auto Qw = torch::empty(out_shape, Pw.options());
  auto Ubar = torch::empty({U.size(0) + r + 1}, U.options()); // adjusted below

  // Make tensors contiguous
  auto Pw_c = Pw.contiguous();
  auto U_c = U.contiguous();
  auto X_c = X.contiguous();

  // Total number of fibers = product of all parametric dims except dir
  int64_t n_fibers = 1;
  for (int64_t ax = 0; ax < n_param_dims; ++ax) {
    if (ax != dir)
      n_fibers *= Pw.size(ax);
  }

  // Strides in the flattened fiber-index space.
  // fiber_strides[ax] = product of sizes of axes (ax+1 .. n_param_dims-1)
  //                     excluding dir, in the non-dir axis ordering.
  std::vector<int64_t> non_dir_sizes;
  non_dir_sizes.reserve(n_param_dims - 1);
  for (int64_t ax = 0; ax < n_param_dims; ++ax) {
    if (ax != dir)
      non_dir_sizes.push_back(Pw.size(ax));
  }
  std::vector<int64_t> fiber_strides(non_dir_sizes.size());
  {
    int64_t s = 1;
    for (int64_t ax = (int64_t)fiber_strides.size() - 1; ax >= 0; --ax) {
      fiber_strides[ax] = s;
      s *= non_dir_sizes[ax];
    }
  }

  // Pw strides (contiguous, including the component dim)
  // pw_stride[ax] = number of scalars to advance when ax index increments by 1
  std::vector<int64_t> pw_strides(Pw.dim());
  {
    int64_t s = 1;
    for (int64_t ax = Pw.dim() - 1; ax >= 0; --ax) {
      pw_strides[ax] = s;
      s *= Pw.size(ax);
    }
  }
  std::vector<int64_t> qw_strides(Qw.dim());
  {
    int64_t s = 1;
    for (int64_t ax = Qw.dim() - 1; ax >= 0; --ax) {
      qw_strides[ax] = s;
      s *= Qw.size(ax);
    }
  }

  // Account for both single and double precision
  AT_DISPATCH_FLOATING_TYPES(Pw.scalar_type(), "knot_insert_nd_cpu", [&] {
    const scalar_t* U_ptr = U_c.data_ptr<scalar_t>();
    const scalar_t* X_ptr = X_c.data_ptr<scalar_t>();
    const scalar_t* Pw_ptr = Pw_c.data_ptr<scalar_t>();
    scalar_t* Qw_ptr = Qw.data_ptr<scalar_t>();
    scalar_t* Ubar_ptr = Ubar.data_ptr<scalar_t>();

    // Compute Ubar once - shared across all fibers
    const int64_t m = n + p + 1;
    for (int64_t j = 0; j <= a; ++j)
      Ubar_ptr[j] = U_ptr[j];
    for (int64_t j = b + p; j <= m; ++j)
      Ubar_ptr[j + r + 1] = U_ptr[j];

    {
      int64_t ii = b + p - 1;
      int64_t kk = b + p + r;

      for (int64_t j = r; j >= 0; --j) {
        while (X_ptr[j] <= U_ptr[ii] && ii > a) {
          Ubar_ptr[kk] = U_ptr[ii];
          kk--;
          ii--;
        }

        Ubar_ptr[kk] = X_ptr[j];
        kk--;
      }
    }

    // Parallelize over fibers
    at::parallel_for(0, n_fibers, 0, [&](int64_t beg, int64_t end) {
      for (int64_t f = beg; f < end; ++f) {

        // Decode flat fiber index f -> per-axis indices (excluding dir)
        // Then compute the base pointer offset into Pw and Qw for this fiber.
        // The fiber is a 1D array of (n+1) control points along `dir`.

        int64_t pw_base = 0;
        int64_t qw_base = 0;
        {
          int64_t rem = f;
          int64_t non_dir_ax = 0;
          for (int64_t ax = 0; ax < n_param_dims; ++ax) {
            if (ax == dir)
              continue;
            int64_t idx = rem / fiber_strides[non_dir_ax];
            rem %= fiber_strides[non_dir_ax];
            pw_base += idx * pw_strides[ax];
            qw_base += idx * qw_strides[ax];
            ++non_dir_ax;
          }
        }

        // Within this fiber, consecutive control points are separated by
        // pw_strides[dir] scalars (not necessarily 1 — dir may not be last)
        const int64_t pw_step = pw_strides[dir]; // stride along dir in Pw
        const int64_t qw_step = qw_strides[dir]; // stride along dir in Qw

        // Generalization of Algorithim 5.5 from NURBS Book to work over
        // parrallelization
        patch::knot_insertion(dir, a, b, n, p, r, pw_step, qw_step, pw_base,
          qw_base, dim, U_ptr, X_ptr, Ubar_ptr, Pw_ptr, Qw_ptr);
      }
    });
  });

  return {Qw, Ubar};
}

/// @brief Degree elevation of a clamped B-spline/NURBS along one parametric
/// direction by t (Piegl & Tiller, The NURBS Book, Algorithm A5.9): Bezier
/// segments are extracted by knot insertion, elevated, and the inserted
/// knots removed again, so every distinct knot's multiplicity grows by t.
/// The control points are homogeneous (weighted) for NURBS; the algorithm is
/// linear in them, so every other parametric index and component is
/// elevated at once as one row of length M.
/// @param Pw Control points (n0 + 1, ..., nd + 1, dim).
/// @param U Clamped knot vector along `dir` (n + p + 2 knots).
/// @param p Degree along `dir`.
/// @param t Degree increase (> 0).
/// @param dir Parametric direction.
/// @return The elevated control points and knot vector.
inline std::tuple<torch::Tensor, torch::Tensor> launch_degree_elevate_cpu(
  const torch::Tensor& Pw, const torch::Tensor& U, int64_t p, int64_t t,
  int64_t dir)
{
  TORCH_CHECK(U.device() == Pw.device(), "U and Pw must be on the same device");
  TORCH_CHECK(U.scalar_type() == Pw.scalar_type(),
    "U and Pw must be the same scalar type");
  TORCH_CHECK(t > 0, "The degree increase must be positive");
  TORCH_CHECK(dir < Pw.dim() - 1, "dir must index a parametric dimension");

  // Rows along dir, everything else flattened into columns
  auto P = Pw.movedim(dir, 0);
  const auto moved_shape = P.sizes().vec();
  const int64_t n = P.size(0) - 1;
  P = P.reshape({n + 1, -1}).contiguous();
  const int64_t M = P.size(1);
  auto Uc = U.contiguous();
  const int64_t m = n + p + 1;
  TORCH_CHECK(Uc.numel() == m + 1, "Knot vector length must be n + p + 2");

  // Output sizes: each of the s + 2 distinct knots gains t copies, and the
  // control points t per Bezier segment boundary (s interior knots)
  int64_t s = 0;
  AT_DISPATCH_FLOATING_TYPES(Uc.scalar_type(), "degree_elevate_count", [&] {
    const scalar_t* u = Uc.data_ptr<scalar_t>();
    for (int64_t i = p + 1; i < m - p; i++)
      if (u[i] != u[i - 1])
        s++;
  });
  const int64_t ph = p + t;
  const int64_t num_ctrl = n + 1 + t * (s + 1);
  const int64_t num_knots = m + 1 + t * (s + 2);
  auto Qw = torch::zeros({num_ctrl, M}, P.options());
  auto Uh = torch::zeros({num_knots}, Uc.options());

  // Binomial coefficients up to ph
  std::vector<std::vector<double>> bin(ph + 1, std::vector<double>(ph + 1, 0));
  for (int64_t i = 0; i <= ph; i++) {
    bin[i][0] = 1.0;
    for (int64_t j = 1; j <= i; j++)
      bin[i][j] = bin[i - 1][j - 1] + (j < i ? bin[i - 1][j] : 0.0);
  }

  AT_DISPATCH_FLOATING_TYPES(P.scalar_type(), "degree_elevate_cpu", [&] {
    const scalar_t* u = Uc.data_ptr<scalar_t>();
    const scalar_t* pw = P.data_ptr<scalar_t>();
    scalar_t* qw = Qw.data_ptr<scalar_t>();
    scalar_t* uh = Uh.data_ptr<scalar_t>();

    // Rows of length M: dst = a * x + b * y
    auto row = [M](auto* base, int64_t i) { return base + i * M; };
    auto combine = [M](scalar_t* dst, scalar_t a, const scalar_t* x, scalar_t b,
                     const scalar_t* y) {
      for (int64_t c = 0; c < M; c++)
        dst[c] = a * x[c] + b * y[c];
    };
    auto copy = [M](scalar_t* dst, const scalar_t* src) {
      std::copy(src, src + M, dst);
    };

    // Coefficients of the Bezier degree elevation
    const int64_t ph2 = ph / 2;
    std::vector<std::vector<scalar_t>> bezalfs(
      ph + 1, std::vector<scalar_t>(p + 1, 0));
    bezalfs[0][0] = bezalfs[ph][p] = 1;
    for (int64_t i = 1; i <= ph2; i++) {
      const double inv = 1.0 / bin[ph][i];
      for (int64_t j = std::max<int64_t>(0, i - t); j <= std::min(p, i); j++)
        bezalfs[i][j] = static_cast<scalar_t>(inv * bin[p][j] * bin[t][i - j]);
    }
    for (int64_t i = ph2 + 1; i <= ph - 1; i++)
      for (int64_t j = std::max<int64_t>(0, i - t); j <= std::min(p, i); j++)
        bezalfs[i][j] = bezalfs[ph - i][p - j];

    std::vector<scalar_t> bpts((p + 1) * M), ebpts((ph + 1) * M),
      next_bpts(std::max<int64_t>(p - 1, 1) * M), alfs(std::max<int64_t>(p, 1));

    int64_t mh = ph, kind = ph + 1, r = -1, a = p, b = p + 1, cind = 1;
    scalar_t ua = u[0];
    copy(row(qw, 0), row(pw, 0));
    for (int64_t i = 0; i <= ph; i++)
      uh[i] = ua;
    for (int64_t i = 0; i <= p; i++)
      copy(row(bpts.data(), i), row(pw, i));

    while (b < m) {
      const int64_t i0 = b;
      while (b < m && u[b] == u[b + 1])
        b++;
      const int64_t mul = b - i0 + 1;
      mh += mul + t;
      const scalar_t ub = u[b];
      const int64_t oldr = r;
      r = p - mul;
      const int64_t lbz = oldr > 0 ? (oldr + 2) / 2 : 1;
      const int64_t rbz = r > 0 ? ph - (r + 1) / 2 : ph;

      // Insert ub r times: bpts becomes the Bezier segment [ua, ub]
      if (r > 0) {
        const scalar_t numer = ub - ua;
        for (int64_t k = p; k > mul; k--)
          alfs[k - mul - 1] = numer / (u[a + k] - ua);
        for (int64_t j = 1; j <= r; j++) {
          const int64_t save = r - j, sj = mul + j;
          for (int64_t k = p; k >= sj; k--) {
            const scalar_t al = alfs[k - sj];
            combine(row(bpts.data(), k), al, row(bpts.data(), k), 1 - al,
              row(bpts.data(), k - 1));
          }
          copy(row(next_bpts.data(), save), row(bpts.data(), p));
        }
      }

      // Elevate the Bezier segment
      for (int64_t i = lbz; i <= ph; i++) {
        scalar_t* e = row(ebpts.data(), i);
        std::fill(e, e + M, scalar_t(0));
        for (int64_t j = std::max<int64_t>(0, i - t); j <= std::min(p, i);
          j++) {
          const scalar_t c = bezalfs[i][j];
          const scalar_t* x = row(bpts.data(), j);
          for (int64_t col = 0; col < M; col++)
            e[col] += c * x[col];
        }
      }

      // Remove the knot ua oldr times
      if (oldr > 1) {
        int64_t first = kind - 2, last = kind;
        const scalar_t den = ub - ua;
        const scalar_t bet = (ub - uh[kind - 1]) / den;
        for (int64_t tr = 1; tr < oldr; tr++) {
          int64_t i = first, j = last, kj = j - kind + 1;
          while (j - i > tr) {
            if (i < cind) {
              const scalar_t alf = (ub - uh[i]) / (ua - uh[i]);
              combine(row(qw, i), alf, row(qw, i), 1 - alf, row(qw, i - 1));
            }
            if (j >= lbz) {
              const scalar_t g =
                j - tr <= kind - ph + oldr ? (ub - uh[j - tr]) / den : bet;
              combine(row(ebpts.data(), kj), g, row(ebpts.data(), kj), 1 - g,
                row(ebpts.data(), kj + 1));
            }
            i++;
            j--;
            kj--;
          }
          first--;
          last++;
        }
      }

      // Load the knot ua and the elevated segment
      if (a != p)
        for (int64_t i = 0; i < ph - oldr; i++)
          uh[kind++] = ua;
      for (int64_t j = lbz; j <= rbz; j++)
        copy(row(qw, cind++), row(ebpts.data(), j));

      if (b < m) {
        // Next segment: the saved points, then the original ones
        for (int64_t j = 0; j < r; j++)
          copy(row(bpts.data(), j), row(next_bpts.data(), j));
        for (int64_t j = std::max<int64_t>(r, 0); j <= p; j++)
          copy(row(bpts.data(), j), row(pw, b - p + j));
        a = b;
        b++;
        ua = ub;
      } else {
        for (int64_t i = 0; i <= ph; i++)
          uh[kind + i] = ub;
      }
    }
    TORCH_CHECK(mh - ph == num_ctrl && kind + ph + 1 == num_knots,
      "degree elevation produced unexpected sizes");
  });

  auto out_shape = moved_shape;
  out_shape[0] = num_ctrl;
  return {Qw.reshape(out_shape).movedim(0, dir).contiguous(), Uh};
}
} // namespace ttnte::cad::patch
