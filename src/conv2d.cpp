#include "nn/layers/conv2d.hpp"

#include "activate.hpp"
#include "context_impl.hpp"
#include "ensure.hpp"
#include "gemm_cpu.hpp"
#include "nn/config.hpp"
#include "nn/error.hpp"
#include "nn/init.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace nn {
namespace {

constexpr size_t kMaxWorkspace = 64ull * 1024ull * 1024ull;

void im2col_one(const float* x, int c_in, int h, int w, int k, int stride, int pad, int ho, int wo,
                float* col) {
  const int64_t spatial_in = static_cast<int64_t>(h) * w;
  const int64_t spatial_out = static_cast<int64_t>(ho) * wo;
  if (k == 1 && stride == 1 && pad == 0) {
    std::memcpy(col, x, static_cast<size_t>(c_in) * static_cast<size_t>(spatial_out) * sizeof(float));
    return;
  }
  for (int c = 0; c < c_in; ++c) {
    const float* x_c = x + static_cast<int64_t>(c) * spatial_in;
    for (int kh = 0; kh < k; ++kh) {
      for (int kw = 0; kw < k; ++kw) {
        const int row = (c * k + kh) * k + kw;
        float* col_row = col + static_cast<int64_t>(row) * spatial_out;
        for (int oh = 0; oh < ho; ++oh) {
          const int ih = oh * stride - pad + kh;
          float* dst = col_row + static_cast<int64_t>(oh) * wo;
          if (ih < 0 || ih >= h) {
            std::memset(dst, 0, static_cast<size_t>(wo) * sizeof(float));
            continue;
          }
          const float* src_row = x_c + static_cast<int64_t>(ih) * w;
          if (stride == 1) {
            int ow = 0;
            int iw = -pad + kw;
            while (ow < wo && iw < 0) {
              dst[ow++] = 0.f;
              ++iw;
            }
            const int valid = std::min(wo - ow, std::max(0, w - iw));
            if (valid > 0) {
              std::memcpy(dst + ow, src_row + iw, static_cast<size_t>(valid) * sizeof(float));
              ow += valid;
            }
            while (ow < wo) dst[ow++] = 0.f;
          } else {
            for (int ow = 0; ow < wo; ++ow) {
              const int iw = ow * stride - pad + kw;
              dst[ow] = (iw >= 0 && iw < w) ? src_row[iw] : 0.f;
            }
          }
        }
      }
    }
  }
}

void col2im_one(const float* col, int c_in, int h, int w, int k, int stride, int pad, int ho, int wo,
                float* dx) {
  const int64_t spatial_in = static_cast<int64_t>(h) * w;
  const int64_t spatial_out = static_cast<int64_t>(ho) * wo;
  if (k == 1 && stride == 1 && pad == 0) {
    std::memcpy(dx, col, static_cast<size_t>(c_in) * static_cast<size_t>(spatial_out) * sizeof(float));
    return;
  }
  std::memset(dx, 0, static_cast<size_t>(c_in) * static_cast<size_t>(spatial_in) * sizeof(float));
  for (int c = 0; c < c_in; ++c) {
    float* dx_c = dx + static_cast<int64_t>(c) * spatial_in;
    for (int kh = 0; kh < k; ++kh) {
      for (int kw = 0; kw < k; ++kw) {
        const int row = (c * k + kh) * k + kw;
        const float* col_row = col + static_cast<int64_t>(row) * spatial_out;
        for (int oh = 0; oh < ho; ++oh) {
          const int ih = oh * stride - pad + kh;
          if (ih < 0 || ih >= h) continue;
          float* dst_row = dx_c + static_cast<int64_t>(ih) * w;
          const float* src = col_row + static_cast<int64_t>(oh) * wo;
          if (stride == 1) {
            int ow = 0;
            int iw = -pad + kw;
            if (iw < 0) {
              ow = -iw;
              iw = 0;
            }
            const int valid = std::min(wo - ow, std::max(0, w - iw));
            for (int t = 0; t < valid; ++t) dst_row[iw + t] += src[ow + t];
          } else {
            for (int ow = 0; ow < wo; ++ow) {
              const int iw = ow * stride - pad + kw;
              if (iw >= 0 && iw < w) dst_row[iw] += src[ow];
            }
          }
        }
      }
    }
  }
}

void add_conv_bias(Context& ctx, float* y, const float* bias, int n, int c_out, int64_t spatial) {
  const int64_t total_planes = static_cast<int64_t>(n) * c_out;
  const int64_t grain = std::max<int64_t>(1, 4096 / std::max<int64_t>(spatial, 1));
  pool_of(ctx).parallel_for(total_planes, grain, [&](int64_t p0, int64_t p1) {
    for (int64_t p = p0; p < p1; ++p) {
      const int c = static_cast<int>(p % c_out);
      const float b = bias[c];
      float* dst = y + p * spatial;
      for (int64_t s = 0; s < spatial; ++s) dst[s] += b;
    }
  });
}

void conv_bias_grad(Context& ctx, const float* dy, float* grad_bias, int n, int c_out,
                    int64_t spatial) {
  pool_of(ctx).parallel_for(c_out, 1, [&](int64_t c0, int64_t c1) {
    for (int64_t c = c0; c < c1; ++c) {
      double sum = 0.0;
      for (int b = 0; b < n; ++b) {
        const float* plane = dy + (static_cast<int64_t>(b) * c_out + c) * spatial;
        for (int64_t s = 0; s < spatial; ++s) sum += static_cast<double>(plane[s]);
      }
      grad_bias[c] += static_cast<float>(sum);
    }
  });
}

}  // namespace

struct Conv2d::Impl {
  int n = 0;
  int h = 0;
  int w = 0;
  int ho = 0;
  int wo = 0;
  int chunk_batch = 1;
};

Conv2d::Conv2d(Context& ctx, int in_channels, int out_channels, int kernel, int stride, int pad,
               bool use_bias, std::mt19937& rng)
    : ctx_(&ctx),
      in_channels_(in_channels),
      out_channels_(out_channels),
      kernel_(kernel),
      stride_(stride),
      pad_(pad),
      use_bias_(use_bias),
      weight_(ctx, {out_channels, in_channels, kernel, kernel}),
      grad_weight_(ctx, {out_channels, in_channels, kernel, kernel}),
      impl_(std::make_unique<Impl>()) {
  if (in_channels < 1 || out_channels < 1) throw Error("Conv2d channels");
  conv_out_size(1 + kernel, kernel, stride, pad);
  kaiming_normal(weight_, in_channels * kernel * kernel, rng);
  grad_weight_.zero();
  if (use_bias_) {
    bias_.emplace(ctx, std::vector<int>{out_channels});
    grad_bias_.emplace(ctx, std::vector<int>{out_channels});
    bias_->zero();
    grad_bias_->zero();
  }
}

Conv2d::~Conv2d() {
  if (workspace_) {
    aligned_free_bytes(workspace_);
    workspace_ = nullptr;
    workspace_bytes_ = 0;
  }
}

std::vector<NamedParam> Conv2d::parameters() const {
  std::vector<NamedParam> params;
  params.push_back(
      NamedParam{"weight", const_cast<Tensor*>(&weight_), const_cast<Tensor*>(&grad_weight_)});
  if (bias_) {
    params.push_back(
        NamedParam{"bias", const_cast<Tensor*>(&*bias_), const_cast<Tensor*>(&*grad_bias_)});
  }
  return params;
}

void Conv2d::zero_grad() {
  grad_weight_.zero();
  if (grad_bias_) grad_bias_->zero();
}

void Conv2d::prepare(int n, int h, int w) {
  const int ho = conv_out_size(h, kernel_, stride_, pad_);
  const int wo = conv_out_size(w, kernel_, stride_, pad_);
  impl_->n = n;
  impl_->h = h;
  impl_->w = w;
  impl_->ho = ho;
  impl_->wo = wo;

  const bool direct_1x1 = (kernel_ == 1 && stride_ == 1 && pad_ == 0);
  size_t need = 0;
  int chunk_batch = n;
  if (!direct_1x1) {
    const size_t k_dim =
        static_cast<size_t>(in_channels_) * static_cast<size_t>(kernel_) * static_cast<size_t>(kernel_);
    const size_t spatial_out = static_cast<size_t>(ho) * static_cast<size_t>(wo);
    const size_t one_bytes = k_dim * spatial_out * sizeof(float);
    if (one_bytes > kMaxWorkspace) {
      throw Error("conv workspace " + std::to_string(one_bytes) + " exceeds 64 MiB budget");
    }
    const size_t max_chunk = std::max<size_t>(1, kMaxWorkspace / std::max<size_t>(one_bytes, 1));
    chunk_batch = static_cast<int>(std::min<size_t>(static_cast<size_t>(n), max_chunk));
    need = static_cast<size_t>(chunk_batch) * one_bytes;
  }
  impl_->chunk_batch = chunk_batch;

  if (need > workspace_bytes_) {
    if (workspace_) {
      aligned_free_bytes(workspace_);
      workspace_ = nullptr;
      workspace_bytes_ = 0;
    }
    if (need > 0) {
      workspace_ = aligned_alloc_bytes(need);
      workspace_bytes_ = need;
    }
  }
  ensure_activation(output_, *ctx_, {n, out_channels_, ho, wo});
  ensure_activation(grad_input_, *ctx_, {n, in_channels_, h, w});
}

const Tensor& Conv2d::forward(const Tensor& input) {
  if (input.rank() != 4 || input.shape()[1] != in_channels_) throw Error("Conv2d input shape");
  const int n = input.shape()[0];
  const int h = input.shape()[2];
  const int w = input.shape()[3];
  prepare(n, h, w);
  ensure_activation(cache_x_, *ctx_, input.shape());

  const int ho = impl_->ho;
  const int wo = impl_->wo;
  const int k_dim = in_channels_ * kernel_ * kernel_;
  const int spatial_out = ho * wo;
  const int64_t x_stride = static_cast<int64_t>(in_channels_) * h * w;
  const int64_t y_stride = static_cast<int64_t>(out_channels_) * spatial_out;
  const int64_t col_stride = static_cast<int64_t>(k_dim) * spatial_out;
  const bool direct_1x1 = (kernel_ == 1 && stride_ == 1 && pad_ == 0);

  auto run_forward = [&](const float* x_ptr, float* y_ptr) {
    if (direct_1x1) {
      gemm_strided_batched_f32(*ctx_, false, false, out_channels_, spatial_out, in_channels_, n,
                               1.f, weight_.data(), in_channels_, 0, x_ptr, spatial_out, x_stride,
                               0.f, y_ptr, spatial_out, y_stride);
    } else {
      float* col_buf = static_cast<float*>(workspace_);
      const int chunk = impl_->chunk_batch;
      for (int b0 = 0; b0 < n; b0 += chunk) {
        const int bs = std::min(chunk, n - b0);
        pool_of(*ctx_).parallel_for(bs, 1, [&](int64_t i0, int64_t i1) {
          for (int64_t i = i0; i < i1; ++i) {
            im2col_one(x_ptr + static_cast<int64_t>(b0 + i) * x_stride, in_channels_, h, w, kernel_,
                       stride_, pad_, ho, wo, col_buf + i * col_stride);
          }
        });
        gemm_strided_batched_f32(*ctx_, false, false, out_channels_, spatial_out, k_dim, bs, 1.f,
                                 weight_.data(), k_dim, 0, col_buf, spatial_out, col_stride, 0.f,
                                 y_ptr + static_cast<int64_t>(b0) * y_stride, spatial_out,
                                 y_stride);
      }
    }
    if (bias_) add_conv_bias(*ctx_, y_ptr, bias_->data(), n, out_channels_, spatial_out);
  };

  if (output_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* x = stage_f32(*ctx_, input);
    float* y = arena_f32(*ctx_, output_->numel());
    run_forward(x, y);
    keep_f32(*ctx_, *cache_x_, x);
    keep_f32(*ctx_, *output_, y);
    return *output_;
  }
  cache_x_->copy_from(input);
  run_forward(cache_x_->data(), output_->data());
  return *output_;
}

const Tensor& Conv2d::backward(const Tensor& grad_output) {
  if (!cache_x_ || !output_ || grad_output.shape() != output_->shape()) {
    throw Error("Conv2d backward shape");
  }
  const int n = impl_->n;
  const int h = impl_->h;
  const int w = impl_->w;
  const int ho = impl_->ho;
  const int wo = impl_->wo;
  const int k_dim = in_channels_ * kernel_ * kernel_;
  const int spatial_out = ho * wo;
  const int64_t x_stride = static_cast<int64_t>(in_channels_) * h * w;
  const int64_t y_stride = static_cast<int64_t>(out_channels_) * spatial_out;
  const int64_t col_stride = static_cast<int64_t>(k_dim) * spatial_out;
  const bool direct_1x1 = (kernel_ == 1 && stride_ == 1 && pad_ == 0);
  const int64_t w_numel = static_cast<int64_t>(out_channels_) * k_dim;

  auto accumulate_dw_batch = [&](const float* dy_base, const float* col_base, int64_t col_step,
                                 int bs) {
    const int nthreads = pool_of(*ctx_).num_threads();
    if (bs >= 4 && nthreads > 1 && w_numel <= 262144) {
      std::vector<float> partials(static_cast<size_t>(nthreads) * static_cast<size_t>(w_numel), 0.f);
      pool_of(*ctx_).parallel_for_tid(bs, 1, [&](int tid, int64_t i0, int64_t i1) {
        float* dw_local = partials.data() + static_cast<size_t>(tid) * static_cast<size_t>(w_numel);
        for (int64_t i = i0; i < i1; ++i) {
          gemm_f32(*ctx_, false, true, out_channels_, k_dim, spatial_out, 1.f,
                   dy_base + i * y_stride, spatial_out, col_base + i * col_step, spatial_out, 1.f,
                   dw_local, k_dim);
        }
      });
      float* dw = grad_weight_.data();
      for (int t = 0; t < nthreads; ++t) {
        const float* src = partials.data() + static_cast<size_t>(t) * static_cast<size_t>(w_numel);
        for (int64_t j = 0; j < w_numel; ++j) dw[j] += src[j];
      }
    } else {
      for (int i = 0; i < bs; ++i) {
        gemm_f32(*ctx_, false, true, out_channels_, k_dim, spatial_out, 1.f,
                 dy_base + static_cast<int64_t>(i) * y_stride, spatial_out,
                 col_base + static_cast<int64_t>(i) * col_step, spatial_out, 1.f,
                 grad_weight_.data(), k_dim);
      }
    }
  };

  auto run_backward = [&](const float* x_ptr, const float* dy_ptr, float* dx_ptr) {
    if (direct_1x1) {
      // dX = W^T * dY
      gemm_strided_batched_f32(*ctx_, true, false, in_channels_, spatial_out, out_channels_, n, 1.f,
                               weight_.data(), in_channels_, 0, dy_ptr, spatial_out, y_stride, 0.f,
                               dx_ptr, spatial_out, x_stride);
      // dW += sum_b dY[b] * X[b]^T
      accumulate_dw_batch(dy_ptr, x_ptr, x_stride, n);
    } else {
      float* col_buf = static_cast<float*>(workspace_);
      const int chunk = impl_->chunk_batch;
      for (int b0 = 0; b0 < n; b0 += chunk) {
        const int bs = std::min(chunk, n - b0);
        // First compute dW using im2col(X).
        pool_of(*ctx_).parallel_for(bs, 1, [&](int64_t i0, int64_t i1) {
          for (int64_t i = i0; i < i1; ++i) {
            im2col_one(x_ptr + static_cast<int64_t>(b0 + i) * x_stride, in_channels_, h, w, kernel_,
                       stride_, pad_, ho, wo, col_buf + i * col_stride);
          }
        });
        accumulate_dw_batch(dy_ptr + static_cast<int64_t>(b0) * y_stride, col_buf, col_stride, bs);

        // Reuse col_buf for dCol = W^T * dY, then col2im -> dX.
        gemm_strided_batched_f32(*ctx_, true, false, k_dim, spatial_out, out_channels_, bs, 1.f,
                                 weight_.data(), k_dim, 0,
                                 dy_ptr + static_cast<int64_t>(b0) * y_stride, spatial_out,
                                 y_stride, 0.f, col_buf, spatial_out, col_stride);
        pool_of(*ctx_).parallel_for(bs, 1, [&](int64_t i0, int64_t i1) {
          for (int64_t i = i0; i < i1; ++i) {
            col2im_one(col_buf + i * col_stride, in_channels_, h, w, kernel_, stride_, pad_, ho, wo,
                       dx_ptr + static_cast<int64_t>(b0 + i) * x_stride);
          }
        });
      }
    }
    if (grad_bias_) conv_bias_grad(*ctx_, dy_ptr, grad_bias_->data(), n, out_channels_, spatial_out);
  };

  if (grad_input_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* dy = stage_f32(*ctx_, grad_output);
    float* x = stage_f32(*ctx_, *cache_x_);
    float* dx = arena_f32(*ctx_, grad_input_->numel());
    run_backward(x, dy, dx);
    keep_f32(*ctx_, *grad_input_, dx);
    return *grad_input_;
  }
  run_backward(cache_x_->data(), grad_output.data(), grad_input_->data());
  return *grad_input_;
}

}  // namespace nn
