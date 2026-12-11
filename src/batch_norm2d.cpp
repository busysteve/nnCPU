#include "nn/layers/batch_norm2d.hpp"

#include "activate.hpp"
#include "context_impl.hpp"
#include "ensure.hpp"
#include "nn/error.hpp"

#include <cmath>

namespace nn {

struct BatchNorm2d::Impl {
  int n = 0;
  int h = 0;
  int w = 0;
};

BatchNorm2d::BatchNorm2d(Context& ctx, int channels)
    : ctx_(&ctx),
      channels_(channels),
      weight_(ctx, {channels}),
      grad_weight_(ctx, {channels}),
      bias_(ctx, {channels}),
      grad_bias_(ctx, {channels}),
      running_mean_(ctx, {channels}),
      running_var_(ctx, {channels}),
      saved_mean_(ctx, {channels}),
      saved_inv_variance_(ctx, {channels}),
      impl_(std::make_unique<Impl>()) {
  if (channels < 1) throw Error("BatchNorm2d channels");
  weight_.fill(1.f);
  bias_.zero();
  grad_weight_.zero();
  grad_bias_.zero();
  running_mean_.zero();
  running_var_.fill(1.f);
  saved_mean_.zero();
  saved_inv_variance_.zero();
}

BatchNorm2d::~BatchNorm2d() = default;

std::vector<NamedParam> BatchNorm2d::parameters() const {
  return {NamedParam{"weight", const_cast<Tensor*>(&weight_), const_cast<Tensor*>(&grad_weight_)},
          NamedParam{"bias", const_cast<Tensor*>(&bias_), const_cast<Tensor*>(&grad_bias_)}};
}

std::vector<NamedBuffer> BatchNorm2d::buffers() const {
  auto* self = const_cast<BatchNorm2d*>(this);
  return {NamedBuffer{"running_mean", &self->running_mean_, &self->batches_},
          NamedBuffer{"running_var", &self->running_var_, &self->batches_}};
}

void BatchNorm2d::zero_grad() {
  grad_weight_.zero();
  grad_bias_.zero();
}

void BatchNorm2d::set_training(bool training) { training_ = training; }

void BatchNorm2d::bind(const Tensor& input) {
  if (input.rank() != 4 || input.shape()[1] != channels_) throw Error("BatchNorm2d input shape");
  impl_->n = input.shape()[0];
  impl_->h = input.shape()[2];
  impl_->w = input.shape()[3];
  ensure_activation(output_, *ctx_, input.shape());
  ensure_activation(grad_input_, *ctx_, input.shape());
}

const Tensor& BatchNorm2d::forward(const Tensor& input) {
  bind(input);
  ensure_activation(cache_x_, *ctx_, input.shape());
  const int n = impl_->n;
  const int64_t spatial = static_cast<int64_t>(impl_->h) * impl_->w;
  const int64_t count = static_cast<int64_t>(n) * spatial;
  const double eps = 1e-5;

  auto run_forward = [&](const float* x, float* y) {
    const float* gamma = weight_.data();
    const float* beta = bias_.data();
    float* rmean = running_mean_.data();
    float* rvar = running_var_.data();
    float* smean = saved_mean_.data();
    float* sinv = saved_inv_variance_.data();

    if (training_) {
      if (count <= 1) throw Error("BatchNorm train mode needs more than one value per channel");
      ++batches_;
      const double factor = 1.0 / static_cast<double>(batches_);
      const double inv_count = 1.0 / static_cast<double>(count);
      const double unbiased_scale = static_cast<double>(count) / static_cast<double>(count - 1);

      pool_of(*ctx_).parallel_for(channels_, 1, [&](int64_t c0, int64_t c1) {
        for (int64_t c = c0; c < c1; ++c) {
          double sum = 0.0;
          for (int b = 0; b < n; ++b) {
            const float* plane = x + (static_cast<int64_t>(b) * channels_ + c) * spatial;
            for (int64_t s = 0; s < spatial; ++s) sum += static_cast<double>(plane[s]);
          }
          const double mean = sum * inv_count;

          double var_sum = 0.0;
          for (int b = 0; b < n; ++b) {
            const float* plane = x + (static_cast<int64_t>(b) * channels_ + c) * spatial;
            for (int64_t s = 0; s < spatial; ++s) {
              const double diff = static_cast<double>(plane[s]) - mean;
              var_sum += diff * diff;
            }
          }
          const double var = var_sum * inv_count;
          const double inv_std = 1.0 / std::sqrt(var + eps);

          smean[c] = static_cast<float>(mean);
          sinv[c] = static_cast<float>(inv_std);
          rmean[c] = static_cast<float>(factor * mean + (1.0 - factor) * static_cast<double>(rmean[c]));
          rvar[c] = static_cast<float>(factor * (var * unbiased_scale) +
                                       (1.0 - factor) * static_cast<double>(rvar[c]));

          const float m_f = static_cast<float>(mean);
          const float scale_f = gamma[c] * static_cast<float>(inv_std);
          const float shift_f = beta[c];
          for (int b = 0; b < n; ++b) {
            const int64_t off = (static_cast<int64_t>(b) * channels_ + c) * spatial;
            const float* src = x + off;
            float* dst = y + off;
            for (int64_t s = 0; s < spatial; ++s) dst[s] = (src[s] - m_f) * scale_f + shift_f;
          }
        }
      });
    } else {
      pool_of(*ctx_).parallel_for(channels_, 1, [&](int64_t c0, int64_t c1) {
        for (int64_t c = c0; c < c1; ++c) {
          const float m_f = rmean[c];
          const float inv_std =
              static_cast<float>(1.0 / std::sqrt(static_cast<double>(rvar[c]) + eps));
          const float scale_f = gamma[c] * inv_std;
          const float shift_f = beta[c];
          for (int b = 0; b < n; ++b) {
            const int64_t off = (static_cast<int64_t>(b) * channels_ + c) * spatial;
            const float* src = x + off;
            float* dst = y + off;
            for (int64_t s = 0; s < spatial; ++s) dst[s] = (src[s] - m_f) * scale_f + shift_f;
          }
        }
      });
    }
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

const Tensor& BatchNorm2d::backward(const Tensor& grad_output) {
  if (!training_) throw Error("BatchNorm backward requires train mode");
  if (!cache_x_ || grad_output.shape() != cache_x_->shape()) {
    throw Error("BatchNorm2d backward shape");
  }
  const int n = impl_->n;
  const int64_t spatial = static_cast<int64_t>(impl_->h) * impl_->w;
  const int64_t count = static_cast<int64_t>(n) * spatial;
  const double inv_count = 1.0 / static_cast<double>(count);

  auto run_backward = [&](const float* x, const float* dy, float* dx) {
    const float* gamma = weight_.data();
    const float* smean = saved_mean_.data();
    const float* sinv = saved_inv_variance_.data();
    float* dgamma = grad_weight_.data();
    float* dbeta = grad_bias_.data();

    pool_of(*ctx_).parallel_for(channels_, 1, [&](int64_t c0, int64_t c1) {
      for (int64_t c = c0; c < c1; ++c) {
        const double mean = static_cast<double>(smean[c]);
        const double inv_std = static_cast<double>(sinv[c]);
        const double g = static_cast<double>(gamma[c]);

        double sum_dy = 0.0;
        double sum_dy_xhat = 0.0;
        for (int b = 0; b < n; ++b) {
          const int64_t off = (static_cast<int64_t>(b) * channels_ + c) * spatial;
          const float* xp = x + off;
          const float* dyp = dy + off;
          for (int64_t s = 0; s < spatial; ++s) {
            const double d = static_cast<double>(dyp[s]);
            const double xhat = (static_cast<double>(xp[s]) - mean) * inv_std;
            sum_dy += d;
            sum_dy_xhat += d * xhat;
          }
        }
        dgamma[c] += static_cast<float>(sum_dy_xhat);
        dbeta[c] += static_cast<float>(sum_dy);

        const double mean_dy = sum_dy * inv_count;
        const double mean_dy_xhat = sum_dy_xhat * inv_count;
        const double scale = g * inv_std;
        for (int b = 0; b < n; ++b) {
          const int64_t off = (static_cast<int64_t>(b) * channels_ + c) * spatial;
          const float* xp = x + off;
          const float* dyp = dy + off;
          float* dxp = dx + off;
          for (int64_t s = 0; s < spatial; ++s) {
            const double xhat = (static_cast<double>(xp[s]) - mean) * inv_std;
            dxp[s] = static_cast<float>(scale * (static_cast<double>(dyp[s]) - mean_dy -
                                                 xhat * mean_dy_xhat));
          }
        }
      }
    });
  };

  if (grad_input_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* x = stage_f32(*ctx_, *cache_x_);
    float* dy = stage_f32(*ctx_, grad_output);
    float* dx = arena_f32(*ctx_, grad_input_->numel());
    run_backward(x, dy, dx);
    keep_f32(*ctx_, *grad_input_, dx);
    return *grad_input_;
  }
  run_backward(cache_x_->data(), grad_output.data(), grad_input_->data());
  return *grad_input_;
}

}  // namespace nn
