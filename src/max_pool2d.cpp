#include "nn/layers/max_pool2d.hpp"

#include "activate.hpp"
#include "context_impl.hpp"
#include "ensure.hpp"
#include "nn/config.hpp"
#include "nn/error.hpp"

#include <cstring>
#include <limits>
#include <vector>

namespace nn {

struct MaxPool2d::Impl {
  int n = 0;
  int c = 0;
  int h = 0;
  int w = 0;
  int ho = 0;
  int wo = 0;
  std::vector<int> argmax;
};

MaxPool2d::MaxPool2d(Context& ctx, int kernel, int stride)
    : ctx_(&ctx), kernel_(kernel), stride_(stride), impl_(std::make_unique<Impl>()) {
  conv_out_size(kernel, kernel, stride, 0);
}

MaxPool2d::~MaxPool2d() = default;

std::vector<NamedParam> MaxPool2d::parameters() const { return {}; }

void MaxPool2d::zero_grad() {}

const Tensor& MaxPool2d::forward(const Tensor& input) {
  if (input.rank() != 4) throw Error("MaxPool2d input rank");
  const int n = input.shape()[0];
  const int c = input.shape()[1];
  const int h = input.shape()[2];
  const int w = input.shape()[3];
  const int ho = conv_out_size(h, kernel_, stride_, 0);
  const int wo = conv_out_size(w, kernel_, stride_, 0);
  impl_->n = n;
  impl_->c = c;
  impl_->h = h;
  impl_->w = w;
  impl_->ho = ho;
  impl_->wo = wo;

  ensure_activation(cache_x_, *ctx_, input.shape());
  ensure_activation(output_, *ctx_, {n, c, ho, wo});
  ensure_activation(cache_y_, *ctx_, output_->shape());
  impl_->argmax.resize(static_cast<size_t>(output_->numel()));

  const int64_t planes = static_cast<int64_t>(n) * c;
  const int64_t in_spatial = static_cast<int64_t>(h) * w;
  const int64_t out_spatial = static_cast<int64_t>(ho) * wo;

  auto run_forward = [&](const float* x, float* y) {
    int* argmax = impl_->argmax.data();
    pool_of(*ctx_).parallel_for(planes, 1, [&](int64_t p0, int64_t p1) {
      for (int64_t p = p0; p < p1; ++p) {
        const float* xp = x + p * in_spatial;
        float* yp = y + p * out_spatial;
        int* ap = argmax + p * out_spatial;
        for (int oh = 0; oh < ho; ++oh) {
          const int ih0 = oh * stride_;
          for (int ow = 0; ow < wo; ++ow) {
            const int iw0 = ow * stride_;
            float best = -std::numeric_limits<float>::infinity();
            int best_idx = ih0 * w + iw0;
            for (int kh = 0; kh < kernel_; ++kh) {
              const int row_base = (ih0 + kh) * w + iw0;
              for (int kw = 0; kw < kernel_; ++kw) {
                const int idx = row_base + kw;
                const float v = xp[idx];
                if (v > best) {
                  best = v;
                  best_idx = idx;
                }
              }
            }
            const int out_idx = oh * wo + ow;
            yp[out_idx] = best;
            ap[out_idx] = best_idx;
          }
        }
      }
    });
  };

  if (output_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* x = stage_f32(*ctx_, input);
    float* y = arena_f32(*ctx_, output_->numel());
    run_forward(x, y);
    keep_f32(*ctx_, *cache_x_, x);
    keep_f32(*ctx_, *output_, y);
    keep_f32(*ctx_, *cache_y_, y);
    return *output_;
  }
  cache_x_->copy_from(input);
  run_forward(cache_x_->data(), output_->data());
  cache_y_->copy_from(*output_);
  return *output_;
}

const Tensor& MaxPool2d::backward(const Tensor& grad_output) {
  if (!cache_x_ || !cache_y_ || grad_output.shape() != cache_y_->shape()) {
    throw Error("MaxPool2d backward shape");
  }
  ensure_activation(grad_input_, *ctx_, cache_x_->shape());

  const int64_t planes = static_cast<int64_t>(impl_->n) * impl_->c;
  const int64_t in_spatial = static_cast<int64_t>(impl_->h) * impl_->w;
  const int64_t out_spatial = static_cast<int64_t>(impl_->ho) * impl_->wo;

  auto run_backward = [&](const float* dy, float* dx) {
    const int* argmax = impl_->argmax.data();
    pool_of(*ctx_).parallel_for(planes, 1, [&](int64_t p0, int64_t p1) {
      for (int64_t p = p0; p < p1; ++p) {
        const float* dyp = dy + p * out_spatial;
        const int* ap = argmax + p * out_spatial;
        float* dxp = dx + p * in_spatial;
        std::memset(dxp, 0, static_cast<size_t>(in_spatial) * sizeof(float));
        for (int64_t i = 0; i < out_spatial; ++i) dxp[ap[i]] += dyp[i];
      }
    });
  };

  if (grad_input_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* dy = stage_f32(*ctx_, grad_output);
    float* dx = arena_f32(*ctx_, grad_input_->numel());
    run_backward(dy, dx);
    keep_f32(*ctx_, *grad_input_, dx);
    return *grad_input_;
  }
  run_backward(grad_output.data(), grad_input_->data());
  return *grad_input_;
}

}  // namespace nn
