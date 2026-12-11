#include "nn/layers/global_avg_pool2d.hpp"

#include "activate.hpp"
#include "context_impl.hpp"
#include "ensure.hpp"
#include "nn/error.hpp"

#include <algorithm>

namespace nn {

struct GlobalAvgPool2d::Impl {
  int n = 0;
  int c = 0;
  int h = 0;
  int w = 0;
};

GlobalAvgPool2d::GlobalAvgPool2d(Context& ctx) : ctx_(&ctx), impl_(std::make_unique<Impl>()) {}

GlobalAvgPool2d::~GlobalAvgPool2d() = default;

std::vector<NamedParam> GlobalAvgPool2d::parameters() const { return {}; }

void GlobalAvgPool2d::zero_grad() {}

const Tensor& GlobalAvgPool2d::forward(const Tensor& input) {
  if (input.rank() != 4) throw Error("GlobalAvgPool2d input rank");
  const int n = input.shape()[0];
  const int c = input.shape()[1];
  const int h = input.shape()[2];
  const int w = input.shape()[3];
  impl_->n = n;
  impl_->c = c;
  impl_->h = h;
  impl_->w = w;

  ensure_activation(cache_x_, *ctx_, input.shape());
  ensure_activation(output_, *ctx_, {n, c, 1, 1});
  ensure_activation(cache_y_, *ctx_, output_->shape());

  const int64_t planes = static_cast<int64_t>(n) * c;
  const int64_t spatial = static_cast<int64_t>(h) * w;
  const float inv = 1.f / static_cast<float>(spatial);

  auto run_forward = [&](const float* x, float* y) {
    const int64_t grain = std::max<int64_t>(1, 4096 / std::max<int64_t>(spatial, 1));
    pool_of(*ctx_).parallel_for(planes, grain, [&](int64_t p0, int64_t p1) {
      for (int64_t p = p0; p < p1; ++p) {
        const float* xp = x + p * spatial;
        float sum = 0.f;
        for (int64_t s = 0; s < spatial; ++s) sum += xp[s];
        y[p] = sum * inv;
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

const Tensor& GlobalAvgPool2d::backward(const Tensor& grad_output) {
  if (!cache_x_ || !cache_y_ || grad_output.shape() != cache_y_->shape()) {
    throw Error("GlobalAvgPool2d backward shape");
  }
  ensure_activation(grad_input_, *ctx_, cache_x_->shape());

  const int64_t planes = static_cast<int64_t>(impl_->n) * impl_->c;
  const int64_t spatial = static_cast<int64_t>(impl_->h) * impl_->w;
  const float inv = 1.f / static_cast<float>(spatial);

  auto run_backward = [&](const float* dy, float* dx) {
    const int64_t grain = std::max<int64_t>(1, 4096 / std::max<int64_t>(spatial, 1));
    pool_of(*ctx_).parallel_for(planes, grain, [&](int64_t p0, int64_t p1) {
      for (int64_t p = p0; p < p1; ++p) {
        const float val = dy[p] * inv;
        float* dxp = dx + p * spatial;
        std::fill(dxp, dxp + spatial, val);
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
