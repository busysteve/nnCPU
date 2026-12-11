#include "nn/layers/embedding.hpp"

#include "activate.hpp"
#include "context_impl.hpp"
#include "ensure.hpp"
#include "nn/error.hpp"
#include "nn/init.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nn {
namespace {

std::vector<int> embedding_weight_shape(int num_embeddings, int embedding_dim) {
  if (num_embeddings < 1 || embedding_dim < 1) throw Error("Embedding size");
  return {num_embeddings, embedding_dim};
}

void embedding_gather(Context& ctx, float* out, const float* weight, const int64_t* indices,
                      int64_t rows, int dim) {
  const int64_t grain = std::max<int64_t>(1, 4096 / std::max(dim, 1));
  pool_of(ctx).parallel_for(rows, grain, [&](int64_t r0, int64_t r1) {
    for (int64_t row = r0; row < r1; ++row) {
      const int64_t id = indices[row];
      std::memcpy(out + row * dim, weight + id * dim, static_cast<size_t>(dim) * sizeof(float));
    }
  });
}

void embedding_scatter(Context& ctx, float* grad_weight, const float* grad_output,
                       const int64_t* indices, int64_t rows, int dim) {
  // Partition along embedding columns so duplicate token ids accumulate race-free and deterministically.
  const int64_t total_work = rows * dim;
  if (total_work < 16384 || dim < 32) {
    for (int64_t row = 0; row < rows; ++row) {
      float* dst = grad_weight + indices[row] * dim;
      const float* src = grad_output + row * dim;
      for (int c = 0; c < dim; ++c) dst[c] += src[c];
    }
    return;
  }
  const int64_t col_grain = 32;
  pool_of(ctx).parallel_for(dim, col_grain, [&](int64_t c0, int64_t c1) {
    for (int64_t row = 0; row < rows; ++row) {
      float* dst = grad_weight + indices[row] * dim;
      const float* src = grad_output + row * dim;
      for (int64_t c = c0; c < c1; ++c) dst[c] += src[c];
    }
  });
}

}  // namespace

Embedding::Embedding(Context& ctx, int num_embeddings, int embedding_dim, std::mt19937& rng)
    : ctx_(&ctx),
      num_embeddings_(num_embeddings),
      embedding_dim_(embedding_dim),
      weight_(ctx, embedding_weight_shape(num_embeddings, embedding_dim)),
      grad_weight_(ctx, {num_embeddings, embedding_dim}) {
  normal_(weight_, 0.f, 0.02f, rng);
  grad_weight_.zero();
}

std::vector<NamedParam> Embedding::parameters() const {
  return {NamedParam{"weight", const_cast<Tensor*>(&weight_), const_cast<Tensor*>(&grad_weight_)}};
}

void Embedding::zero_grad() { grad_weight_.zero(); }

const Tensor& Embedding::forward(const Tensor&) { throw Error("Embedding requires indices"); }

const Tensor& Embedding::forward_indices(const IndexTensor& indices) {
  if (&indices.context() != ctx_) throw Error("Embedding context");
  const int64_t rows = indices.numel();
  const int64_t* ids = indices.data();
  for (int64_t i = 0; i < rows; ++i) {
    if (ids[i] < 0 || ids[i] >= static_cast<int64_t>(num_embeddings_)) {
      throw Error("index out of range");
    }
  }
  if (!cache_indices_ || cache_indices_->shape() != indices.shape()) {
    cache_indices_.emplace(*ctx_, indices.shape());
  }
  cache_indices_->copy_from_host(ids, rows);

  std::vector<int> out_shape = indices.shape();
  out_shape.push_back(embedding_dim_);
  ensure_activation(output_, *ctx_, out_shape);
  if (output_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* y = arena_f32(*ctx_, output_->numel());
    embedding_gather(*ctx_, y, weight_.data(), cache_indices_->data(), rows, embedding_dim_);
    keep_f32(*ctx_, *output_, y);
    return *output_;
  }
  embedding_gather(*ctx_, output_->data(), weight_.data(), cache_indices_->data(), rows,
                   embedding_dim_);
  return *output_;
}

const Tensor& Embedding::backward(const Tensor& grad_output) {
  if (!cache_indices_ || !output_) throw Error("Embedding backward without forward");
  if (grad_output.shape() != output_->shape()) throw Error("Embedding backward shape");
  const int64_t rows = cache_indices_->numel();
  if (grad_output.dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* dy = stage_f32(*ctx_, grad_output);
    embedding_scatter(*ctx_, grad_weight_.data(), dy, cache_indices_->data(), rows, embedding_dim_);
  } else {
    embedding_scatter(*ctx_, grad_weight_.data(), grad_output.data(), cache_indices_->data(), rows,
                      embedding_dim_);
  }
  ensure_activation(grad_input_, *ctx_, grad_output.shape());
  grad_input_->zero();
  return *grad_input_;
}

}  // namespace nn
