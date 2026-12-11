#include "nn/index_tensor.hpp"

#include "context_impl.hpp"
#include "nn/error.hpp"

#include <climits>
#include <cstring>
#include <utility>

namespace nn {
namespace {

int64_t checked_numel(const std::vector<int>& shape) {
  if (shape.size() != 1 && shape.size() != 2) throw Error("index tensor rank out of range");
  int64_t n = 1;
  for (int dim : shape) {
    if (dim < 1) throw Error("index tensor dimension out of range");
    if (n > static_cast<int64_t>(INT32_MAX) / dim) throw Error("index tensor numel out of range");
    n *= dim;
  }
  return n;
}

}  // namespace

IndexTensor::IndexTensor(Context& ctx, std::vector<int> shape)
    : ctx_(&ctx), shape_(std::move(shape)) {
  numel_ = checked_numel(shape_);
  data_ = static_cast<int64_t*>(aligned_alloc_bytes(static_cast<size_t>(numel_) * sizeof(int64_t)));
}

void IndexTensor::release() noexcept {
  if (!data_) return;
  aligned_free_bytes(data_);
  data_ = nullptr;
  numel_ = 0;
}

IndexTensor::~IndexTensor() { release(); }

IndexTensor::IndexTensor(IndexTensor&& other) noexcept
    : ctx_(other.ctx_), shape_(std::move(other.shape_)), numel_(other.numel_), data_(other.data_) {
  other.ctx_ = nullptr;
  other.numel_ = 0;
  other.data_ = nullptr;
}

IndexTensor& IndexTensor::operator=(IndexTensor&& other) noexcept {
  if (this == &other) return *this;
  release();
  ctx_ = other.ctx_;
  shape_ = std::move(other.shape_);
  numel_ = other.numel_;
  data_ = other.data_;
  other.ctx_ = nullptr;
  other.numel_ = 0;
  other.data_ = nullptr;
  return *this;
}

void IndexTensor::copy_from_host(const int64_t* src, int64_t n) {
  if (n != numel_) throw Error("index tensor host copy numel mismatch");
  std::memcpy(data_, src, static_cast<size_t>(n) * sizeof(int64_t));
}

std::vector<int64_t> IndexTensor::to_host() const {
  std::vector<int64_t> host(static_cast<size_t>(numel_));
  std::memcpy(host.data(), data_, host.size() * sizeof(int64_t));
  return host;
}

}  // namespace nn
