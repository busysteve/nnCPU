#include "nn/tensor.hpp"

#include "activate.hpp"
#include "context_impl.hpp"
#include "nn/error.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <utility>
#include <vector>

namespace nn {
namespace {

int64_t checked_numel(const std::vector<int>& shape) {
  if (shape.empty() || shape.size() > 4) throw Error("tensor rank out of range");
  int64_t n = 1;
  for (int dim : shape) {
    if (dim < 1) throw Error("tensor dimension out of range");
    if (n > static_cast<int64_t>(INT32_MAX) / dim) throw Error("tensor numel out of range");
    n *= dim;
  }
  return n;
}

}  // namespace

Tensor::Tensor(Context& ctx, std::vector<int> shape) : Tensor(ctx, std::move(shape), DType::Float32) {}

Tensor::Tensor(Context& ctx, std::vector<int> shape, DType dtype)
    : ctx_(&ctx), shape_(std::move(shape)), dtype_(dtype) {
  if (dtype_ != DType::Float32 && dtype_ != DType::BFloat16 && !is_fp8_dtype(dtype_)) {
    throw Error("dtype");
  }
  numel_ = checked_numel(shape_);
  allocate();
}

void Tensor::allocate() {
  bytes_ = static_cast<size_t>(numel_) * static_cast<size_t>(dtype_size(dtype_));
  storage_ = aligned_alloc_bytes(bytes_);
}

void Tensor::release() noexcept {
  if (!storage_) return;
  aligned_free_bytes(storage_);
  storage_ = nullptr;
  bytes_ = 0;
  numel_ = 0;
}

Tensor::~Tensor() { release(); }

Tensor::Tensor(Tensor&& other) noexcept
    : ctx_(other.ctx_),
      shape_(std::move(other.shape_)),
      numel_(other.numel_),
      dtype_(other.dtype_),
      storage_(other.storage_),
      bytes_(other.bytes_) {
  other.ctx_ = nullptr;
  other.numel_ = 0;
  other.storage_ = nullptr;
  other.bytes_ = 0;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
  if (this == &other) return *this;
  release();
  ctx_ = other.ctx_;
  shape_ = std::move(other.shape_);
  numel_ = other.numel_;
  dtype_ = other.dtype_;
  storage_ = other.storage_;
  bytes_ = other.bytes_;
  other.ctx_ = nullptr;
  other.numel_ = 0;
  other.storage_ = nullptr;
  other.bytes_ = 0;
  return *this;
}

float* Tensor::data() {
  if (dtype_ != DType::Float32) throw Error("tensor dtype");
  return static_cast<float*>(storage_);
}

const float* Tensor::data() const {
  if (dtype_ != DType::Float32) throw Error("tensor dtype");
  return static_cast<const float*>(storage_);
}

uint16_t* Tensor::bf16_data() {
  if (dtype_ != DType::BFloat16) throw Error("tensor dtype");
  return static_cast<uint16_t*>(storage_);
}

const uint16_t* Tensor::bf16_data() const {
  if (dtype_ != DType::BFloat16) throw Error("tensor dtype");
  return static_cast<const uint16_t*>(storage_);
}

uint8_t* Tensor::fp8_data() {
  if (!is_fp8_dtype(dtype_)) throw Error("tensor dtype");
  return static_cast<uint8_t*>(storage_);
}

const uint8_t* Tensor::fp8_data() const {
  if (!is_fp8_dtype(dtype_)) throw Error("tensor dtype");
  return static_cast<const uint8_t*>(storage_);
}

void Tensor::fill(float value) {
  if (dtype_ == DType::Float32) {
    float* ptr = data();
    pool_of(*ctx_).parallel_for(numel_, 16384, [&](int64_t begin, int64_t end) {
      std::fill(ptr + begin, ptr + end, value);
    });
    return;
  }
  if (value == 0.f) {
    zero();
    return;
  }
  if (dtype_ == DType::BFloat16) {
    const uint16_t bits = f32_to_bf16(value);
    uint16_t* ptr = bf16_data();
    pool_of(*ctx_).parallel_for(numel_, 16384, [&](int64_t begin, int64_t end) {
      std::fill(ptr + begin, ptr + end, bits);
    });
    return;
  }
  const uint8_t bits = f32_to_fp8(value, dtype_);
  uint8_t* ptr = fp8_data();
  pool_of(*ctx_).parallel_for(numel_, 16384, [&](int64_t begin, int64_t end) {
    std::fill(ptr + begin, ptr + end, bits);
  });
}

void Tensor::zero() {
  if (bytes_ == 0) return;
  std::memset(storage_, 0, bytes_);
}

void Tensor::copy_from(const Tensor& src) {
  if (numel_ != src.numel_) throw Error("tensor copy numel mismatch");
  if (storage_ == src.storage_) return;
  if (dtype_ == src.dtype_) {
    std::memcpy(storage_, src.storage_, bytes_);
    return;
  }
  if (src.dtype_ == DType::Float32) {
    store_tensor(*ctx_, *this, src.data());
    return;
  }
  if (dtype_ == DType::Float32) {
    load_f32(*ctx_, data(), src);
    return;
  }
  std::vector<float> tmp(static_cast<size_t>(numel_));
  load_f32(*ctx_, tmp.data(), src);
  store_tensor(*ctx_, *this, tmp.data());
}

void Tensor::copy_from_host(const float* src, int64_t n) {
  if (n != numel_) throw Error("tensor host copy numel mismatch");
  store_tensor(*ctx_, *this, src);
}

void Tensor::copy_from_host(const std::vector<float>& src) {
  copy_from_host(src.data(), static_cast<int64_t>(src.size()));
}

void Tensor::copy_from_host_fp8(const uint8_t* src, int64_t n) {
  if (!is_fp8_dtype(dtype_)) throw Error("tensor dtype");
  if (n != numel_) throw Error("tensor host copy numel mismatch");
  std::memcpy(storage_, src, bytes_);
}

void Tensor::copy_from_host_fp8(const std::vector<uint8_t>& src) {
  copy_from_host_fp8(src.data(), static_cast<int64_t>(src.size()));
}

std::vector<uint8_t> Tensor::to_host_fp8() const {
  if (!is_fp8_dtype(dtype_)) throw Error("tensor dtype");
  std::vector<uint8_t> host(static_cast<size_t>(numel_));
  std::memcpy(host.data(), storage_, bytes_);
  return host;
}

std::vector<float> Tensor::to_host() const {
  std::vector<float> host(static_cast<size_t>(numel_));
  load_f32(*ctx_, host.data(), *this);
  return host;
}

Tensor Tensor::reshape(const std::vector<int>& shape) const {
  if (checked_numel(shape) != numel_) throw Error("tensor reshape numel mismatch");
  Tensor out(*ctx_, shape, dtype_);
  out.copy_from(*this);
  return out;
}

}  // namespace nn
