#pragma once

#include "nn/context.hpp"
#include "nn/error.hpp"
#include "thread_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace nn {

constexpr size_t kCpuAlign = 64;

inline void* aligned_alloc_bytes(size_t bytes) {
  const size_t size = bytes == 0 ? kCpuAlign : ((bytes + kCpuAlign - 1) & ~(kCpuAlign - 1));
  void* ptr = nullptr;
#if defined(_MSC_VER)
  ptr = _aligned_malloc(size, kCpuAlign);
#elif defined(_POSIX_VERSION) || defined(__linux__) || defined(__APPLE__)
  if (posix_memalign(&ptr, kCpuAlign, size) != 0) ptr = nullptr;
#else
  ptr = std::aligned_alloc(kCpuAlign, size);
#endif
  if (!ptr) throw Error("cpu_alloc: out of memory");
  return ptr;
}

inline void aligned_free_bytes(void* ptr) noexcept {
  if (!ptr) return;
#if defined(_MSC_VER)
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

struct ArenaBlock {
  void* ptr = nullptr;
  size_t bytes = 0;
  size_t used = 0;
};

struct Context::Impl {
  DType activation = DType::BFloat16;
  ThreadPool* pool = nullptr;
  std::vector<ArenaBlock> f32_arena;
  std::vector<ArenaBlock> bf16_arena;
};

struct ContextAccess {
  static Context::Impl& get(Context& ctx) { return *ctx.impl_; }
  static const Context::Impl& get(const Context& ctx) { return *ctx.impl_; }
};

inline ThreadPool& pool_of(Context& ctx) { return *ContextAccess::get(ctx).pool; }
inline ThreadPool& pool_of(const Context& ctx) { return *ContextAccess::get(ctx).pool; }

}  // namespace nn
