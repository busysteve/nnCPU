#include "context_impl.hpp"

#include <cctype>
#include <fstream>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace nn {
namespace {

std::string trimmed(std::string text) {
  auto space = [](unsigned char c) { return std::isspace(c) != 0; };
  while (!text.empty() && space(static_cast<unsigned char>(text.front()))) text.erase(text.begin());
  while (!text.empty() && space(static_cast<unsigned char>(text.back()))) text.pop_back();
  return text;
}

bool is_auto(const std::string& text) {
  if (text.size() != 4) return false;
  return std::tolower(static_cast<unsigned char>(text[0])) == 'a' &&
         std::tolower(static_cast<unsigned char>(text[1])) == 'u' &&
         std::tolower(static_cast<unsigned char>(text[2])) == 't' &&
         std::tolower(static_cast<unsigned char>(text[3])) == 'o';
}

bool parse_index(const std::string& text, int& index) {
  if (text.empty()) return false;
  int value = 0;
  for (char ch : text) {
    if (ch < '0' || ch > '9') return false;
    const int digit = ch - '0';
    if (value > (2147483647 - digit) / 10) return false;
    value = value * 10 + digit;
  }
  index = value;
  return true;
}

std::string detect_cpu_name() {
#if defined(__linux__)
  std::ifstream in("/proc/cpuinfo");
  std::string line;
  while (std::getline(in, line)) {
    const size_t colon = line.find(':');
    if (colon == std::string::npos) continue;
    const std::string key = trimmed(line.substr(0, colon));
    if (key == "model name" || key == "Model") {
      std::string name = trimmed(line.substr(colon + 1));
      if (!name.empty()) return name;
    }
  }
#elif defined(__APPLE__)
  char buf[256] = {};
  size_t len = sizeof(buf);
  if (sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) == 0 && buf[0] != '\0') {
    return std::string(buf);
  }
#endif
  return "CPU (" + std::to_string(ThreadPool::global().num_threads()) + " threads)";
}

}  // namespace

void Context::open_handles() { impl_->pool = &ThreadPool::global(); }

int device_count() { return 1; }

std::string device_name(int device) {
  if (device != 0) throw Error("device");
  static const std::string name = detect_cpu_name();
  return name;
}

std::vector<DeviceInfo> detect_devices() { return {DeviceInfo{0, device_name(0)}}; }

int select_device(const std::string& choice) {
  const std::vector<DeviceInfo> found = detect_devices();
  if (found.empty()) throw Error("device");
  const std::string text = trimmed(choice);
  if (is_auto(text)) return found.front().index;
  int index = 0;
  if (!parse_index(text, index) || index >= static_cast<int>(found.size())) throw Error("device");
  return index;
}

Context::Context() : impl_(std::make_unique<Impl>()) { open_handles(); }

Context::Context(int device) : impl_(std::make_unique<Impl>()) {
  if (device < 0 || device >= device_count()) throw Error("device");
  open_handles();
}

Context::Context(const std::string& choice) : impl_(std::make_unique<Impl>()) {
  (void)select_device(choice);
  open_handles();
}

Context::~Context() {
  if (!impl_) return;
  for (const ArenaBlock& block : impl_->f32_arena) aligned_free_bytes(block.ptr);
  for (const ArenaBlock& block : impl_->bf16_arena) aligned_free_bytes(block.ptr);
}

void Context::set_activation_dtype(DType dtype) {
  if (dtype != DType::Float32 && dtype != DType::BFloat16 && !is_fp8_dtype(dtype)) {
    throw Error("dtype");
  }
  impl_->activation = dtype;
}

DType Context::activation_dtype() const { return impl_->activation; }

void Context::synchronize() const {
  // All CPU ops complete synchronously on the calling context's thread pool before returning.
}

}  // namespace nn
