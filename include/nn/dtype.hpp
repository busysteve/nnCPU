#pragma once

#include <cstdint>
#include <cstring>

namespace nn {

// Float32 is checkpoint dtype tag 1. Activations and tensors may also use BFloat16
// or OCP FP8 (Float8E4M3 / Float8E5M2).
enum class DType : uint32_t {
  Float32 = 1,
  BFloat16 = 2,
  Float8E4M3 = 3,
  Float8E5M2 = 4,
};

inline bool is_fp8_dtype(DType dtype) {
  return dtype == DType::Float8E4M3 || dtype == DType::Float8E5M2;
}

inline uint16_t f32_to_bf16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t exp = bits & 0x7f800000u;
  if (exp == 0x7f800000u) return static_cast<uint16_t>(bits >> 16);
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_to_f32(uint16_t bits) {
  const uint32_t wide = static_cast<uint32_t>(bits) << 16;
  float value = 0.f;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

// OCP FP8 E4M3FN: 1 sign, 4 exponent (bias 7), 3 mantissa. No infinities; NaN is 0x7f/0xff;
// max finite is 448.0 (0x7e/0xfe). Finite values beyond 448 saturate; Inf/NaN map to NaN.
inline uint8_t f32_to_fp8_e4m3(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
  const uint32_t abs_bits = bits & 0x7fffffffu;
  if (abs_bits >= 0x7f800000u) return static_cast<uint8_t>(sign | 0x7fu);  // Inf/NaN -> NaN
  if (abs_bits >= 0x43e00000u) return static_cast<uint8_t>(sign | 0x7eu);  // >= 448 -> saturate

  const int exp_f32 = static_cast<int>((abs_bits >> 23) & 0xffu);
  const uint32_t mant = abs_bits & 0x7fffffu;
  if (exp_f32 >= 121) {
    // Normal in E4M3 (unbiased exp >= -6).
    int exp_e4 = exp_f32 - 120;
    uint32_t m3 = mant >> 20;
    const uint32_t rem = mant & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
      ++m3;
      if (m3 == 8u) {
        m3 = 0u;
        ++exp_e4;
      }
    }
    if (exp_e4 > 15 || (exp_e4 == 15 && m3 >= 7u)) {
      return static_cast<uint8_t>(sign | 0x7eu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp_e4) << 3) | m3);
  }
  if (exp_f32 >= 117) {
    // Subnormal in E4M3 (-10 <= unbiased exp <= -7).
    const int shift = 121 - exp_f32;  // 1..4
    const uint32_t sig = 0x800000u | mant;
    const int rshift = 20 + shift;  // 21..24
    uint32_t m3 = sig >> rshift;
    const uint32_t half = 1u << (rshift - 1);
    const uint32_t rem = sig & ((1u << rshift) - 1u);
    if (rem > half || (rem == half && (m3 & 1u))) ++m3;
    if (m3 == 8u) return static_cast<uint8_t>(sign | 0x08u);  // carried into min normal
    return static_cast<uint8_t>(sign | m3);
  }
  return sign;  // underflow to signed zero
}

inline float fp8_e4m3_to_f32(uint8_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24;
  const uint32_t exp = (bits >> 3) & 0x0fu;
  const uint32_t mant = bits & 0x07u;
  uint32_t out = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = 127 - 6;  // -6
      while ((m & 0x08u) == 0u) {
        m <<= 1;
        --e;
      }
      out = sign | (static_cast<uint32_t>(e) << 23) | ((m & 0x07u) << 20);
    }
  } else if (exp == 15u && mant == 7u) {
    out = sign | 0x7fc00000u;  // quiet NaN
  } else {
    out = sign | ((exp + (127u - 7u)) << 23) | (mant << 20);
  }
  float value = 0.f;
  std::memcpy(&value, &out, sizeof(value));
  return value;
}

// OCP/IEEE FP8 E5M2: 1 sign, 5 exponent (bias 15), 2 mantissa. Inf is 0x7c/0xfc;
// NaN is 0x7d..0x7f / 0xfd..0xff; max finite is 57344.0 (0x7b/0xfb).
inline uint8_t f32_to_fp8_e5m2(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
  const uint32_t abs_bits = bits & 0x7fffffffu;
  if (abs_bits > 0x7f800000u) return static_cast<uint8_t>(sign | 0x7fu);  // NaN
  if (abs_bits == 0x7f800000u) return static_cast<uint8_t>(sign | 0x7cu);  // Inf
  if (abs_bits >= 0x47600000u) return static_cast<uint8_t>(sign | 0x7bu);  // >= 57344 -> saturate

  const int exp_f32 = static_cast<int>((abs_bits >> 23) & 0xffu);
  const uint32_t mant = abs_bits & 0x7fffffu;
  if (exp_f32 >= 113) {
    // Normal in E5M2 (unbiased exp >= -14).
    int exp_e5 = exp_f32 - 112;
    uint32_t m2 = mant >> 21;
    const uint32_t rem = mant & 0x1fffffu;
    if (rem > 0x100000u || (rem == 0x100000u && (m2 & 1u))) {
      ++m2;
      if (m2 == 4u) {
        m2 = 0u;
        ++exp_e5;
      }
    }
    if (exp_e5 >= 31) return static_cast<uint8_t>(sign | 0x7bu);
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp_e5) << 2) | m2);
  }
  if (exp_f32 >= 110) {
    // Subnormal in E5M2 (-17 <= unbiased exp <= -15).
    const int shift = 113 - exp_f32;  // 1..3
    const uint32_t sig = 0x800000u | mant;
    const int rshift = 21 + shift;  // 22..24
    uint32_t m2 = sig >> rshift;
    const uint32_t half = 1u << (rshift - 1);
    const uint32_t rem = sig & ((1u << rshift) - 1u);
    if (rem > half || (rem == half && (m2 & 1u))) ++m2;
    if (m2 == 4u) return static_cast<uint8_t>(sign | 0x04u);  // carried into min normal
    return static_cast<uint8_t>(sign | m2);
  }
  return sign;
}

inline float fp8_e5m2_to_f32(uint8_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24;
  const uint32_t exp = (bits >> 2) & 0x1fu;
  const uint32_t mant = bits & 0x03u;
  uint32_t out = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = 127 - 14;
      while ((m & 0x04u) == 0u) {
        m <<= 1;
        --e;
      }
      out = sign | (static_cast<uint32_t>(e) << 23) | ((m & 0x03u) << 21);
    }
  } else if (exp == 31u) {
    out = sign | 0x7f800000u | (mant != 0u ? (0x00400000u | (mant << 21)) : 0u);
  } else {
    out = sign | ((exp + (127u - 15u)) << 23) | (mant << 21);
  }
  float value = 0.f;
  std::memcpy(&value, &out, sizeof(value));
  return value;
}

inline uint8_t f32_to_fp8(float value, DType dtype) {
  return dtype == DType::Float8E5M2 ? f32_to_fp8_e5m2(value) : f32_to_fp8_e4m3(value);
}

inline float fp8_to_f32(uint8_t bits, DType dtype) {
  return dtype == DType::Float8E5M2 ? fp8_e5m2_to_f32(bits) : fp8_e4m3_to_f32(bits);
}

inline int dtype_size(DType dtype) {
  switch (dtype) {
    case DType::Float32: return 4;
    case DType::BFloat16: return 2;
    case DType::Float8E4M3:
    case DType::Float8E5M2: return 1;
  }
  return 4;
}

}  // namespace nn
