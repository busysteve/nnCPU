#include "check.hpp"

#include "nn/builders.hpp"
#include "nn/dtype.hpp"
#include "nn/layers/multi_head_attention.hpp"
#include "nn/transformer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

void expect_finite(const std::vector<float>& values, const char* name) {
  for (float value : values) {
    if (std::isfinite(value)) continue;
    std::fprintf(stderr, "%s has a non-finite value\n", name);
    CHECK(false);
  }
}

void expect_fp8_close(const std::vector<float>& got, const std::vector<float>& want, float atol,
                      float rtol, const char* name) {
  CHECK(got.size() == want.size());
  for (size_t i = 0; i < got.size(); ++i) {
    const double a = static_cast<double>(got[i]);
    const double b = static_cast<double>(want[i]);
    const double diff = std::abs(a - b);
    const double scale = std::max(std::abs(a), std::abs(b));
    if (diff <= static_cast<double>(atol) + static_cast<double>(rtol) * scale) continue;
    std::fprintf(stderr, "%s[%zu] got %.8g want %.8g\n", name, i, a, b);
    CHECK(false);
  }
}

std::vector<float> uniform(int64_t n, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> values(static_cast<size_t>(n));
  for (float& value : values) value = dist(rng);
  return values;
}

void test_scalar_conversions() {
  // E4M3FN known values.
  CHECK(nn::dtype_size(nn::DType::Float8E4M3) == 1);
  CHECK(nn::dtype_size(nn::DType::Float8E5M2) == 1);
  CHECK(nn::fp8_e4m3_to_f32(0x00) == 0.f);
  CHECK(nn::fp8_e4m3_to_f32(0x38) == 1.f);
  CHECK(nn::fp8_e4m3_to_f32(0xb8) == -1.f);
  CHECK(nn::fp8_e4m3_to_f32(0x7e) == 448.f);
  CHECK(nn::fp8_e4m3_to_f32(0xfe) == -448.f);
  CHECK(std::isnan(nn::fp8_e4m3_to_f32(0x7f)));
  CHECK(std::isnan(nn::fp8_e4m3_to_f32(0xff)));
  CHECK(nn::fp8_e4m3_to_f32(0x01) == 1.f / 512.f);
  CHECK(nn::fp8_e4m3_to_f32(0x08) == 1.f / 64.f);

  // E4M3FN saturation and NaN handling.
  CHECK(nn::f32_to_fp8_e4m3(1000.f) == 0x7e);
  CHECK(nn::f32_to_fp8_e4m3(-1000.f) == 0xfe);
  CHECK(nn::f32_to_fp8_e4m3(std::numeric_limits<float>::infinity()) == 0x7f);
  CHECK(nn::f32_to_fp8_e4m3(std::numeric_limits<float>::quiet_NaN()) == 0x7f);

  // Exhaustive bit-exact round-trip for every finite E4M3 value.
  for (int b = 0; b < 256; ++b) {
    const uint8_t u = static_cast<uint8_t>(b);
    if ((u & 0x7fu) == 0x7fu) continue;  // NaN
    const float f = nn::fp8_e4m3_to_f32(u);
    CHECK(std::isfinite(f));
    const uint8_t rt = nn::f32_to_fp8_e4m3(f);
    if ((u & 0x7fu) == 0x00u) {
      CHECK((rt & 0x7fu) == 0x00u);
    } else {
      CHECK(rt == u);
    }
  }

  // E5M2 known values.
  CHECK(nn::fp8_e5m2_to_f32(0x00) == 0.f);
  CHECK(nn::fp8_e5m2_to_f32(0x3c) == 1.f);
  CHECK(nn::fp8_e5m2_to_f32(0xbc) == -1.f);
  CHECK(nn::fp8_e5m2_to_f32(0x7b) == 57344.f);
  CHECK(nn::fp8_e5m2_to_f32(0xfb) == -57344.f);
  CHECK(std::isinf(nn::fp8_e5m2_to_f32(0x7c)) && nn::fp8_e5m2_to_f32(0x7c) > 0.f);
  CHECK(std::isinf(nn::fp8_e5m2_to_f32(0xfc)) && nn::fp8_e5m2_to_f32(0xfc) < 0.f);
  CHECK(std::isnan(nn::fp8_e5m2_to_f32(0x7d)));
  CHECK(nn::fp8_e5m2_to_f32(0x01) == 1.f / 65536.f);
  CHECK(nn::f32_to_fp8_e5m2(100000.f) == 0x7b);
  CHECK(nn::f32_to_fp8_e5m2(std::numeric_limits<float>::infinity()) == 0x7c);

  // Exhaustive bit-exact round-trip for every finite E5M2 value.
  for (int b = 0; b < 256; ++b) {
    const uint8_t u = static_cast<uint8_t>(b);
    if ((u & 0x7cu) == 0x7cu) continue;  // Inf/NaN
    const float f = nn::fp8_e5m2_to_f32(u);
    CHECK(std::isfinite(f));
    const uint8_t rt = nn::f32_to_fp8_e5m2(f);
    if ((u & 0x7fu) == 0x00u) {
      CHECK((rt & 0x7fu) == 0x00u);
    } else {
      CHECK(rt == u);
    }
  }
}

void test_tensor_ops(nn::DType fp8_dt) {
  nn::Context ctx;
  nn::Tensor t(ctx, {2, 4}, fp8_dt);
  CHECK(t.dtype() == fp8_dt);
  CHECK(t.bytes() == 8u);
  CHECK(t.fp8_data() != nullptr);

  const std::vector<float> vals = {-2.f, -0.5f, -0.25f, 0.f, 0.25f, 0.5f, 1.f, 2.f};
  t.copy_from_host(vals);
  const std::vector<float> back = t.to_host();
  expect_fp8_close(back, vals, 1e-6f, 1e-6f, "fp8 exact roundtrip");

  const std::vector<uint8_t> raw = t.to_host_fp8();
  CHECK(raw.size() == 8u);
  nn::Tensor t2(ctx, {2, 4}, fp8_dt);
  t2.copy_from_host_fp8(raw);
  CHECK(t2.to_host_fp8() == raw);

  // Cross-dtype copies: FP8 -> Float32 -> BFloat16 -> FP8.
  nn::Tensor tf32(ctx, {2, 4}, nn::DType::Float32);
  nn::Tensor tbf16(ctx, {2, 4}, nn::DType::BFloat16);
  nn::Tensor t3(ctx, {2, 4}, fp8_dt);
  tf32.copy_from(t);
  tbf16.copy_from(t);
  t3.copy_from(tbf16);
  expect_fp8_close(tf32.to_host(), vals, 1e-6f, 1e-6f, "fp8->f32");
  expect_fp8_close(tbf16.to_host(), vals, 1e-6f, 1e-6f, "fp8->bf16");
  expect_fp8_close(t3.to_host(), vals, 1e-6f, 1e-6f, "bf16->fp8");

  t3.scale(2.f);
  std::vector<float> doubled = vals;
  for (float& v : doubled) v *= 2.f;
  expect_fp8_close(t3.to_host(), doubled, 1e-6f, 1e-6f, "fp8 scale");

  t3.fill(1.5f);
  for (float v : t3.to_host()) CHECK(v == 1.5f);

  nn::Tensor reshaped = t3.reshape({4, 2});
  CHECK(reshaped.dtype() == fp8_dt);
  CHECK(reshaped.shape() == std::vector<int>({4, 2}));
  for (float v : reshaped.to_host()) CHECK(v == 1.5f);
}

void test_network_and_transformer(nn::DType fp8_dt) {
  std::mt19937 rng(7);
  nn::Context fp8_ctx;
  fp8_ctx.set_activation_dtype(fp8_dt);
  CHECK(fp8_ctx.activation_dtype() == fp8_dt);

  nn::Context fp32_ctx;
  fp32_ctx.set_activation_dtype(nn::DType::Float32);

  nn::MlpConfig mcfg;
  mcfg.input_size = 8;
  mcfg.hidden = {16};
  mcfg.output_size = 4;
  mcfg.activation = nn::Activation::Gelu;

  nn::Network net = nn::build_mlp(fp8_ctx, mcfg, 1);
  nn::Network ref = nn::build_mlp(fp32_ctx, mcfg, 2);
  const auto params = net.parameters();
  const auto ref_params = ref.parameters();
  for (size_t i = 0; i < params.size(); ++i) ref_params[i].value->copy_from(*params[i].value);

  const std::vector<float> host_in = uniform(2 * 8, rng);
  nn::Tensor x(fp8_ctx, {2, 8}, nn::DType::Float32);
  x.copy_from_host(host_in);
  const nn::Tensor& y = net.forward(x);
  CHECK(y.dtype() == fp8_dt);
  expect_finite(y.to_host(), "fp8 mlp fwd");

  nn::Tensor ref_x(fp32_ctx, {2, 8}, nn::DType::Float32);
  ref_x.copy_from_host(host_in);
  const std::vector<float> ref_y = ref.forward(ref_x).to_host();
  expect_fp8_close(y.to_host(), ref_y, 0.15f, 0.2f, "fp8 mlp vs f32");

  const std::vector<float> host_grad(y.numel(), 0.25f);
  nn::Tensor dy(fp8_ctx, y.shape(), nn::DType::Float32);
  dy.copy_from_host(host_grad);
  net.zero_grad();
  net.backward(dy);
  for (const auto& p : net.parameters()) {
    CHECK(p.grad->dtype() == nn::DType::Float32);
    expect_finite(p.grad->to_host(), "fp8 mlp grad");
  }

  // Causal attention with 1-byte FP8 KV cache.
  nn::MultiHeadAttention mha(fp8_ctx, 16, 4, true, true, true, rng);
  nn::MultiHeadAttention::Cache cache{
      nn::Tensor(fp8_ctx, {1, 4, 4, 4}, fp8_dt),
      nn::Tensor(fp8_ctx, {1, 4, 4, 4}, fp8_dt),
      0,
  };
  mha.reset_cache(cache, 1, 4);
  CHECK(cache.k.dtype() == fp8_dt);
  CHECK(cache.v.dtype() == fp8_dt);
  CHECK(cache.k.bytes() == static_cast<size_t>(1 * 4 * 4 * 4));
  for (int t = 0; t < 3; ++t) {
    nn::Tensor xt(fp8_ctx, {1, 1, 16}, nn::DType::Float32);
    xt.copy_from_host(uniform(16, rng));
    const nn::Tensor& ot = mha.forward_cached(xt, cache);
    CHECK(ot.dtype() == fp8_dt);
    expect_finite(ot.to_host(), "fp8 mha cached");
  }

  // Full Transformer prefill + decode_step in FP8 activations.
  nn::TransformerConfig tcfg;
  tcfg.vocab_size = 32;
  tcfg.d_model = 16;
  tcfg.num_heads = 4;
  tcfg.num_kv_heads = 2;
  tcfg.head_dim = 4;
  tcfg.num_layers = 2;
  tcfg.d_ff = 32;
  tcfg.max_seq_len = 16;
  tcfg.activation = nn::TransformerActivation::SwiGLU;
  tcfg.positional = nn::PositionalEncoding::Rope;
  tcfg.qk_norm = true;
  tcfg.causal = true;

  nn::Transformer tr(fp8_ctx, tcfg, 3);
  tr.eval();
  nn::Transformer::GenerateState tr_state;
  nn::IndexTensor prompt(fp8_ctx, {1, 3});
  const int64_t prompt_ids[3] = {1, 5, 9};
  prompt.copy_from_host(prompt_ids, 3);
  const nn::Tensor& pre = tr.prefill(prompt, tr_state, 8);
  CHECK(pre.dtype() == fp8_dt);
  CHECK(tr_state.layer_caches[0].k.dtype() == fp8_dt);
  expect_finite(pre.to_host(), "fp8 transformer prefill");

  nn::IndexTensor tok(fp8_ctx, {1, 1});
  const int64_t tok_id = 4;
  tok.copy_from_host(&tok_id, 1);
  const nn::Tensor& dec = tr.decode_step(tok, tr_state);
  CHECK(dec.dtype() == fp8_dt);
  expect_finite(dec.to_host(), "fp8 transformer decode");
}

}  // namespace

int test_fp8() {
  test_scalar_conversions();
  test_tensor_ops(nn::DType::Float8E4M3);
  test_tensor_ops(nn::DType::Float8E5M2);
  test_network_and_transformer(nn::DType::Float8E4M3);
  test_network_and_transformer(nn::DType::Float8E5M2);
  std::printf("fp8 ok\n");
  return 0;
}
