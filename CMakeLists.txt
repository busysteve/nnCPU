cmake_minimum_required(VERSION 3.24)

project(nn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

option(NNCPU_NATIVE_ARCH "Optimize for the host CPU instruction set (-march=native)" ON)

add_library(nn STATIC
  src/context.cpp
  src/thread_pool.cpp
  src/tensor.cpp
  src/activate.cpp
  src/gemm_cpu.cpp
  src/index_tensor.cpp
  src/init.cpp
  src/config.cpp
  src/elementwise_cpu.cpp
  src/linear.cpp
  src/embedding.cpp
  src/relu.cpp
  src/gelu.cpp
  src/swiglu.cpp
  src/layer_norm.cpp
  src/rms_norm.cpp
  src/dropout.cpp
  src/multi_head_attention.cpp
  src/transformer_block.cpp
  src/transformer.cpp
  src/rnn.cpp
  src/last_step.cpp
  src/conv2d.cpp
  src/max_pool2d.cpp
  src/batch_norm2d.cpp
  src/flatten.cpp
  src/global_avg_pool2d.cpp
  src/residual_block.cpp
  src/network.cpp
  src/optim.cpp
  src/sgd.cpp
  src/adamw.cpp
  src/loss.cpp
  src/checkpoint.cpp
  src/builders.cpp
)

target_include_directories(nn
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

target_link_libraries(nn PUBLIC Threads::Threads)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(nn PRIVATE -Wno-deprecated-declarations)
  if(NNCPU_NATIVE_ARCH AND NOT CMAKE_CROSSCOMPILING)
    target_compile_options(nn PRIVATE -march=native)
  endif()
endif()

set_target_properties(nn PROPERTIES
  POSITION_INDEPENDENT_CODE ON)

add_executable(nn_tests
  tests/test_main.cpp
  tests/test_shapes.cpp
  tests/test_gradients.cpp
  tests/test_checkpoint.cpp
  tests/test_mnist.cpp
  tests/test_bf16.cpp
  tests/test_fp8.cpp
  tests/mnist.cpp
)

target_link_libraries(nn_tests PRIVATE nn)
target_include_directories(nn_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)

enable_testing()
add_test(NAME shapes COMMAND nn_tests shapes)
add_test(NAME grads COMMAND nn_tests grads)
add_test(NAME ckpt COMMAND nn_tests ckpt)
add_test(NAME mnist COMMAND nn_tests mnist)
add_test(NAME bf16 COMMAND nn_tests bf16)
add_test(NAME fp8 COMMAND nn_tests fp8)
set_tests_properties(shapes grads ckpt bf16 fp8 PROPERTIES TIMEOUT 900)
set_tests_properties(mnist PROPERTIES TIMEOUT 7200)
