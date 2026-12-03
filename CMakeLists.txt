cmake_minimum_required(VERSION 3.15)

project(lattice LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(LATTICE_SOURCES
    src/lexer/lexer.cpp
    src/parser/parser.cpp
    src/repl/repl.cpp
    src/runtime/ops.cpp
    src/runtime/numeric_ops.cpp
    src/runtime/evaluator_binary.cpp
    src/runtime/evaluator_statement.cpp
    src/runtime/evaluator_call.cpp
    src/runtime/evaluator_expression.cpp
    src/runtime/random_utils.cpp
    src/runtime/builtins/value_builtins.cpp
    src/runtime/builtins/scalar_math_builtins.cpp
    src/runtime/builtins/tensor_builtins.cpp
    src/runtime/builtins/random_statistics_builtins.cpp
    src/runtime/builtins/record_builtins.cpp
    src/runtime/builtin_signatures.cpp
    src/runtime/value.cpp
    src/runtime/tensor_gpu.cpp
    src/runtime/tensor_utils.cpp
    src/runtime/backends/cpu/backend.cpp
    src/runtime/backends/gpu/dynloader.cpp
    src/runtime/backends/gpu/clblast_loader.cpp
    src/runtime/backends/gpu/opencl_loader.cpp
    src/runtime/backends/gpu/opencl_backend.cpp
    src/runtime/backends/device_quirks.cpp
    src/runtime/backends/device_selector.cpp
    src/runtime/backends/cache_store.cpp
    src/runtime/backends/backend_error.cpp
    src/runtime/backends/backend_log.cpp
    src/runtime/backends/memory_pool.cpp
    src/runtime/backends/memory_utils.cpp
    src/runtime/backends/kernel_registry.cpp
    src/runtime/backends/kernel_build.cpp
    src/runtime/backends/execution_config.cpp
    src/runtime/backends/profiling.cpp
    src/runtime/backends/gpu/cuda_loader.cpp
    src/runtime/backends/gpu/cublas_loader.cpp
    src/runtime/backends/gpu/cuda_backend.cpp
    src/runtime/backends/gpu/hip_loader.cpp
    src/runtime/backends/gpu/hipblas_loader.cpp
    src/runtime/backends/gpu/hip_backend.cpp
    src/runtime/decimal.cpp
    src/runtime/runner.cpp
    src/runtime/type_checker.cpp
    src/builtin/builtins.cpp
)

if(APPLE)
    list(APPEND LATTICE_SOURCES src/runtime/backends/gpu/metal_backend.mm)
endif()

add_library(lattice_lib ${LATTICE_SOURCES})

target_include_directories(lattice_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/OpenCL-Headers
)

if(UNIX AND NOT APPLE)
    target_link_libraries(lattice_lib PRIVATE dl)
endif()

if(APPLE)
    set_source_files_properties(src/runtime/backends/gpu/metal_backend.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    find_library(METAL_FRAMEWORK Metal)
    find_library(MPS_FRAMEWORK MetalPerformanceShaders)
    find_library(FOUNDATION_FRAMEWORK Foundation)
    find_library(QUARTZCORE_FRAMEWORK QuartzCore)
    find_library(ACCELERATE_FRAMEWORK Accelerate)
    if(METAL_FRAMEWORK)
        target_link_libraries(lattice_lib PRIVATE ${METAL_FRAMEWORK})
    endif()
    if(MPS_FRAMEWORK)
        target_link_libraries(lattice_lib PRIVATE ${MPS_FRAMEWORK})
    endif()
    if(FOUNDATION_FRAMEWORK)
        target_link_libraries(lattice_lib PRIVATE ${FOUNDATION_FRAMEWORK})
    endif()
    if(QUARTZCORE_FRAMEWORK)
        target_link_libraries(lattice_lib PRIVATE ${QUARTZCORE_FRAMEWORK})
    endif()
    if(ACCELERATE_FRAMEWORK)
        target_link_libraries(lattice_lib PRIVATE ${ACCELERATE_FRAMEWORK})
        target_compile_definitions(lattice_lib PUBLIC LATTICE_USE_ACCELERATE)
    endif()
endif()

if(UNIX AND NOT APPLE)
    find_package(BLAS)
    if(BLAS_FOUND)
        find_path(CBLAS_INCLUDE_DIR cblas.h)
        if(CBLAS_INCLUDE_DIR)
            target_include_directories(lattice_lib PUBLIC ${CBLAS_INCLUDE_DIR})
            target_link_libraries(lattice_lib PRIVATE ${BLAS_LIBRARIES})
            target_compile_definitions(lattice_lib PUBLIC LATTICE_USE_CBLAS)
        endif()
    endif()
endif()

add_executable(lattice main.cpp)

target_link_libraries(lattice PRIVATE lattice_lib)

add_executable(lattice_bench benchmarks/benchmark_main.cpp)
target_link_libraries(lattice_bench PRIVATE lattice_lib)

enable_testing()
add_executable(lattice_tests
    tests/main.cpp
    tests/test_util.cpp
    tests/lexer/lexer_tests.cpp
    tests/parser/parser_tests.cpp
    tests/runtime/runtime_tests.cpp
    tests/runtime/decimal_rational_tests.cpp
    tests/runtime/complex_tests.cpp
    tests/runtime/tensor_tests.cpp
    tests/runtime/tuple_record_tests.cpp
    tests/runtime/backend_tests.cpp
    tests/runtime/backend_edge_tests.cpp
    tests/runtime/backend_error_tests.cpp
    tests/runtime/backend_log_tests.cpp
    tests/runtime/abi_tests.cpp
    tests/runtime/device_selector_tests.cpp
    tests/runtime/device_quirks_tests.cpp
    tests/runtime/device_buffer_tests.cpp
    tests/runtime/gpu_correctness_tests.cpp
    tests/runtime/gpu_stress_tests.cpp
    tests/runtime/cache_store_tests.cpp
    tests/runtime/memory_pool_tests.cpp
    tests/runtime/kernel_build_tests.cpp
    tests/runtime/kernel_registry_tests.cpp
    tests/runtime/destructuring_tests.cpp
    tests/runtime/error_location_tests.cpp
    tests/runtime/integration_tests.cpp
    tests/runtime/type_checker_tests.cpp
    tests/builtin/builtin_tests.cpp
    tests/builtin/print_tests.cpp
    tests/util/util_tests.cpp
    tests/repl/repl_tests.cpp
    tests/interpreter/interpreter_tests.cpp
    tests/runtime/promotion_tests.cpp
)
target_include_directories(lattice_tests PRIVATE tests)
target_link_libraries(lattice_tests PRIVATE lattice_lib)
add_test(NAME lattice_tests COMMAND lattice_tests)
