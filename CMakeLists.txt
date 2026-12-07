cmake_minimum_required(VERSION 3.20)
project(kws_attention_256k VERSION 0.0.0 LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(TA_WERROR "Treat compiler warnings as errors" ON)
option(TA_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
# Golden vectors written by scripts/gen_golden.py. When empty, the end-to-end
# model test is not registered (CI always sets it).
set(TA_GOLDEN "" CACHE PATH "Directory with model.tam, inputs.bin, expected.bin, meta.txt")

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    set(TA_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
        -Wstrict-prototypes -Wcast-qual)
    if(TA_WERROR)
        list(APPEND TA_WARNINGS -Werror)
    endif()
endif()

if(TA_SANITIZE)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    add_link_options(-fsanitize=address,undefined)
endif()

# Runtime: C99, no heap. Kept portable so the same sources build for a
# Cortex-M or an ESP32-S3 later.
add_library(ta STATIC
    runtime/src/arena.c
    runtime/src/kernels.c
    runtime/src/model.c
)
target_include_directories(ta PUBLIC runtime/include)
target_compile_options(ta PRIVATE ${TA_WARNINGS})

enable_testing()

add_executable(test_arena tests/c/test_arena.c)
target_link_libraries(test_arena PRIVATE ta)
target_compile_options(test_arena PRIVATE ${TA_WARNINGS})
add_test(NAME arena COMMAND test_arena)

add_executable(test_kernels tests/c/test_kernels.c)
target_link_libraries(test_kernels PRIVATE ta)
target_compile_options(test_kernels PRIVATE ${TA_WARNINGS})
add_test(NAME kernels COMMAND test_kernels)

# Batch runner for PC / Pi: model + int8 inputs -> int32 logits, optional peak measurement.
add_executable(ta_run apps/ta_run.c)
target_link_libraries(ta_run PRIVATE ta)
target_compile_options(ta_run PRIVATE ${TA_WARNINGS})

if(TA_GOLDEN)
    add_executable(test_model tests/c/test_model.c)
    target_link_libraries(test_model PRIVATE ta)
    target_compile_options(test_model PRIVATE ${TA_WARNINGS})
    add_test(NAME model_golden COMMAND test_model ${TA_GOLDEN})
endif()
