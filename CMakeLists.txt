cmake_minimum_required(VERSION 3.24)
project(inferpeak VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(INFERPEAK_ENABLE_CUDA "Enable CUDA backend if toolkit is found" ON)
option(INFERPEAK_ENABLE_VULKAN "Enable Vulkan backend if SDK is found" ON)
option(INFERPEAK_BUILD_TESTS "Build unit tests" ON)

if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
endif()

set(INFERPEAK_CPU_SOURCES src/cpu/cpu_backend.cpp)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|[iI][3-6]86|x86)$")
    set(INFERPEAK_CPU_AVX2_SOURCE src/cpu/cpu_simd_avx2.cpp)
    list(APPEND INFERPEAK_CPU_SOURCES ${INFERPEAK_CPU_AVX2_SOURCE})
    if(MSVC)
        set_source_files_properties(${INFERPEAK_CPU_AVX2_SOURCE} PROPERTIES COMPILE_OPTIONS /arch:AVX2)
    else()
        set_source_files_properties(${INFERPEAK_CPU_AVX2_SOURCE} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    endif()
    set(INFERPEAK_CPU_DEFS INFERPEAK_HAVE_AVX2=1)
endif()

set(INFERPEAK_SOURCES
    src/main.cpp
    src/stats.cpp
    src/report.cpp
    src/gguf_meta.cpp
    src/estimate.cpp
    src/html_report.cpp
    src/diff.cpp
    src/nvml_loader.cpp
    src/storage_probe.cpp
    ${INFERPEAK_CPU_SOURCES}
)

set(INFERPEAK_LIBS "")
set(INFERPEAK_DEFS "")

# Optional CUDA Backend
if(INFERPEAK_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        list(APPEND INFERPEAK_SOURCES src/cuda/cuda_backend.cu)
        list(APPEND INFERPEAK_LIBS CUDA::cudart)
        if(NOT WIN32)
            list(APPEND INFERPEAK_LIBS CUDA::cublasLt)
        endif()
        list(APPEND INFERPEAK_DEFS INFERPEAK_HAS_CUDA=1)
        message(STATUS "inferpeak: CUDA backend enabled (archs=${CMAKE_CUDA_ARCHITECTURES})")
    else()
        message(STATUS "inferpeak: CUDA compiler not found, building without CUDA")
    endif()
endif()

# Optional Vulkan Backend
if(INFERPEAK_ENABLE_VULKAN)
    find_package(Vulkan QUIET)
    if(Vulkan_FOUND)
        find_program(GLSLC_EXECUTABLE glslc HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
        if(GLSLC_EXECUTABLE)
            include(cmake/EmbedSpirv.cmake)
            set(VULKAN_SHADERS
                src/vulkan/shaders/noop.comp
                src/vulkan/shaders/copy_vec4.comp
                src/vulkan/shaders/cache_ladder.comp
                src/vulkan/shaders/gemm_fp32.comp
                src/vulkan/shaders/gemm_fp16_fallback.comp
                src/vulkan/shaders/gemm_coop_fp16.comp
                src/vulkan/shaders/gemm_coop_int8.comp
                src/vulkan/shaders/gemv_q.comp
                src/vulkan/shaders/gemv_calibration.comp
                src/vulkan/shaders/gemv_calibration_dot.comp
                src/vulkan/shaders/gqa_decode.comp
                src/vulkan/shaders/gated_deltanet.comp
            )
            set_source_files_properties(
                src/vulkan/shaders/gemv_calibration.comp src/vulkan/shaders/gemv_calibration_dot.comp
                PROPERTIES INFERPEAK_VULKAN_TARGET vulkan1.1
            )
            set(EMBEDDED_SPV_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_shaders.hpp")
            inferpeak_embed_spirv("${EMBEDDED_SPV_HEADER}" ${VULKAN_SHADERS})
            add_custom_target(inferpeak_shaders DEPENDS "${EMBEDDED_SPV_HEADER}")

            list(APPEND INFERPEAK_SOURCES src/vulkan/vulkan_backend.cpp)
            list(APPEND INFERPEAK_LIBS Vulkan::Vulkan)
            list(APPEND INFERPEAK_DEFS INFERPEAK_HAS_VULKAN=1)
            message(STATUS "inferpeak: Vulkan backend enabled (glslc=${GLSLC_EXECUTABLE})")
        else()
            message(WARNING "inferpeak: glslc not found, building without Vulkan")
        endif()
    else()
        message(STATUS "inferpeak: Vulkan SDK not found, building without Vulkan")
    endif()
endif()

add_executable(inferpeak ${INFERPEAK_SOURCES})
if(MINGW)
    target_link_options(inferpeak PRIVATE -municode)
endif()
target_include_directories(inferpeak PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
target_compile_definitions(inferpeak PRIVATE ${INFERPEAK_DEFS} ${INFERPEAK_CPU_DEFS})
target_link_libraries(inferpeak PRIVATE ${INFERPEAK_LIBS})

if(TARGET inferpeak_shaders)
    add_dependencies(inferpeak inferpeak_shaders)
endif()

if(INFERPEAK_BUILD_TESTS)
    enable_testing()
    add_executable(inferpeak_tests
        tests/test_inferpeak.cpp
        src/stats.cpp
        src/report.cpp
        src/gguf_meta.cpp
        src/estimate.cpp
        src/html_report.cpp
        src/diff.cpp
        src/nvml_loader.cpp
        src/storage_probe.cpp
        ${INFERPEAK_CPU_SOURCES}
    )
    target_include_directories(inferpeak_tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_compile_definitions(inferpeak_tests PRIVATE ${INFERPEAK_CPU_DEFS})
    add_test(NAME inferpeak_unit_tests COMMAND inferpeak_tests)
    add_test(NAME inferpeak_profile_cli
        COMMAND "${CMAKE_COMMAND}" "-DINFERPEAK=$<TARGET_FILE:inferpeak>"
            "-DPROFILE_DIR=${CMAKE_CURRENT_BINARY_DIR}/profile-cli-test"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_profile_cli.cmake")

    find_package(Python3 3.9 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME inferpeak_dit_tests
            COMMAND "${Python3_EXECUTABLE}" -m unittest discover -s tests -p test_dit.py)
        set_tests_properties(inferpeak_dit_tests PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        add_test(NAME inferpeak_bounds_tests
            COMMAND "${Python3_EXECUTABLE}" -m unittest discover -s tests -p test_bounds.py)
        set_tests_properties(inferpeak_bounds_tests PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        add_test(NAME inferpeak_objective_tests
            COMMAND "${Python3_EXECUTABLE}" -m unittest discover -s tests -p test_objective.py)
        set_tests_properties(inferpeak_objective_tests PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()

    find_program(INFERPEAK_NODE_EXECUTABLE node)
    if(INFERPEAK_NODE_EXECUTABLE)
        set(html_fixture "${CMAKE_CURRENT_BINARY_DIR}/inferpeak-html-fixture.html")
        add_test(NAME inferpeak_html_fixture COMMAND inferpeak_tests --html-fixture "${html_fixture}")
        set_tests_properties(inferpeak_html_fixture PROPERTIES FIXTURES_SETUP report_html)
        add_test(NAME inferpeak_html_tests COMMAND "${INFERPEAK_NODE_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_html_report.cjs" "${html_fixture}")
        set_tests_properties(inferpeak_html_tests PROPERTIES FIXTURES_REQUIRED report_html)
        add_test(NAME inferpeak_html_cleanup COMMAND "${CMAKE_COMMAND}" -E rm -f "${html_fixture}")
        set_tests_properties(inferpeak_html_cleanup PROPERTIES FIXTURES_CLEANUP report_html)
    endif()
endif()
