cmake_minimum_required(VERSION 3.24)
file(MAKE_DIRECTORY "${PROFILE_DIR}")

function(expect_error expected)
    execute_process(COMMAND "${INFERPEAK}" ${ARGN}
        RESULT_VARIABLE code OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT code EQUAL 1 OR NOT error MATCHES "${expected}")
        message(FATAL_ERROR "Expected a CLI error matching '${expected}', got ${code}: ${output}${error}")
    endif()
endfunction()

expect_error("requires one backend" --backend all --profile-dir "${PROFILE_DIR}")
expect_error("explicit profile path" --backend vulkan --profile-dir "${PROFILE_DIR}"
    --probe-profile "${PROFILE_DIR}/legacy.json")

set(untouched device_profile.json device_profile.cuda.json device_profile.vulkan.json)
foreach(name IN LISTS untouched)
    file(WRITE "${PROFILE_DIR}/${name}" "keep ${name}")
endforeach()
execute_process(COMMAND "${INFERPEAK}" --backend cpu --calibrate --profile-dir "${PROFILE_DIR}"
    RESULT_VARIABLE code OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT code EQUAL 0)
    message(FATAL_ERROR "CPU-only profile export failed: ${output}${error}")
endif()

file(READ "${PROFILE_DIR}/device_profile.cpu.json" profile)
foreach(name IN LISTS untouched)
    file(READ "${PROFILE_DIR}/${name}" other)
    if(NOT other STREQUAL "keep ${name}")
        message(FATAL_ERROR "CPU profile export changed ${name}")
    endif()
endforeach()
string(JSON schema GET "${profile}" schema_version)
string(JSON backend GET "${profile}" backend)
if(NOT schema STREQUAL "device_profile.v1" OR NOT backend STREQUAL "cpu")
    message(FATAL_ERROR "Unexpected profile identity: ${schema}, ${backend}")
endif()
