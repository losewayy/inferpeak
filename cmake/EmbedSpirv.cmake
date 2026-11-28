# Zero-Python SPIR-V embedding helper.
# Compiles each .comp shader via glslc and packs the uint32_t words into a C++20 header.

function(inferpeak_embed_spirv OUTPUT_HEADER)
    set(SHADER_FILES ${ARGN})
    get_filename_component(OUT_DIR "${OUTPUT_HEADER}" DIRECTORY)
    file(MAKE_DIRECTORY "${OUT_DIR}")

    set(SPV_OUTPUTS "")
    set(PAIRS_LIST "")

    foreach(SHADER ${SHADER_FILES})
        get_filename_component(SHADER_ABS "${CMAKE_CURRENT_SOURCE_DIR}/${SHADER}" ABSOLUTE)
        get_filename_component(SHADER_NAME "${SHADER}" NAME_WE)
        set(SPV_FILE "${OUT_DIR}/${SHADER_NAME}.spv")
        get_source_file_property(VULKAN_TARGET "${SHADER}" INFERPEAK_VULKAN_TARGET)
        if(NOT VULKAN_TARGET)
            set(VULKAN_TARGET vulkan1.3)
        endif()
        add_custom_command(
            OUTPUT "${SPV_FILE}"
            COMMAND "${GLSLC_EXECUTABLE}" -O --target-env=${VULKAN_TARGET} -MD -MF "${SPV_FILE}.d"
                    "${SHADER_ABS}" -o "${SPV_FILE}"
            DEPENDS "${SHADER_ABS}"
            DEPFILE "${SPV_FILE}.d"
            COMMENT "Compiling Vulkan compute shader ${SHADER_NAME}.comp"
            VERBATIM
        )
        list(APPEND SPV_OUTPUTS "${SPV_FILE}")
        list(APPEND PAIRS_LIST "${SHADER_NAME}=${SPV_FILE}")
    endforeach()

    set(PACK_SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/pack_spirv.cmake")
    file(WRITE "${PACK_SCRIPT}" "set(OUT_FILE \"${OUTPUT_HEADER}\")\nset(PAIRS \"${PAIRS_LIST}\")\n")
    file(APPEND "${PACK_SCRIPT}" "
file(WRITE \"\${OUT_FILE}\" \"#pragma once\\n#include <cstdint>\\n#include <cstddef>\\n\\nnamespace inferpeak::spv {\\n\\n\")
foreach(PAIR IN LISTS PAIRS)
    string(FIND \"\${PAIR}\" \"=\" EQ_IDX)
    string(SUBSTRING \"\${PAIR}\" 0 \${EQ_IDX} SHADER_NAME)
    math(EXPR PATH_IDX \"\${EQ_IDX} + 1\")
    string(SUBSTRING \"\${PAIR}\" \${PATH_IDX} -1 SPV_PATH)

    file(READ \"\${SPV_PATH}\" HEX_CONTENT HEX)
    string(LENGTH \"\${HEX_CONTENT}\" HEX_LEN)

    file(APPEND \"\${OUT_FILE}\" \"inline constexpr uint32_t \${SHADER_NAME}_words[] = {\\n\")
    set(POS 0)
    set(LINE_BUF \"    \")
    set(COUNT_IN_LINE 0)
    while(POS LESS HEX_LEN)
        math(EXPR P0 \"\${POS} + 0\")
        math(EXPR P1 \"\${POS} + 2\")
        math(EXPR P2 \"\${POS} + 4\")
        math(EXPR P3 \"\${POS} + 6\")
        string(SUBSTRING \"\${HEX_CONTENT}\" \${P0} 2 B0)
        string(SUBSTRING \"\${HEX_CONTENT}\" \${P1} 2 B1)
        string(SUBSTRING \"\${HEX_CONTENT}\" \${P2} 2 B2)
        string(SUBSTRING \"\${HEX_CONTENT}\" \${P3} 2 B3)
        string(APPEND LINE_BUF \"0x\${B3}\${B2}\${B1}\${B0}u, \")
        math(EXPR COUNT_IN_LINE \"\${COUNT_IN_LINE} + 1\")
        if(COUNT_IN_LINE EQUAL 8)
            file(APPEND \"\${OUT_FILE}\" \"\${LINE_BUF}\\n\")
            set(LINE_BUF \"    \")
            set(COUNT_IN_LINE 0)
        endif()
        math(EXPR POS \"\${POS} + 8\")
    endwhile()
    if(NOT COUNT_IN_LINE EQUAL 0)
        file(APPEND \"\${OUT_FILE}\" \"\${LINE_BUF}\\n\")
    endif()
    file(APPEND \"\${OUT_FILE}\" \"};\\ninline constexpr std::size_t \${SHADER_NAME}_size = sizeof(\${SHADER_NAME}_words);\\n\\n\")
endforeach()
file(APPEND \"\${OUT_FILE}\" \"} // namespace inferpeak::spv\\n\")
")

    add_custom_command(
        OUTPUT "${OUTPUT_HEADER}"
        COMMAND "${CMAKE_COMMAND}" -P "${PACK_SCRIPT}"
        DEPENDS ${SPV_OUTPUTS} "${PACK_SCRIPT}"
        COMMENT "Packing SPIR-V shaders into ${OUTPUT_HEADER}"
        VERBATIM
    )
endfunction()
