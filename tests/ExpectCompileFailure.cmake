set(build_command "${CMAKE_COMMAND}" --build "${BUILD_DIR}" --target "${TARGET}")
if (NOT CONFIG STREQUAL "")
    list(APPEND build_command --config "${CONFIG}")
endif ()

execute_process(COMMAND ${build_command}
        RESULT_VARIABLE result
        OUTPUT_VARIABLE stdout
        ERROR_VARIABLE stderr)

if (result STREQUAL "0")
    message(FATAL_ERROR "${TARGET} unexpectedly compiled")
endif ()

string(FIND "${stdout}\n${stderr}" "${DIAGNOSTIC}" diagnostic_position)
if (diagnostic_position EQUAL -1)
    message(FATAL_ERROR "${TARGET} failed without the expected diagnostic '${DIAGNOSTIC}'\n${stdout}\n${stderr}")
endif ()
