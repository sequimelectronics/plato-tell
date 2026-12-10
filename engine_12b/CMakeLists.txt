# tm-layer-readings: TEST-ONLY tool, never part of any server; not installed.
# ggml is named explicitly: the tool calls ggml_backend_load_all() and ggml_backend_tensor_get() itself.
set(TARGET tm-layer-readings)
add_executable(${TARGET} tm_layer_readings.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common llama ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
