cmake_minimum_required(VERSION 3.12)
project(llama_speedrun)

# Use Clang as the compiler
set(CMAKE_C_COMPILER clang)
set(CMAKE_CXX_COMPILER clang++)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_C_STANDARD 11)

# Generate compile_commands.json for clangd
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Enable all warnings
if(MSVC)
    add_compile_options(/W4)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Unit 2: GGML Tensors
add_executable(ggml_demo
    unit-2-ggml-tensors/ggml_demo.c
)

# Unit 3: Model Loading
add_executable(model_loader_demo
    unit-3-model-loading/model_loader_demo.cpp
)
target_include_directories(model_loader_demo PRIVATE unit-3-model-loading)

# Unit 4: Tokenization
add_executable(tokenizer_demo
    unit-4-tokenization/tokenizer_demo.cpp
)
target_include_directories(tokenizer_demo PRIVATE unit-4-tokenization)

# Unit 5: Context Creation
add_executable(context_demo
    unit-5-context-creation/context_demo.cpp
)
target_include_directories(context_demo PRIVATE unit-5-context-creation)

# Unit 6: Inference Graph
add_executable(graph_demo
    unit-6-inference-graph/graph_demo.cpp
)
target_include_directories(graph_demo PRIVATE unit-6-inference-graph)

# Unit 7: Sampling
add_executable(sampler_demo
    unit-7-sampling/sampler_demo.cpp
)
target_include_directories(sampler_demo PRIVATE unit-7-sampling)

# Unit 8: KV Cache
add_executable(kv_cache_demo
    unit-8-kv-cache/kv_cache_demo.cpp
)
target_include_directories(kv_cache_demo PRIVATE unit-8-kv-cache)

# Unit 1: Overall (imports from all other units)
# Create a library with all the components
add_library(llama_components STATIC
    unit-3-model-loading/model_loader.cpp
    unit-4-tokenization/tokenizer.cpp
    unit-5-context-creation/context.cpp
    unit-6-inference-graph/graph.cpp
    unit-7-sampling/sampler.cpp
    unit-8-kv-cache/kv_cache.cpp
)

target_include_directories(llama_components PUBLIC
    unit-3-model-loading
    unit-4-tokenization
    unit-5-context-creation
    unit-6-inference-graph
    unit-7-sampling
    unit-8-kv-cache
)

add_executable(llama_overview
    unit-1-overall/llama_overview.cpp
)
target_link_libraries(llama_overview llama_components)

# Print summary
message(STATUS "")
message(STATUS "llama.cpp Speedrun Build Configuration")
message(STATUS "=====================================")
message(STATUS "Compiler: ${CMAKE_CXX_COMPILER}")
message(STATUS "C Compiler: ${CMAKE_C_COMPILER}")
message(STATUS "")
message(STATUS "Units to build:")
message(STATUS "  - Unit 1: Overall (llama_overview)")
message(STATUS "  - Unit 2: GGML Tensors (ggml_demo)")
message(STATUS "  - Unit 3: Model Loading (model_loader_demo)")
message(STATUS "  - Unit 4: Tokenization (tokenizer_demo)")
message(STATUS "  - Unit 5: Context Creation (context_demo)")
message(STATUS "  - Unit 6: Inference Graph (graph_demo)")
message(STATUS "  - Unit 7: Sampling (sampler_demo)")
message(STATUS "  - Unit 8: KV Cache (kv_cache_demo)")
message(STATUS "")
message(STATUS "compile_commands.json will be generated for clangd")
message(STATUS "")
