cmake_minimum_required(VERSION 3.16)
project(llm_project LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(nlohmann_json REQUIRED)
find_package(ICU REQUIRED COMPONENTS uc)

find_path(PCRE2_INCLUDE_DIR pcre2.h REQUIRED)
find_library(PCRE2_8_LIBRARY pcre2-8 REQUIRED)

add_executable(tokenizer
    src/cppF/tokenizer/main.cpp
    src/cppF/tokenizer/tokenizer.cpp
)

target_include_directories(tokenizer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cppF/tokenizer
    ${PCRE2_INCLUDE_DIR}
)

target_link_libraries(tokenizer PRIVATE
    nlohmann_json::nlohmann_json
    ICU::uc
    ${PCRE2_8_LIBRARY}
)

add_executable(model_test
    src/cppF/model/main.cpp
    src/cppF/model/model.cpp
    src/cppF/embedding/embedding.cpp
)

target_include_directories(model_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cppF/model
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cppF/embedding
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cppF/tensor
)

target_link_libraries(model_test PRIVATE
    nlohmann_json::nlohmann_json
)
