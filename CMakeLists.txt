cmake_minimum_required(VERSION 3.10)
project(diffusion_model LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(OpenCV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/opencv_install/lib/cmake/opencv4")
find_package(OpenCV REQUIRED)

if(APPLE)
    set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp")
    set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp")
    set(OpenMP_C_LIB_NAMES "omp")
    set(OpenMP_CXX_LIB_NAMES "omp")
    set(OpenMP_omp_LIBRARY "/opt/homebrew/opt/libomp/lib/libomp.dylib")
endif()
find_package(OpenMP REQUIRED)

add_library(diffusion_core
    src/diffusion.cpp
    src/layers.cpp
    src/models.cpp
    src/latmlp.cpp
    src/utils.cpp
)

target_include_directories(diffusion_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(diffusion_core
    PUBLIC
        ${OpenCV_LIBS}
        OpenMP::OpenMP_CXX
)

target_compile_options(diffusion_core PRIVATE -O3 -march=native)

add_executable(app src/main.cpp)
add_executable(app_lmlp src/train_lmlp.cpp)
add_executable(cnn src/train_cnn.cpp)

target_link_libraries(app PRIVATE diffusion_core)
target_link_libraries(app_lmlp PRIVATE diffusion_core)
target_link_libraries(cnn PRIVATE diffusion_core)

# sanitized debug build for cnn
# target_compile_options(cnn PRIVATE -fsanitize=address -g -fno-omit-frame-pointer)
# target_link_options(cnn PRIVATE -fsanitize=address)
