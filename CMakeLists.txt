cmake_minimum_required(VERSION 3.10)
project(MyProject)

# Tell CMake to look strictly at your local OpenCV binaries
set(OpenCV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/opencv_install/lib/cmake/opencv4")
find_package(OpenCV REQUIRED)

# Includes your local headers
include_directories(${OpenCV_INCLUDE_DIRS})

add_executable(app main.cpp diffusion.cpp)
add_executable(app_lmlp main_lmlp.cpp diffusion.cpp)

# Links your local binaries to your executable
target_link_libraries(app ${OpenCV_LIBS})
target_link_libraries(app_lmlp ${OpenCV_LIBS})
#target_compile_options(app PRIVATE -fsanitize=address -g)
#target_link_options(app PRIVATE -fsanitize=address)
set(CMAKE_CXX_FLAGS "-O3 -march=native")
