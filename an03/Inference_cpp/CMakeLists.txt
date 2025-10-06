cmake_minimum_required(VERSION 3.10)

project(segmentation_project)
set(CMAKE_CXX_STANDARD 17)

# Find OpenCV
find_package(OpenCV REQUIRED)

# Include dirs
include_directories(
    include
    ${OpenCV_INCLUDE_DIRS}
)

# Add library directory for ONNX Runtime
link_directories(${CMAKE_CURRENT_SOURCE_DIR}/lib)

# Source files
set(MAIN_SOURCES 
    DL_Inspector.cpp
    utils.cpp
    inspector_methods.cpp
    model_loader.cpp
)

# Main executable
add_executable(dl_inspector ${MAIN_SOURCES})

# Link against OpenCV + ONNX Runtime
target_link_libraries(dl_inspector
    PRIVATE
    ${OpenCV_LIBS}
    onnxruntime
)
