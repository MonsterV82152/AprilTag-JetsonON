cmake_minimum_required(VERSION 3.24)
project(AprilTagJetsonON LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(ATJ_CUDA_ARCHITECTURES "native" CACHE STRING
    "CUDA architectures: native, 86 (RTX 30xx), 87 (Jetson Orin Nano)")
set(CMAKE_CUDA_ARCHITECTURES ${ATJ_CUDA_ARCHITECTURES})

find_package(OpenCV QUIET COMPONENTS core imgproc imgcodecs calib3d aruco)
set(ATJ_HAVE_ARUCO FALSE)
set(ATJ_HAVE_OPENCV_IMGCODECS FALSE)
if(OpenCV_FOUND)
  set(ATJ_HAVE_ARUCO TRUE)
  set(ATJ_HAVE_OPENCV_IMGCODECS TRUE)
else()
  find_package(OpenCV QUIET COMPONENTS core imgproc imgcodecs calib3d)
  if(OpenCV_FOUND)
    set(ATJ_HAVE_OPENCV_IMGCODECS TRUE)
  endif()
endif()
message(STATUS "OpenCV found=${OpenCV_FOUND} aruco=${ATJ_HAVE_ARUCO} imgcodecs=${ATJ_HAVE_OPENCV_IMGCODECS}")

add_library(atj_interface INTERFACE)
target_include_directories(atj_interface INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_subdirectory(src)
add_subdirectory(tools)
