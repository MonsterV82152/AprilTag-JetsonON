add_library(atj_reference SHARED reference_detector.cpp)
target_include_directories(atj_reference PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(atj_reference PRIVATE atj_interface ${OpenCV_LIBS})
