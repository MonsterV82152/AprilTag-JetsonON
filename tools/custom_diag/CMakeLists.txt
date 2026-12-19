add_executable(custom_diag main.cpp ${CMAKE_SOURCE_DIR}/src/detector/custom/quad_extract.cpp)
target_include_directories(custom_diag PRIVATE
  ${CMAKE_SOURCE_DIR}/src/detector/custom)
target_link_libraries(custom_diag PRIVATE atj_binarize atj_ccl atj_custom ${OpenCV_LIBS})
target_compile_options(custom_diag PRIVATE $<$<CXX_COMPILER_ID:GNU>:-Wno-free-nonheap-object>)
