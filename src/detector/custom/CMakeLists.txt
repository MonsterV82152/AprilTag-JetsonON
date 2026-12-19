add_library(atj_custom SHARED tag_decoder.cpp)
target_include_directories(atj_custom PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_library(atj_binarize STATIC binarize.cu)
target_include_directories(atj_binarize PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(atj_binarize PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(atj_binarize PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fPIC>)

add_library(atj_ccl STATIC cc_label.cu cc_label_cpu.cpp)
target_include_directories(atj_ccl PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(atj_ccl PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(atj_ccl PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fPIC>)

add_library(atj_custom_detector SHARED custom_detector.cpp quad_extract.cpp)
target_include_directories(atj_custom_detector PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(atj_custom_detector PRIVATE atj_interface atj_custom atj_binarize atj_ccl)
target_compile_options(atj_custom_detector PRIVATE $<$<CXX_COMPILER_ID:GNU>:-Wno-free-nonheap-object>)
set_target_properties(atj_custom_detector PROPERTIES
  BUILD_RPATH "$ORIGIN"
  INSTALL_RPATH "$ORIGIN")
