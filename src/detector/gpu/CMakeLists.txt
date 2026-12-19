add_library(atj_gpu STATIC sparse_grid.cu)
target_include_directories(atj_gpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
