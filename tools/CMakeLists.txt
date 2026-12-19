add_executable(cuda_smoke cuda_smoke/main.cu)
add_executable(sparse_grid_test sparse_grid_test/main.cpp)
target_link_libraries(sparse_grid_test PRIVATE atj_gpu)
