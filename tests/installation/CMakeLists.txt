# Checks that an installed simdcomp can be used with find_package.
cmake_minimum_required(VERSION 3.14)
project(simdcomp_installation_test C)
find_package(simdcomp REQUIRED)
add_executable(check main.c)
target_link_libraries(check PRIVATE simdcomp::simdcomp)
enable_testing()
add_test(NAME check COMMAND check)
