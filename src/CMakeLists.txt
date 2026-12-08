set(COMPILE_OPTIONS -Og -g -march=native)

add_executable(main-exe)

target_sources(main-exe PRIVATE main.cpp)

target_compile_options(main-exe PUBLIC ${COMPILE_OPTIONS})

target_link_libraries(main-exe bbgrade)