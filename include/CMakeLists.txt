add_library(bbgrade INTERFACE)

set(MY_HEADERS
  ${CMAKE_CURRENT_SOURCE_DIR}/engine/core.hpp
  ${CMAKE_CURRENT_SOURCE_DIR}/neural_net/core.hpp

)

set(COMPILE_CONFIG -O3 -Wextra -Wall -Werror -march=native)

target_sources(bbgrade
  INTERFACE
  FILE_SET HEADERS
  BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
  FILES ${MY_HEADERS} 
)

target_compile_options(bbgrade INTERFACE ${COMPILE_CONFIG})