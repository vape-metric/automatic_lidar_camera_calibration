cmake_minimum_required(VERSION 3.10)

# fork: the Python module, against the pybind11 of the interpreter it is built for
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
  COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
  OUTPUT_VARIABLE pybind11_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(sensors_calib_mi
  ${CMAKE_CURRENT_LIST_DIR}/MutualInformationModule.cpp
)

target_link_libraries(sensors_calib_mi
  PRIVATE
    ${LIBRARY_NAME}
)

target_compile_options(sensors_calib_mi
  PRIVATE
     $<$<CONFIG:Debug>:-O0 -g -Wall -Werror>
     $<$<CONFIG:Release>:-O3 -Wall -Werror>
)
