cmake_minimum_required(VERSION 3.16)
project(edge_nn_cpp VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(ENN_BUILD_GUI "Build the Qt demo if Qt6 Widgets is found" ON)

if(MSVC)
  add_compile_options(/W4 /permissive-)
else()
  add_compile_options(-Wall -Wextra -Wpedantic -Wconversion -Wno-sign-conversion)
endif()

# ---- engine library: no dependencies beyond the C++17 standard library ----
add_library(enn STATIC
  src/layers.cpp
  src/model.cpp
  src/quant.cpp
  src/io.cpp
  src/signal.cpp)
target_include_directories(enn PUBLIC include)

# ---- command-line tool ----
add_executable(enn_cli tools/enn_cli.cpp)
target_link_libraries(enn_cli PRIVATE enn)

# ---- tests (run with: ctest --test-dir build --output-on-failure) ----
enable_testing()
add_executable(enn_tests tests/test_enn.cpp)
target_link_libraries(enn_tests PRIVATE enn)
target_compile_definitions(enn_tests PRIVATE ENN_ARTIFACTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../artifacts")
add_test(NAME enn_tests COMMAND enn_tests)

# ---- Qt 6 demo (optional) ----
if(ENN_BUILD_GUI)
  find_package(Qt6 QUIET COMPONENTS Widgets)
  if(Qt6_FOUND)
    set(CMAKE_AUTOMOC ON)
    qt_add_executable(enn_gui
      gui/main.cpp
      gui/mainwindow.cpp gui/mainwindow.hpp
      gui/signalplot.cpp gui/signalplot.hpp)
    target_link_libraries(enn_gui PRIVATE enn Qt6::Widgets)
    target_compile_definitions(enn_gui PRIVATE ENN_ARTIFACTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../artifacts")
    set_target_properties(enn_gui PROPERTIES WIN32_EXECUTABLE ON)
    message(STATUS "Qt ${Qt6_VERSION} found: building enn_gui")
  else()
    message(STATUS "Qt6 not found: skipping enn_gui (set CMAKE_PREFIX_PATH to your Qt kit)")
  endif()
endif()
