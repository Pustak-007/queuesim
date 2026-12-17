cmake_minimum_required(VERSION 3.24)
project(queuesim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(warnings -Wall -Wextra -Wpedantic -Wconversion -Wshadow)

if(SKBUILD)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core MODULE cpp/bindings.cpp)
  target_include_directories(_core PRIVATE cpp/include)
  target_compile_options(_core PRIVATE ${warnings})
  install(TARGETS _core DESTINATION queuesim)
else()
  # Without Python: the sanitizer fuzz test, built without exceptions to show that the engine
  # needs none. `cmake -S . -B build/fuzz && cmake --build build/fuzz && ctest --test-dir build/fuzz`
  # The address sanitizer of Apple clang aborts at start-up on macOS 27, so it can be switched off;
  # bounds checks then come from the hardened standard library.
  option(ADDRESS_SANITIZER "Build the fuzz test with the address sanitizer" ON)
  set(sanitize -fsanitize=undefined -fno-sanitize-recover=all)
  if(ADDRESS_SANITIZER)
    list(APPEND sanitize -fsanitize=address)
  endif()
  enable_testing()
  add_executable(fuzz_engine cpp/tests/fuzz_engine.cpp)
  target_include_directories(fuzz_engine PRIVATE cpp/include)
  target_compile_definitions(fuzz_engine PRIVATE _GLIBCXX_ASSERTIONS
                             _LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG)
  target_compile_options(fuzz_engine PRIVATE ${warnings} -O1 -g -fno-exceptions ${sanitize})
  target_link_options(fuzz_engine PRIVATE ${sanitize})
  add_test(NAME fuzz_engine COMMAND fuzz_engine)
endif()
