cmake_minimum_required(VERSION 3.20)
project(wasmtime_libffi LANGUAGES C)

add_library(bridge SHARED src/wasmtime_libffi/bridge.c)
target_compile_features(bridge PRIVATE c_std_11)
set_target_properties(bridge PROPERTIES PREFIX "" OUTPUT_NAME "_bridge")

if(WIN32)
  # CI uses the x64-windows-static-md vcpkg triplet.
  find_path(FFI_INCLUDE_DIR ffi.h REQUIRED)
  find_library(FFI_LIBRARY NAMES ffi libffi REQUIRED)
  target_include_directories(bridge PRIVATE "${FFI_INCLUDE_DIR}")
  target_link_libraries(bridge PRIVATE "${FFI_LIBRARY}")
  target_compile_definitions(bridge PRIVATE FFI_STATIC_BUILD)
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(FFI REQUIRED IMPORTED_TARGET libffi)
  target_link_libraries(bridge PRIVATE PkgConfig::FFI)
endif()

install(TARGETS bridge LIBRARY DESTINATION wasmtime_libffi RUNTIME DESTINATION wasmtime_libffi)
