cmake_minimum_required(VERSION 3.18)
project(av1cuda VERSION 0.3.0 LANGUAGES C)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
include(GNUInstallDirs)
# Installed binaries find the installed library relative to themselves, so a relocated prefix works without LD_LIBRARY_PATH.
set(CMAKE_INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")

option(AV1C_WITH_CUDA "Build the CUDA backend when a CUDA compiler is available" ON)
option(AV1C_BUILD_TESTS "Build unit tests and register the dav1d stress test" ON)
option(AV1C_SANITIZE "Build with AddressSanitizer + UBSan" OFF)

set(AV1C_SRCS src/encoder.c src/bitwriter.c src/obu.c src/kernels_ref.c src/rangecoder.c
              src/tile.c src/invtx.c src/mc.c src/deblock.c src/cdef.c src/lr.c)

if(AV1C_WITH_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    # 61 = Pascal (GTX 10xx), 75 = Turing, 86 = Ampere, 89 = Ada.
    # CUDA 13 dropped Pascal; with CUDA 13+ pass -DCMAKE_CUDA_ARCHITECTURES="75;86;89".
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 61 75 86 89)
    endif()
    list(APPEND AV1C_SRCS src/kernels.cu)
    set(AV1C_HAVE_CUDA ON)
  else()
    message(STATUS "CUDA compiler not found: building the CPU backend only")
  endif()
endif()

add_library(av1cuda SHARED ${AV1C_SRCS})
set_target_properties(av1cuda PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION 0 C_VISIBILITY_PRESET default)
target_include_directories(av1cuda PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                          $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
                                  PRIVATE src)
target_link_libraries(av1cuda PRIVATE m)
target_compile_options(av1cuda PRIVATE $<$<COMPILE_LANGUAGE:C>:-Wall -Wextra>)
if(AV1C_HAVE_CUDA)
  target_compile_definitions(av1cuda PUBLIC AV1C_HAVE_CUDA=1)
  set_target_properties(av1cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()
if(AV1C_SANITIZE)
  target_compile_options(av1cuda PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(av1cuda PUBLIC -fsanitize=address,undefined)
endif()

add_executable(av1cuda_cli tools/av1cuda_cli.c)
target_link_libraries(av1cuda_cli PRIVATE av1cuda)
set_target_properties(av1cuda_cli PROPERTIES OUTPUT_NAME av1cuda)

# ---- install + pkg-config ----
install(TARGETS av1cuda av1cuda_cli
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/av1cuda.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES python/av1cuda.py DESTINATION ${CMAKE_INSTALL_DATADIR}/av1cuda/python)
# relocatable: prefix is derived from the .pc file location so `cmake --install --prefix X` works
file(RELATIVE_PATH AV1C_PC_RELROOT "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/pkgconfig" "${CMAKE_INSTALL_PREFIX}")
configure_file(cmake/av1cuda.pc.in av1cuda.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/av1cuda.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

# ---- tests ----
if(AV1C_BUILD_TESTS)
  enable_testing()
  add_executable(test_kernels tests/test_kernels.c)
  target_link_libraries(test_kernels PRIVATE av1cuda m)
  target_include_directories(test_kernels PRIVATE src)
  add_test(NAME kernels COMMAND test_kernels)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import av, numpy" RESULT_VARIABLE _pyav OUTPUT_QUIET ERROR_QUIET)
    if(_pyav EQUAL 0)
      add_test(NAME dav1d_bitexact
               COMMAND ${CMAKE_COMMAND} -E env AV1C_CLI=$<TARGET_FILE:av1cuda_cli>
                       AV1C_LIBDIR=$<TARGET_FILE_DIR:av1cuda> ${Python3_EXECUTABLE}
                       ${CMAKE_CURRENT_SOURCE_DIR}/tests/stress_dav1d.py
               WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
      set_tests_properties(dav1d_bitexact PROPERTIES TIMEOUT 900)
    else()
      message(STATUS "python 'av' and 'numpy' not importable: dav1d bit-exact test not registered (pip install av numpy)")
    endif()
  endif()
endif()

message(STATUS "av1cuda ${PROJECT_VERSION}: CUDA backend ${AV1C_HAVE_CUDA}, tests ${AV1C_BUILD_TESTS}")
