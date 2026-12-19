# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
option(NANOVDB_BUILD_PYTHON_UNITTESTS [=[
  "Include the NanoVDB Python unit test. Requires a python interpreter]=]
${NANOVDB_BUILD_UNITTESTS})

# Stubs are only consumed from an installed wheel (they ship next to the .so
# in nanovdb/), so default ON only when SKBUILD is driving the build. In an
# in-source dev / OpenVDB-CI build the .pyi is not used and stub generation
# can be skipped — which also dodges the macOS CI's sanitizer-runtime
# DYLD_INSERT_LIBRARIES wrapper, under which Python dlopen'ing the .so
# triggers TSan "Interceptors are not working" and aborts stubgen.
option(NANOVDB_BUILD_PYTHON_STUBS
  "Generate .pyi type stubs for the nanovdb Python module (requires nanobind 2.x or newer)."
  ${SKBUILD})

nanobind_add_module(nanovdb_python NB_STATIC
    NanoVDBModule.cc
    PyBuildGrid.cc
    PyCreateNanoGrid.cc
    PyGridChecksum.cc
    PyGridHandle.cc
    PyGridStats.cc
    PyGridValidator.cc
    PyIO.cc
    PyMath.cc
    PyNanoToOpenVDB.cc
    PyPrimitives.cc
    PyRayCrossing.cc
    PySampleFromVoxels.cc
    PyTools.cc
    PyTree.cc
    PyVoxelBlockManager.cc
    cuda/PyDeviceArray.cu
    cuda/PyDeviceGridChecks.cu
    cuda/PyDeviceGridHandle.cu
    cuda/PyDeviceGridOps.cu
    cuda/PyDeviceVoxelBlockManager.cu
    cuda/PyInjectData.cu
    cuda/PyMeshToGrid.cu
    cuda/PyNumba.cu
    cuda/PyPointsToGrid.cu
    cuda/PyRayCrossing.cu
    cuda/PySampleFromVoxels.cu
    cuda/PySignedFloodFill.cu
    cuda/PyStream.cu
)

target_include_directories(nanovdb_python PRIVATE ${CUDA_INCLUDE_DIRECTORY})
if(NANOVDB_USE_CUDA)
  # nanobind's own headers trip nvcc front-end diagnostics (nb_func.h as of
  # nanobind 3.0.0), which --Werror=all-warnings turns into errors. Third-party
  # code isn't ours to fix: hand nvcc the nanobind include as a system
  # directory, which exempts its headers from the front end's diagnostics.
  # Passed as a raw option because the Visual Studio generator flattens
  # CMake-level SYSTEM include directories to ordinary ones for CUDA sources.
  target_compile_options(nanovdb_python PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-isystem ${NB_DIR}/include>")
endif()
if(NANOVDB_USE_CUDA)
  # The device functions behind nanovdb.numba, as relocatable PTX beside the
  # module for Numba kernels to link. PTX for the lowest architecture the build
  # targets runs on every newer GPU, as the driver compiles it on first use.
  set(_numba_archs ${CMAKE_CUDA_ARCHITECTURES})
  if("native" IN_LIST _numba_archs)
    list(APPEND _numba_archs ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
  endif()
  if("all" IN_LIST _numba_archs)
    list(APPEND _numba_archs ${CMAKE_CUDA_ARCHITECTURES_ALL})
  endif()
  if("all-major" IN_LIST _numba_archs)
    list(APPEND _numba_archs ${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR})
  endif()
  set(NANOVDB_NUMBA_PTX_ARCH "")
  foreach(_arch IN LISTS _numba_archs)
    string(REGEX MATCH "^[0-9]+" _arch_number "${_arch}")
    if(_arch_number AND (NOT NANOVDB_NUMBA_PTX_ARCH OR _arch_number LESS NANOVDB_NUMBA_PTX_ARCH))
      set(NANOVDB_NUMBA_PTX_ARCH ${_arch_number})
    endif()
  endforeach()
  if(NOT NANOVDB_NUMBA_PTX_ARCH)
    set(NANOVDB_NUMBA_PTX_ARCH 75)
  endif()
  add_library(nanovdb_numba_ptx OBJECT numba/NumbaDeviceFunctions.cu)
  target_link_libraries(nanovdb_numba_ptx PRIVATE nanovdb)
  set_target_properties(nanovdb_numba_ptx PROPERTIES
    CUDA_PTX_COMPILATION ON
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES ${NANOVDB_NUMBA_PTX_ARCH}-virtual)
  add_dependencies(nanovdb_python nanovdb_numba_ptx)
  # A new PTX relinks the module, which reruns the copy below.
  set_property(TARGET nanovdb_python APPEND PROPERTY LINK_DEPENDS $<TARGET_OBJECTS:nanovdb_numba_ptx>)
  add_custom_command(TARGET nanovdb_python POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      $<TARGET_OBJECTS:nanovdb_numba_ptx> $<TARGET_FILE_DIR:nanovdb_python>/nanovdb_numba.ptx
    COMMAND_EXPAND_LISTS
    VERBATIM)
endif()
target_link_libraries(nanovdb_python PRIVATE nanovdb ${CUDA_LIBRARIES} ${NANOVDB_ZLIB} ${NANOVDB_OPENVDB} ${NANOVDB_TBB})
target_compile_definitions(nanovdb_python PRIVATE ${NANOVDB_USE_CUDA_FLAG} ${NANOVDB_USE_ZLIB_FLAG} ${NANOVDB_USE_OPENVDB_FLAG} ${NANOVDB_USE_TBB_FLAG})
set_target_properties(nanovdb_python PROPERTIES OUTPUT_NAME "nanovdb")
if(SKBUILD)
  set_target_properties(nanovdb_python PROPERTIES INSTALL_RPATH "$ORIGIN/../../openvdb/lib")
  install(TARGETS nanovdb_python DESTINATION ${NANOVDB_INSTALL_LIBDIR})
  if(NANOVDB_USE_CUDA)
    install(FILES $<TARGET_OBJECTS:nanovdb_numba_ptx> DESTINATION ${NANOVDB_INSTALL_LIBDIR}
      RENAME nanovdb_numba.ptx)
  endif()
  install(FILES __init__.py DESTINATION nanovdb)
  # Ship the nanovdb C/C++ headers inside the Python wheel so downstream
  # extension authors can compile against the same NanoVDB the wheel was
  # built with. nanovdb.get_include() resolves to this directory at runtime.
  install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../
          DESTINATION nanovdb/include/nanovdb
          FILES_MATCHING
            PATTERN "*.h"
            PATTERN "*.cuh"
            PATTERN "python" EXCLUDE
            PATTERN "examples" EXCLUDE
            PATTERN "unittest" EXCLUDE
            PATTERN "cmd" EXCLUDE
            PATTERN "docs" EXCLUDE)
else()
  install(TARGETS nanovdb_python DESTINATION ${VDB_PYTHON_INSTALL_DIRECTORY})
  if(NANOVDB_USE_CUDA)
    install(FILES $<TARGET_OBJECTS:nanovdb_numba_ptx> DESTINATION ${VDB_PYTHON_INSTALL_DIRECTORY}
      RENAME nanovdb_numba.ptx)
  endif()
endif()

# .pyi type stubs for IDE / type-checker support. Driven by the CMake helper
# that ships with nanobind 2.x; silently skipped on older nanobind where the
# helper does not exist.
if(NANOVDB_BUILD_PYTHON_STUBS AND COMMAND nanobind_add_stub)
  # Recursive generation writes stubs/nanovdb/{__init__,cuda,io,math}.pyi plus
  # stubs/nanovdb/tools/{__init__,build,cuda}.pyi, one file per submodule.
  set(NANOVDB_STUB_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/stubs")
  nanobind_add_stub(nanovdb_python_stub
    MODULE nanovdb
    RECURSIVE
    PATTERN_FILE "${CMAKE_CURRENT_SOURCE_DIR}/stubgen_patterns.txt"
    OUTPUT_PATH "${NANOVDB_STUB_OUTPUT_DIR}"
    OUTPUT "${NANOVDB_STUB_OUTPUT_DIR}/nanovdb/__init__.pyi"
    PYTHON_PATH $<TARGET_FILE_DIR:nanovdb_python>
    DEPENDS nanovdb_python
    MARKER_FILE "${NANOVDB_STUB_OUTPUT_DIR}/py.typed"
    INCLUDE_PRIVATE)
  if(SKBUILD)
    # The wheel imports nanovdb/__init__.py, which re-exports the extension
    # installed at nanovdb/lib/nanovdb.*.so. The generated stub package must
    # sit beside that extension as nanovdb/lib/nanovdb/, and the package
    # level __init__.pyi re-exports it under the public nanovdb name.
    install(DIRECTORY "${NANOVDB_STUB_OUTPUT_DIR}/nanovdb"
      DESTINATION ${NANOVDB_INSTALL_LIBDIR})
    install(FILES __init__.pyi "${NANOVDB_STUB_OUTPUT_DIR}/py.typed"
      DESTINATION nanovdb)
  endif()
elseif(NANOVDB_BUILD_PYTHON_STUBS)
  message(STATUS
    "NANOVDB_BUILD_PYTHON_STUBS is ON but nanobind_add_stub is unavailable "
    "(nanobind >= 2.0 required). Skipping stub generation.")
endif()

# pytest
if(NANOVDB_BUILD_PYTHON_UNITTESTS)

  set(NANOVDB_PYTHON_WORKING_DIR "${CMAKE_CURRENT_BINARY_DIR}")
  if(WIN32)
    set(NANOVDB_PYTHON_WORKING_DIR "${NANOVDB_PYTHON_WORKING_DIR}/$<CONFIG>")
  endif()

  add_test(NAME pytest_nanovdb
    COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/TestNanoVDB.py -v
    WORKING_DIRECTORY "${NANOVDB_PYTHON_WORKING_DIR}")

  # CuPy interop with the device bindings; skips without CUDA, a GPU or CuPy.
  add_test(NAME pytest_nanovdb_gpu_interop
    COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/TestGpuInterop.py -v
    WORKING_DIRECTORY "${NANOVDB_PYTHON_WORKING_DIR}")

  # Smoke-run every example script (they self-skip when optional
  # dependencies such as NumPy or OpenVDB are unavailable). The GPU examples
  # JIT-compile kernels (NVRTC, Triton, Numba), which can take a while.
  add_test(NAME pytest_nanovdb_examples
    COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/TestExamples.py -v
    WORKING_DIRECTORY "${NANOVDB_PYTHON_WORKING_DIR}")
  set_tests_properties(pytest_nanovdb_examples PROPERTIES TIMEOUT 1200)

  if(WIN32)
    set(PYTHONPATH "$ENV{PYTHONPATH};${NANOVDB_PYTHON_WORKING_DIR}")
    string(REPLACE "\\;" ";" PYTHONPATH "${PYTHONPATH}")
    string(REPLACE ";" "\\;" PYTHONPATH "${PYTHONPATH}")
    set_tests_properties(pytest_nanovdb pytest_nanovdb_gpu_interop pytest_nanovdb_examples
      PROPERTIES ENVIRONMENT "PYTHONPATH=${PYTHONPATH}")
  else()
    set_tests_properties(pytest_nanovdb pytest_nanovdb_gpu_interop pytest_nanovdb_examples
      PROPERTIES ENVIRONMENT "PYTHONPATH=$ENV{PYTHONPATH}:${NANOVDB_PYTHON_WORKING_DIR}")
  endif()
endif()
