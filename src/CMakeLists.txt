#################################################################
#  CMake configure file for Monte Carlo eXtreme (MCX)
#  Qianqian Fang <q.fang at neu.edu>
#  2018/08/26
#################################################################
# Note: when multiple gcc versions are installed, cmake may find
# the highest version, but nvcc may throw an error saying it does
# not support this gcc version. To solve this, one should run
#      CC=gcc-X CXX=g++-X cmake ..
# where "X" is the version (such as 9) that both installed on
# your system and is supported by nvcc
#################################################################

cmake_minimum_required(VERSION 3.3)

project(mcxcl)

if(${CMAKE_VERSION} VERSION_GREATER "3.11.20")
    cmake_policy(SET CMP0074 NEW)  # to make -DOPENCL_ROOT= work with newer CMake versions as well
endif()

#find_package(OpenMP REQUIRED)
find_package(OpenCL REQUIRED)

find_package(Threads REQUIRED)

option(BUILD_MEX "Build mex" ON)
# exact 64-bit fixed-point output sums (order-independent); OFF builds the float sums of the
# releases before v2026, as "make floatsum" does
option(USE_FIXEDPOINT "Accumulate the output as 64-bit fixed-point integers" ON)

if(BUILD_PYTHON)
    add_subdirectory(pybind11)
    find_package (Python3 COMPONENTS Interpreter Development)
    include_directories(${PYTHON_INCLUDE_DIRS})
endif()

if(BUILD_MEX)
    find_package(Matlab)
endif()

set(CMAKE_CXX_FLAGS "-DMCX_EMBED_CL -DMCX_OPENCL -DUSE_OPENCL -DUSE_OS_TIMER -D_hypot=hypot")
if(USE_FIXEDPOINT)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DUSE_FIXEDPOINT")
endif()
set(CMAKE_C_FLAGS "${CMAKE_CXX_FLAGS}")

if( ${CMAKE_COMPILER_IS_GNUCXX} )
    if(WIN32)
        set(CMAKE_CXX_STANDARD_LIBRARIES "${CMAKE_CXX_STANDARD_LIBRARIES} -static-libgcc -static-libstdc++ -Wl,-Bstatic,--whole-archive -lwinpthread -lgomp -Wl,--no-whole-archive -Wl,-Bdynamic")
    elseif(APPLE)
        set(CMAKE_CXX_STANDARD_LIBRARIES "${CMAKE_CXX_STANDARD_LIBRARIES} -static-libgcc -static-libstdc++")
    else()
        # do not export the symbols of the static libstdc++/libgcc: their GNU_UNIQUE symbols
        # (std::locale facet ids) are merged process-wide, so a module using the system libstdc++
        # (such as _pmcx, which pmcxcl imports) could crash in std::cout after _pmcxcl was loaded
        set(CMAKE_CXX_STANDARD_LIBRARIES "${CMAKE_CXX_STANDARD_LIBRARIES} -static-libgcc -static-libstdc++ -Wl,--exclude-libs,ALL")
    endif()
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -g -pedantic -Wall -fPIC -O3 -std=c99")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -pedantic -Wall -fPIC -O3")
endif()

# C Options
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../lib)

set(RESOURCE_COMPILER xxd)
set(RESOURCE_INPUT "mcx_core.cl")
set(RESOURCE_OUTPUT "${CMAKE_SOURCE_DIR}/mcx_core.clh")

add_custom_target(
    clheader
    COMMAND bash -c "cd ${CMAKE_SOURCE_DIR}; ${RESOURCE_COMPILER} -i ${RESOURCE_INPUT} | sed 's/\\([0-9a-f]\\)$/\\0, 0x00/' > ${RESOURCE_OUTPUT}"
    comment "Compiling ${RESOURCE_INPUT} to ${RESOURCE_OUTPUT}"
    VERBATIM
)

# Add include directories
include_directories(${OPENCL_INCLUDE_DIR})

# jdai (jdai/jdai.hpp, one header): JSON, BJData and JData; its implementation is compiled once,
# in jdai/jdai_impl.cpp, which MSVC needs /bigobj for
set(JDAI_SRC mcx_jdata.cpp mcx_jdata.hpp jdai/jdai_impl.cpp jdai/jdai.hpp)
if(MSVC)
    set_source_files_properties(jdai/jdai_impl.cpp PROPERTIES COMPILE_OPTIONS /bigobj)
endif()
# jdai is C++11; compilers that default to C++98 (Apple clang on some macOS versions) are told so
if(NOT MSVC)
    set_source_files_properties(jdai/jdai_impl.cpp mcx_jdata.cpp mcx_shapes.cpp PROPERTIES COMPILE_FLAGS -std=c++11)
endif()

# mcxlab and pmcx (MCX_CONTAINER) read no files: they use jdai's JSON reader only (shapes,
# translations), and the linker drops the rest of jdai (MSVC does so by default, /OPT:REF)
function(mcx_drop_unused target)
    target_compile_definitions(${target} PRIVATE JDAI_API= LZ4LIB_VISIBILITY=)  # jdai's (and LZ4's) C functions are not exported
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE -ffunction-sections -fdata-sections -fvisibility=hidden)
        if(APPLE)
            set_property(TARGET ${target} APPEND_STRING PROPERTY LINK_FLAGS " -Wl,-dead_strip")
        else()
            set_property(TARGET ${target} APPEND_STRING PROPERTY LINK_FLAGS " -Wl,--gc-sections")
        endif()
    endif()
endfunction()

# Create mcx library
add_library(mcxcl STATIC
    mcx_host.cpp
    mcx_host.h
    mcx_utils.c
    mcx_utils.h
    mcx_shapes.cpp
    mcx_shapes.h
    mcx_bench.h
    mcx_tictoc.c
    mcx_tictoc.h
    mcx_lang.c
    mcx_lang.h
    mcx_neurojson.cpp
    mcx_neurojson.h
    mcx_mie.cpp
    mcx_mie.h
    ${JDAI_SRC}
    )

# Add all project units
add_executable(
    mcxcl-exe
    mcxcl.c
    )

set_target_properties(mcxcl-exe
        PROPERTIES OUTPUT_NAME mcxcl)

# Link options
target_link_libraries(
    mcxcl-exe
    mcxcl
    OpenCL::OpenCL
    Threads::Threads
    )

add_dependencies(mcxcl clheader)
add_dependencies(mcxcl-exe clheader)

if (BUILD_PYTHON)
    add_library(_pmcxcl MODULE
            mcx_host.cpp
            mcx_host.h
            mcx_utils.c
            mcx_utils.h
            mcx_shapes.cpp
            mcx_shapes.h
            mcx_bench.h
            mcx_tictoc.c
            mcx_tictoc.h
            mcx_lang.c
            mcx_lang.h
            mcx_mie.cpp
            mcx_mie.h
            ${JDAI_SRC}
            pmcxcl.cpp
            )
    target_compile_definitions(_pmcxcl PUBLIC MCX_CONTAINER PYBIND11_VERSION_MAJOR)

    target_link_libraries(_pmcxcl pybind11::module pybind11::lto pybind11::windows_extras OpenCL::OpenCL Threads::Threads)

    mcx_drop_unused(_pmcxcl)
    pybind11_extension(_pmcxcl)
    pybind11_strip(_pmcxcl)

    add_dependencies(_pmcxcl clheader)
    set_target_properties(_pmcxcl PROPERTIES CXX_VISIBILITY_PRESET "hidden")
endif()

# Build mex file
if(BUILD_MEX AND Matlab_FOUND)
    # Create mcx-matlab library
    add_library(mcxcl-matlab STATIC
            mcx_host.cpp
            mcx_host.h
            mcx_utils.c
            mcx_utils.h
            mcx_shapes.cpp
            mcx_shapes.h
            mcx_bench.h
            mcx_tictoc.c
            mcx_tictoc.h
            mcx_lang.c
            mcx_lang.h
            mcx_mie.cpp
            mcx_mie.h
            ${JDAI_SRC}
            )

    target_compile_definitions(mcxcl-matlab PUBLIC MCX_CONTAINER MATLAB_MEX_FILE USE_OPENCL MCX_OPENCL MCX_EMBED_CL)
    mcx_drop_unused(mcxcl-matlab)

    if(${CMAKE_VERSION} VERSION_LESS "3.24.0")
            matlab_add_mex(
              NAME mcxlabcl
              SRC mcxlabcl.cpp
              LINK_TO mcxcl-matlab OpenCL::OpenCL
            )
    else()
            matlab_add_mex(
              NAME mcxlabcl
              SRC mcxlabcl.cpp
              NO_IMPLICIT_LINK_TO_MATLAB_LIBRARIES
              LINK_TO ${Matlab_MEX_LIBRARY} ${Matlab_MX_LIBRARY} mcxcl-matlab OpenCL::OpenCL
            )
    endif()

    target_compile_definitions(mcxlabcl PUBLIC MCX_CONTAINER MATLAB_MEX_FILE USE_OPENCL MCX_OPENCL MCX_EMBED_CL)
    mcx_drop_unused(mcxlabcl)

    set_target_properties(mcxlabcl
            PROPERTIES OUTPUT_NAME ${CMAKE_SOURCE_DIR}/../mcxlabcl/mcxcl)
    add_dependencies(mcxlabcl clheader)

endif()
