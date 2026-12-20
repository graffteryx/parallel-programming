cmake_minimum_required(VERSION 3.13)
project(parallel_programming LANGUAGES CXX)

# C++11 — чтобы тот же код собирался старыми компиляторами на суперкомпьютере
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# По умолчанию собираем с оптимизациями: замеры времени в Debug бессмысленны
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Флаги предупреждений только для C++ (компилятор CUDA nvcc их не понимает)
if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)   # fopen без предупреждений
else()
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
endif()

# Все исполняемые файлы — в build/bin (в Visual Studio — build/bin/Release)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# src/matrix.hpp доступен всем лабораторным
add_library(matrix INTERFACE)
target_include_directories(matrix INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Подключаем только те лабораторные, которые уже есть в репозитории
foreach(lab lab_01 lab_02 lab_03 lab_04 lab_05)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/${lab}/CMakeLists.txt)
        add_subdirectory(src/${lab})
    endif()
endforeach()
