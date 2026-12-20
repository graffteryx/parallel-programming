# Основной способ сборки ЛР4 — в Google Colab (scripts/colab/lab_04.ipynb, там nvcc вызывается
# напрямую). Здесь — необязательная локальная сборка для компьютера с видеокартой NVIDIA
# и установленным CUDA Toolkit. Без CUDA цель просто пропускается.
include(CheckLanguage)
check_language(CUDA)

if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
            set(CMAKE_CUDA_ARCHITECTURES native)   # под видеокарту этого компьютера
        else()
            set(CMAKE_CUDA_ARCHITECTURES 75)
        endif()
    endif()
    enable_language(CUDA)
    add_executable(lab_04 main.cu)
    target_link_libraries(lab_04 PRIVATE matrix)
else()
    message(STATUS "CUDA не найдена: lab_04 локально не собирается (запуск в Google Colab)")
endif()
