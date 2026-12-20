# На суперкомпьютере программа собирается скриптом scripts/slurm/build.sh.
# Здесь — необязательная локальная сборка, если на компьютере установлен MPI
# (Linux: OpenMPI/MPICH, Windows: Microsoft MPI). Без MPI цель просто пропускается.
find_package(MPI QUIET COMPONENTS CXX)

if(MPI_CXX_FOUND)
    add_executable(lab_03 main.cpp)
    target_link_libraries(lab_03 PRIVATE matrix MPI::MPI_CXX)
else()
    message(STATUS "MPI не найден: lab_03 локально не собирается (запуск на суперкомпьютере)")
endif()
