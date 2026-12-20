# Stanford CS149, assignment 1, Program 1 (Mandelbrot на std::thread)
find_package(Threads REQUIRED)

add_executable(lab_05 main.cpp mandelbrotSerial.cpp mandelbrotThread.cpp ppm.cpp)
target_link_libraries(lab_05 PRIVATE Threads::Threads)
