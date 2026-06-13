cmake_minimum_required(VERSION 3.16)
project(ConfigUiCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(config_ui WIN32
    src/main.cpp
)
