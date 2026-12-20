cmake_minimum_required(VERSION 3.16)
project(gz_library_world NONE)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch maps models rviz worlds
  DESTINATION share/${PROJECT_NAME})
install(FILES LICENSE LICENSE-CC-BY-4.0 README.md DESTINATION share/${PROJECT_NAME})
install(PROGRAMS generate_library.py
  DESTINATION lib/${PROJECT_NAME})

# Adds share/gz_library_world/models to GZ_SIM_RESOURCE_PATH when the workspace is sourced
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/hooks/${PROJECT_NAME}.dsv.in")

ament_package()
