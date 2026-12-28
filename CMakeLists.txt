cmake_minimum_required(VERSION 3.22)

project(DesktopApp)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build (Debug or Release)" FORCE)
endif()

# Used by the engine modules, so they have to be defined before the engine is added.
add_compile_definitions(
    TEXTURES_PATH="${PROJECT_SOURCE_DIR}/assets/textures/"
    MODELS_PATH="${PROJECT_SOURCE_DIR}/assets/models/"
)

add_subdirectory(bejzak_engine)

if(MSVC)
    add_compile_options($<$<CONFIG:Debug>:/W3>)
else()
    add_compile_options("$<$<CONFIG:Debug>:-Wall;-Wextra;-pedantic>")
endif()

add_executable(${PROJECT_NAME} main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE BejzakEngine)

if(WIN32)
    set(SHADER_COMPILE_SCRIPT
    "${PROJECT_SOURCE_DIR}/bejzak_engine/shaders/compile_shaders.bat")
elseif(UNIX)
    set(SHADER_COMPILE_SCRIPT
    "${PROJECT_SOURCE_DIR}/bejzak_engine/shaders/compile_shaders.sh")
endif()

file(CHMOD ${SHADER_COMPILE_SCRIPT} PERMISSIONS OWNER_EXECUTE OWNER_WRITE OWNER_READ)

add_custom_target(
    CompileShaders
    COMMAND ${SHADER_COMPILE_SCRIPT}
    COMMENT "Compiling shaders...")

add_dependencies(${PROJECT_NAME} CompileShaders)
