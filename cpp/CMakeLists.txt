cmake_minimum_required(VERSION 3.10)
project(oak VERSION 1.2.0)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

add_subdirectory(extern/lrsnash EXCLUDE_FROM_ALL)
add_subdirectory(extern/eigen EXCLUDE_FROM_ALL)
add_subdirectory(extern/pybind11 EXCLUDE_FROM_ALL)

# Libpkmn

function(create_library target mode dir)

  add_library(${target} STATIC IMPORTED)

  if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    set(LIB_EXT lib)
    set(LIB_PREFIX "")
  else()
    set(LIB_EXT a)
    set(LIB_PREFIX lib)
  endif()

  set_target_properties(${target} PROPERTIES
    IMPORTED_LOCATION
      ${CMAKE_CURRENT_SOURCE_DIR}/libpkmn/${mode}/${dir}/${LIB_PREFIX}pkmn-showdown.${LIB_EXT}
  )

  if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i[3-6]86")
    target_compile_options(${target} INTERFACE -mavx2)
  endif()

endfunction()

create_library(libpkmn_client_release ReleaseFast client)
create_library(libpkmn_client_debug Debug client)
create_library(libpkmn_chance_release ReleaseFast chance)
create_library(libpkmn_chance_debug Debug chance)

add_library(libpkmn_client INTERFACE)
target_link_libraries(libpkmn_client INTERFACE
  $<IF:$<CONFIG:Debug>,libpkmn_client_debug,libpkmn_client_release>
)
add_library(libpkmn_chance INTERFACE)
target_link_libraries(libpkmn_chance INTERFACE
  $<IF:$<CONFIG:Debug>,libpkmn_chance_debug,libpkmn_chance_release>
)

target_compile_definitions(libpkmn_client INTERFACE LOG CHANCE CALC)
target_compile_definitions(libpkmn_chance INTERFACE CHANCE CALC)

# Targets

# The only TU that includes lrsnash (header-only, slow to instantiate).
add_library(nash_lib STATIC src/nash.cc)
target_include_directories(nash_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(nash_lib PRIVATE lrsnash)
set_target_properties(nash_lib PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(core SHARED src/core.cc)
target_include_directories(core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(core PRIVATE libpkmn_chance pybind11::module eigen nash_lib)
set_target_properties(core PROPERTIES PREFIX "" SUFFIX ".so")
set_target_properties(core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(train SHARED src/train.cc)
target_include_directories(train PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(train PRIVATE libpkmn_chance pybind11::module eigen nash_lib)
set_target_properties(train PROPERTIES PREFIX "" SUFFIX ".so")
set_target_properties(train PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(mcts SHARED src/mcts.cc)
target_include_directories(mcts PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(mcts PRIVATE libpkmn_chance pybind11::module eigen nash_lib)
set_target_properties(mcts PROPERTIES PREFIX "" SUFFIX ".so")
set_target_properties(mcts PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(log SHARED src/log.cc)
target_include_directories(log PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(log PRIVATE libpkmn_client pybind11::module)
set_target_properties(log PROPERTIES PREFIX "" SUFFIX ".so")
set_target_properties(log PROPERTIES POSITION_INDEPENDENT_CODE ON)

# oak.showdown: the Showdown client, pool and sampler (header-only; links
# libpkmn's chance build, as core, for the choice lists).
add_library(showdown SHARED src/showdown.cc)
target_include_directories(showdown PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(showdown PRIVATE libpkmn_chance pybind11::module)
set_target_properties(showdown PROPERTIES PREFIX "" SUFFIX ".so")
set_target_properties(showdown PROPERTIES POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)
find_package(OpenMP)

# oak.env: Showdown-view lockstep SelfPlay, MMD Rollouts, and tokenizing Client
# (links libpkmn_client for protocol logs).
add_library(env SHARED src/env.cc)
target_include_directories(env PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(env PRIVATE libpkmn_client pybind11::module)
if(OpenMP_CXX_FOUND)
  target_link_libraries(env PRIVATE OpenMP::OpenMP_CXX)
endif()
set_target_properties(env PROPERTIES PREFIX "" SUFFIX ".so")
set_target_properties(env PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(_pymod_map "${CMAKE_CURRENT_BINARY_DIR}/pymod.map")
  file(WRITE "${_pymod_map}" "{ global: PyInit_*; local: *; };\n")
  foreach(_pymod core train mcts log showdown env)
    target_link_options(${_pymod} PRIVATE "-Wl,--version-script=${_pymod_map}")
  endforeach()
endif()

# Showdown tracking checkers (tests/showdown/): one standalone program per
# file, outside `all`; `make showdown-checks` builds them. They link the
# client (-Dlog) build for self-play logs.
add_custom_target(showdown-checks)
file(GLOB SHOWDOWN_CHECKS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/showdown/*.cc)
foreach(src ${SHOWDOWN_CHECKS})
  get_filename_component(name ${src} NAME_WE)
  add_executable(${name} EXCLUDE_FROM_ALL ${src})
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/tests/showdown)
  target_link_libraries(${name} PRIVATE libpkmn_client)
  add_dependencies(showdown-checks ${name})
endforeach()

# MMD / token / rollout / pi4 checkers (tests/mmd/): `make mmd-checks`.
add_custom_target(mmd-checks)
file(GLOB MMD_CHECKS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/mmd/*.cc)
foreach(src ${MMD_CHECKS})
  get_filename_component(name ${src} NAME_WE)
  add_executable(${name} EXCLUDE_FROM_ALL ${src})
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/tests/mmd)
  target_link_libraries(${name} PRIVATE libpkmn_client Threads::Threads)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(${name} PRIVATE OpenMP::OpenMP_CXX)
  endif()
  add_dependencies(mmd-checks ${name})
endforeach()

# add_executable(dur src/dur.cc)
# target_include_directories(dur PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
# target_link_libraries(dur PRIVATE libpkmn_client nash_lib)

# add_executable(randbat src/randbat.cc)
# target_link_libraries(randbat PRIVATE libpkmn_chance)