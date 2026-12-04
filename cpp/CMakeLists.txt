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

add_library(search_lib STATIC src/search.cc)
target_include_directories(search_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(search_lib PUBLIC libpkmn_chance nash_lib eigen)
set_target_properties(search_lib PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(pyoak SHARED src/pyoak.cc)
target_include_directories(pyoak PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pyoak PRIVATE libpkmn_chance pybind11::module eigen nash_lib)
set_target_properties(pyoak PROPERTIES PREFIX "" SUFFIX ".so")
set_target_properties(pyoak PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(pyoaktrain SHARED src/pyoaktrain.cc)
target_include_directories(pyoaktrain PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pyoaktrain PRIVATE libpkmn_chance pybind11::module eigen nash_lib)
set_target_properties(pyoaktrain PROPERTIES PREFIX "" SUFFIX ".so")
set_target_properties(pyoaktrain PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(pyoaksearch SHARED src/pyoaksearch.cc)
target_include_directories(pyoaksearch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pyoaksearch PRIVATE libpkmn_chance pybind11::module eigen search_lib)
set_target_properties(pyoaksearch PROPERTIES PREFIX "" SUFFIX ".so")
set_target_properties(pyoaksearch PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(pyoaklog SHARED src/pyoaklog.cc)
target_include_directories(pyoaklog PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pyoaklog PRIVATE libpkmn_client pybind11::module)
set_target_properties(pyoaklog PROPERTIES PREFIX "" SUFFIX ".so")
set_target_properties(pyoaklog PROPERTIES POSITION_INDEPENDENT_CODE ON)

# oak.showdown: the Showdown client, pool and sampler (header-only; links
# libpkmn's chance build, as pyoak, for the choice lists).
add_library(pyoakshowdown SHARED src/pyoakshowdown.cc)
target_include_directories(pyoakshowdown PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pyoakshowdown PRIVATE libpkmn_chance pybind11::module)
set_target_properties(pyoakshowdown PROPERTIES PREFIX "" SUFFIX ".so")
set_target_properties(pyoakshowdown PROPERTIES POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)
find_package(OpenMP)

# oak.env: Showdown-view lockstep SelfPlay, MMD Rollouts, and tokenizing Client
# (links libpkmn_client for protocol logs).
add_library(pyoakenv SHARED src/pyoakenv.cc)
target_include_directories(pyoakenv PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pyoakenv PRIVATE libpkmn_client pybind11::module)
if(OpenMP_CXX_FOUND)
  target_link_libraries(pyoakenv PRIVATE OpenMP::OpenMP_CXX)
endif()
set_target_properties(pyoakenv PROPERTIES PREFIX "" SUFFIX ".so")
set_target_properties(pyoakenv PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Torch-free causal net forward pass (nn/causal/net.h): no libpkmn; Accelerate
# + Metal on Apple, Eigen + OpenMP elsewhere.
add_library(pyoaknet SHARED src/pyoaknet.cc)
target_include_directories(pyoaknet PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pyoaknet PRIVATE pybind11::module)
if(APPLE)
  enable_language(OBJCXX)
  set(OAK_METAL_FILE ${CMAKE_CURRENT_SOURCE_DIR}/include/nn/causal/net-metal.metal)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${OAK_METAL_FILE})
  file(READ ${OAK_METAL_FILE} OAK_METAL_SRC)
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/net_metal_src.h.tmp
    "// generated by CMakeLists.txt from include/nn/causal/net-metal.metal\n"
    "static const char* const kMetalSource = R\"ATXMETAL(${OAK_METAL_SRC})ATXMETAL\";\n")
  configure_file(${CMAKE_CURRENT_BINARY_DIR}/net_metal_src.h.tmp ${CMAKE_CURRENT_BINARY_DIR}/net_metal_src.h COPYONLY)
  target_sources(pyoaknet PRIVATE include/nn/causal/net-metal.mm)
  target_include_directories(pyoaknet PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
  target_compile_definitions(pyoaknet PRIVATE OAK_CAUSAL_METAL)
  set_target_properties(pyoaknet PROPERTIES
    OBJCXX_STANDARD 23 OBJCXX_STANDARD_REQUIRED ON OBJCXX_EXTENSIONS OFF)
  set_source_files_properties(include/nn/causal/net-metal.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
  target_link_libraries(pyoaknet PRIVATE "-framework Accelerate" "-framework Metal" "-framework Foundation")
else()
  target_link_libraries(pyoaknet PRIVATE eigen)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(pyoaknet PRIVATE OpenMP::OpenMP_CXX)
  endif()
endif()
set_target_properties(pyoaknet PROPERTIES PREFIX "" SUFFIX ".so")
set_target_properties(pyoaknet PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(_pymod_map "${CMAKE_CURRENT_BINARY_DIR}/pymod.map")
  file(WRITE "${_pymod_map}" "{ global: PyInit_*; local: *; };\n")
  foreach(_pymod pyoak pyoaktrain pyoaksearch pyoaklog pyoakshowdown pyoakenv pyoaknet)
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