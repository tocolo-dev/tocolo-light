# Relocatable CMake config for Tocolo Light native archives.
if(NOT TARGET TocoloLight::tocolo_light)
  get_filename_component(_tocolo_root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
  add_library(TocoloLight::tocolo_light SHARED IMPORTED)
  set(_tocolo_inc "${_tocolo_root}/include")
  if(APPLE)
    set(_tocolo_lib "${_tocolo_root}/lib/libtocolo_light.dylib")
  elseif(WIN32)
    set(_tocolo_lib "${_tocolo_root}/lib/tocolo_light.dll")
  else()
    set(_tocolo_lib "${_tocolo_root}/lib/libtocolo_light.so")
  endif()
  set_target_properties(TocoloLight::tocolo_light PROPERTIES
    IMPORTED_LOCATION "${_tocolo_lib}"
    INTERFACE_INCLUDE_DIRECTORIES "${_tocolo_inc}"
  )
endif()
