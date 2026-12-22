# Relocatable CMake config for Tocolo Light native archives.
if(NOT TARGET TocoloLight::tocolo_light)
  get_filename_component(_tocolo_root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
  set(_tocolo_inc "${_tocolo_root}/include")
  if(APPLE)
    set(_tocolo_lib "${_tocolo_root}/lib/libtocolo_light.dylib")
  elseif(WIN32)
    set(_tocolo_lib "${_tocolo_root}/lib/tocolo_light.dll")
    set(_tocolo_implib "${_tocolo_root}/lib/tocolo_light.dll.lib")
  else()
    set(_tocolo_lib "${_tocolo_root}/lib/libtocolo_light.so")
  endif()
  if(NOT EXISTS "${_tocolo_lib}")
    set(TocoloLight_FOUND FALSE)
    return()
  endif()
  add_library(TocoloLight::tocolo_light SHARED IMPORTED)
  if(WIN32)
    set_target_properties(TocoloLight::tocolo_light PROPERTIES
      IMPORTED_LOCATION "${_tocolo_lib}"
      IMPORTED_IMPLIB "${_tocolo_implib}"
      INTERFACE_INCLUDE_DIRECTORIES "${_tocolo_inc}"
    )
  else()
    set_target_properties(TocoloLight::tocolo_light PROPERTIES
      IMPORTED_LOCATION "${_tocolo_lib}"
      INTERFACE_INCLUDE_DIRECTORIES "${_tocolo_inc}"
    )
  endif()
  set(TocoloLight_INCLUDE_DIRS "${_tocolo_inc}")
  set(TocoloLight_LIBRARIES TocoloLight::tocolo_light)
endif()
set(TocoloLight_FOUND TRUE)
