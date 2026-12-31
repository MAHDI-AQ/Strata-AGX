# engine/cmake/agx_vision_libspng.cmake
# libspng-fast-decode: Optional libspng (+ libdeflate) fast 8-bit PNG decode for strata_vit_own.
# Runtime opt-in via STRATA_VISION_LIBSPNG=1; fails closed cleanly to stb_image when
# disabled or when libspng headers/libraries are absent on the build host.
option(STRATA_AGX_EXT "Enable Strata-AGX sidecar extensions" ON)
option(STRATA_VISION_LIBSPNG "Auto-detect and link libspng (+ libdeflate) for opt-in fast PNG decode" ON)
if(STRATA_AGX_EXT AND STRATA_VISION_LIBSPNG AND TARGET strata_vit_own)
  find_path(STRATA_LIBSPNG_INCLUDE_DIR spng.h)
  find_library(STRATA_LIBSPNG_LIBRARY spng)
  if(STRATA_LIBSPNG_INCLUDE_DIR AND STRATA_LIBSPNG_LIBRARY)
    target_include_directories(strata_vit_own PRIVATE ${STRATA_LIBSPNG_INCLUDE_DIR})
    target_compile_definitions(strata_vit_own PRIVATE STRATA_HAS_LIBSPNG=1)
    target_link_libraries(strata_vit_own PRIVATE ${STRATA_LIBSPNG_LIBRARY})
    find_library(STRATA_LIBDEFLATE_LIBRARY deflate)
    if(STRATA_LIBDEFLATE_LIBRARY)
      target_link_libraries(strata_vit_own PRIVATE ${STRATA_LIBDEFLATE_LIBRARY})
    endif()
  endif()
endif()
