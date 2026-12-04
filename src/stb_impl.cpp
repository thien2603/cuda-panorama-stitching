/**
 * @file stb_impl.cpp
 * @brief Compilation unit for stb_image and stb_image_write.
 *
 * Authors: Group 12 — Tran Danh Thien (23127120), Thieu Quang Vinh (23127143)
 * External source: Sean Barrett's stb public-domain single-file libraries
 *   - stb_image.h (https://github.com/nothings/stb)
 *   - stb_image_write.h (https://github.com/nothings/stb)
 */

#ifdef _WIN32
#define STBI_WINDOWS_UTF8
#define STBIW_WINDOWS_UTF8
#endif

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

