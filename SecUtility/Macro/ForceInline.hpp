// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Andy Brown

#pragma once

#if defined(_MSC_VER)
#define SEC_FORCE_INLINE __forceinline
#else
#define SEC_FORCE_INLINE __attribute__((always_inline)) inline
#endif

// For annotate a lambda's call operator, without flattening calls made by its body.
#if defined(__GNUC__) || defined(__clang__)
#define SECGTO_FORCE_INLINE_LAMBDA __attribute__((always_inline))
#else
#define SECGTO_FORCE_INLINE_LAMBDA
#endif
