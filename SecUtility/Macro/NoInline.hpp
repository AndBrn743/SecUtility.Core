// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Andy Brown

#pragma once

#if defined(_MSC_VER)
#define SEC_NO_INLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define SEC_NO_INLINE __attribute__((noinline))
#else
#define SEC_NO_INLINE
#endif
