// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Andy Brown

#pragma once

#if defined(_MSC_VER)
#define SECGTO_NO_INLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define SECGTO_NO_INLINE __attribute__((noinline))
#else
#define SECGTO_NO_INLINE
#endif
