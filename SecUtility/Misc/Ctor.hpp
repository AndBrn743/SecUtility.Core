// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Andy Brown

#pragma once

#include <type_traits>
#include <utility>


namespace SecUtility
{
	// clang-format off
#if __cplusplus >= 202002L
	template <typename T>
	    requires (std::is_object_v<T> && !std::is_array_v<T>)
#else
	template <typename T, std::enable_if_t<std::is_object_v<T> && !std::is_array_v<T>, int> = 0>
#endif
	inline constexpr auto Ctor = [](auto&&... args) noexcept(std::is_nothrow_constructible_v<T, decltype(args)...>)
#if __cplusplus >= 202002L
	    requires std::is_constructible_v<T, decltype(args)...>
#endif
	{ return T(std::forward<decltype(args)>(args)...); };
	// clang-format on
}
