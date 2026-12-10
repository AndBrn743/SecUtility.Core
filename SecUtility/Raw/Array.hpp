// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Andy Brown

#pragma once

#include <cstddef>


namespace SecUtility
{
	template <typename T>
	using RawUnboundedArray = T[];

	template <typename T, std::size_t S>
	using RawBoundedArray = T[S];

	template <typename T, std::size_t...>
	struct raw_multi_dimension_array;

	template <typename T, std::size_t N0>
	struct raw_multi_dimension_array<T, N0>
	{
		using type = T[N0];
	};

	template <typename T, std::size_t N0, std::size_t... Ns>
	struct raw_multi_dimension_array<T, N0, Ns...>
	{
		using type = typename raw_multi_dimension_array<T, Ns...>::type[N0];
	};

	template <typename T, std::size_t... Ns>
	using RawMultiDimensionArray = typename raw_multi_dimension_array<T, Ns...>::type;
}
