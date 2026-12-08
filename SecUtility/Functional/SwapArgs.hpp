// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Andy Brown

#pragma once

#if __cplusplus >= 202002L

#include <SecUtility/Macro/ForceInline.hpp>
#include <functional>

namespace SecUtility
{
	namespace Detail::SwapArgs
	{
		template <typename BinaryCallable>
		struct SwapArgsAdaptor
		{
			/// `_callable` is part of implementation detail. do not refer it outside the class definition
			[[no_unique_address]] BinaryCallable _callable;

			template <typename Arg0, typename Arg1>
			    requires std::invocable<BinaryCallable&, Arg1&&, Arg0&&>
			SEC_FORCE_INLINE constexpr decltype(auto) operator()(Arg0&& arg0, Arg1&& arg1) noexcept(
			        noexcept(std::invoke(_callable, std::forward<Arg1>(arg1), std::forward<Arg0>(arg0))))
			{
				return std::invoke(_callable, std::forward<Arg1>(arg1), std::forward<Arg0>(arg0));
			}

			template <typename Arg0, typename Arg1>
			    requires std::invocable<const BinaryCallable&, Arg1&&, Arg0&&>
			SEC_FORCE_INLINE constexpr decltype(auto) operator()(Arg0&& arg0, Arg1&& arg1) const
			        noexcept(noexcept(std::invoke(_callable, std::forward<Arg1>(arg1), std::forward<Arg0>(arg0))))
			{
				return std::invoke(_callable, std::forward<Arg1>(arg1), std::forward<Arg0>(arg0));
			}
		};
	}

	template <typename BinaryCallable>
	SEC_FORCE_INLINE constexpr auto SwapArgs(BinaryCallable&& callable) noexcept(
	        std::is_nothrow_constructible_v<std::decay_t<BinaryCallable>, BinaryCallable&&>)
	{
		return Detail::SwapArgs::SwapArgsAdaptor<std::decay_t<BinaryCallable>>{std::forward<BinaryCallable>(callable)};
	}
}

#else
#warning "SecUtility::SwapArgs is only available for C++20 and up"
#endif
