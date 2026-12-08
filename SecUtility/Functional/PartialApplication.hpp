// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Andy Brown

#pragma once

#if __cplusplus >= 202002L

#include <functional>
#include <tuple>
#include <type_traits>
#include <utility>


namespace SecUtility
{
	namespace Detail::PartialApplication
	{
		template <auto Callable, typename... Args>
		consteval void CheckMandates()
		{
			using F = decltype(Callable);
			if constexpr (std::is_pointer_v<F> || std::is_member_pointer_v<F>)
				static_assert(Callable != nullptr, "The bind target must not be a null pointer");

			static_assert((std::is_constructible_v<std::decay_t<Args>, Args> && ...),
			              "Each bound argument must be constructible from its input");
			static_assert((std::is_move_constructible_v<std::decay_t<Args>> && ...),
			              "Each bound argument must be move-constructible");
		}

		template <bool IsBindToFront, auto Callable, typename... BoundArgs>
		struct BindAdaptor
		{
			[[no_unique_address]] std::tuple<BoundArgs...> _bound;

		private:
			template <typename Tuple, std::size_t... I, typename... Args>
			static constexpr decltype(auto) Invoke(Tuple&& tuple, std::index_sequence<I...>, Args&&... args) noexcept(
			        std::is_nothrow_invocable_v<decltype((Callable)),
					                            decltype(std::get<I>(std::declval<Tuple>()))...,
					                            Args&&...>)
			    requires(IsBindToFront
			             && std::is_invocable_v<decltype((Callable)),
			                                    decltype(std::get<I>(std::declval<Tuple>()))...,
			                                    Args&&...>)
			{
				return std::invoke(Callable, std::get<I>(std::forward<Tuple>(tuple))..., std::forward<Args>(args)...);
			}

			template <typename Tuple, std::size_t... I, typename... Args>
			static constexpr decltype(auto) Invoke(Tuple&& tuple, std::index_sequence<I...>, Args&&... args) noexcept(
			        std::is_nothrow_invocable_v<decltype((Callable)),
					                            Args&&...,
					                            decltype(std::get<I>(std::declval<Tuple>()))...>)
			    requires(!IsBindToFront
			             && std::is_invocable_v<decltype((Callable)),
			                                    Args&&...,
			                                    decltype(std::get<I>(std::declval<Tuple>()))...>)
			{
				return std::invoke(Callable, std::forward<Args>(args)..., std::get<I>(std::forward<Tuple>(tuple))...);
			}

			using Indices = std::index_sequence_for<BoundArgs...>;

		public:
			template <typename... Args>
			constexpr decltype(auto) operator()(Args&&... args) & noexcept(
			        noexcept(Invoke(_bound, Indices{}, std::forward<Args>(args)...)))
			    requires requires { Invoke(_bound, Indices{}, std::forward<Args>(args)...); }
			{
				return Invoke(_bound, Indices{}, std::forward<Args>(args)...);
			}

			template <typename... Args>
			constexpr decltype(auto) operator()(Args&&... args) const& noexcept(
			        noexcept(Invoke(_bound, Indices{}, std::forward<Args>(args)...)))
			    requires requires { Invoke(_bound, Indices{}, std::forward<Args>(args)...); }
			{
				return Invoke(_bound, Indices{}, std::forward<Args>(args)...);
			}

			template <typename... Args>
			constexpr decltype(auto) operator()(Args&&... args) && noexcept(
			        noexcept(Invoke(std::move(_bound), Indices{}, std::forward<Args>(args)...)))
			    requires requires { Invoke(std::move(_bound), Indices{}, std::forward<Args>(args)...); }
			{
				return Invoke(std::move(_bound), Indices{}, std::forward<Args>(args)...);
			}

			template <typename... Args>
			constexpr decltype(auto) operator()(Args&&... args) const&& noexcept(
			        noexcept(Invoke(std::move(_bound), Indices{}, std::forward<Args>(args)...)))
			    requires requires { Invoke(std::move(_bound), Indices{}, std::forward<Args>(args)...); }
			{
				return Invoke(std::move(_bound), Indices{}, std::forward<Args>(args)...);
			}

			// Keep each cv/ref category in overload resolution when its invocation is ill-formed.
			template <typename... Args>
			constexpr decltype(auto) operator()(Args&&...) & = delete;

			template <typename... Args>
			constexpr decltype(auto) operator()(Args&&...) const& = delete;

			template <typename... Args>
			constexpr decltype(auto) operator()(Args&&...) && = delete;

			template <typename... Args>
			constexpr decltype(auto) operator()(Args&&...) const&& = delete;
		};
	}


	// implements the intended behavior of P2714R1, including the wrapper type distinction clarified by LWG 4533
	template <auto Callable, typename... Args>
	constexpr auto BindFront(Args&&... args) noexcept(
	        std::is_nothrow_constructible_v<std::tuple<std::decay_t<Args>...>, Args&&...>)
	{
		Detail::PartialApplication::CheckMandates<Callable, Args...>();
		return Detail::PartialApplication::BindAdaptor<true, Callable, std::decay_t<Args>...>{
		        std::tuple<std::decay_t<Args>...>(std::forward<Args>(args)...)};
	}

	// implements the intended behavior of P2714R1, including the wrapper type distinction clarified by LWG 4533
	template <auto Callable, typename... Args>
	constexpr auto BindBack(Args&&... args) noexcept(
	        std::is_nothrow_constructible_v<std::tuple<std::decay_t<Args>...>, Args&&...>)
	{
		Detail::PartialApplication::CheckMandates<Callable, Args...>();
		return Detail::PartialApplication::BindAdaptor<false, Callable, std::decay_t<Args>...>{
		        std::tuple<std::decay_t<Args>...>(std::forward<Args>(args)...)};
	}
}
#else
#warning "SecUtility::BindFront and SecUtility::BindBack requires C++20 and up"
#endif
