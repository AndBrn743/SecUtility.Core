// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Andy Brown

#include <SecUtility/Functional/Ctor.hpp>
#include <catch2/catch_test_macros.hpp>

#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

using namespace SecUtility;

namespace
{
	template <typename T, typename = void>
	constexpr bool HasCtor = false;

	template <typename T>
	constexpr bool HasCtor<T, std::void_t<decltype(Ctor<T>)>> = true;
}

TEST_CASE("Ctor is available for non-array object types")
{
	STATIC_REQUIRE(HasCtor<int>);
	STATIC_REQUIRE(HasCtor<std::vector<int>>);
	STATIC_REQUIRE_FALSE(HasCtor<int&>);
	STATIC_REQUIRE_FALSE(HasCtor<int&&>);
	STATIC_REQUIRE_FALSE(HasCtor<int[2]>);
	STATIC_REQUIRE_FALSE(HasCtor<int[]>);
	STATIC_REQUIRE_FALSE(HasCtor<void>);
	STATIC_REQUIRE_FALSE(HasCtor<int()>);
}

TEST_CASE("Ctor value-initializes objects and directly calls explicit constructors")
{
	struct Immovable
	{
		int Value;

		constexpr explicit Immovable(int value) noexcept : Value(value) {}
		Immovable(const Immovable&) = delete;
		Immovable(Immovable&&)      = delete;
	};

	STATIC_REQUIRE(Ctor<int>() == 0);
	STATIC_REQUIRE(std::is_same_v<decltype(Ctor<Immovable>(42)), Immovable>);
	STATIC_REQUIRE(noexcept(Ctor<Immovable>(42)));
	constexpr auto result = Ctor<Immovable>(42);
	STATIC_REQUIRE(result.Value == 42);
}

TEST_CASE("Ctor forwards lvalues and move-only rvalues to constructor parameters")
{
	struct Arguments
	{
		int& Reference;
		std::unique_ptr<int> Owned;

		Arguments(int& reference, std::unique_ptr<int> owned) noexcept
		    : Reference(reference), Owned(std::move(owned))
		{
		}
	};

	int value = 21;
	auto owned = std::make_unique<int>(42);
	const auto result = Ctor<Arguments>(value, std::move(owned));
	value = 23;

	CHECK(&result.Reference == &value);
	CHECK(result.Reference == 23);
	REQUIRE(result.Owned);
	CHECK(*result.Owned == 42);
	CHECK_FALSE(owned);
}

TEST_CASE("Ctor propagates constructor exceptions")
{
	struct Fails
	{
		explicit Fails(int)
		{
			throw std::runtime_error("construction failed");
		}
	};

	STATIC_REQUIRE_FALSE(noexcept(Ctor<Fails>(42)));
	CHECK_THROWS_AS(Ctor<Fails>(42), std::runtime_error);
}

TEST_CASE("Ctor selects the parenthesized constructor overload")
{
	CHECK(Ctor<std::vector<int>>(3, 9) == std::vector<int>{9, 9, 9});
}

#if __cplusplus >= 202002L
TEST_CASE("Ctor rejects invalid constructor calls in C++20")
{
	struct LvalueOnly
	{
		explicit LvalueOnly(int&) noexcept {}
	};

	using Factory = decltype(Ctor<LvalueOnly>);
	STATIC_REQUIRE(std::is_nothrow_invocable_v<Factory, int&>);
	STATIC_REQUIRE_FALSE(std::is_invocable_v<Factory>);
	STATIC_REQUIRE_FALSE(std::is_invocable_v<Factory, const int&>);
	STATIC_REQUIRE_FALSE(std::is_invocable_v<Factory, int>);
	STATIC_REQUIRE_FALSE(std::is_invocable_v<Factory, int&, int&>);
}
#endif
