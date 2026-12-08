//
// Created by Andy on 12/8/2026.
//

#include <catch2/catch_test_macros.hpp>
#include <SecUtility/Functional/PartialApplication.hpp>
#include <SecUtility/Functional/Ctor.hpp>

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

using namespace SecUtility;

TEST_CASE("BindFront and BindBack support constant evaluation")
{
	constexpr auto subtract = [](int a, int b) noexcept
	{
		return a - b;
	};

	constexpr auto front = BindFront<subtract>(10);
	constexpr auto back  = BindBack<subtract>(10);

	STATIC_REQUIRE(front(3) == 7);
	STATIC_REQUIRE(back(3) == -7);

	STATIC_REQUIRE(noexcept(front(3)));
	STATIC_REQUIRE(noexcept(back(3)));
}

TEST_CASE("BindFront and BindBack invoke a stateful callable template argument")
{
	struct ScaleDifference
	{
		int Factor;

		constexpr int operator()(int a, int b) const& noexcept
		{
			return Factor * (a - b);
		}

		int operator()(int, int) const&& = delete;
	};

	STATIC_REQUIRE(BindFront<ScaleDifference{3}>(10)(4) == 18);
	STATIC_REQUIRE(BindBack<ScaleDifference{3}>(10)(4) == -18);
}

TEST_CASE("BindFront and BindBack forward all bound argument cvref categories")
{
	constexpr auto identify = [](auto&& arg)
	{
		return std::type_identity<decltype(arg)>{};
	};

	auto front = BindFront<identify>(42);
	auto back  = BindBack<identify>(42);
	STATIC_REQUIRE(std::is_same_v<decltype(front())::type, int&>);
	STATIC_REQUIRE(std::is_same_v<decltype(std::as_const(front)())::type, const int&>);
	STATIC_REQUIRE(std::is_same_v<decltype(std::move(front)())::type, int&&>);
	STATIC_REQUIRE(std::is_same_v<decltype(std::move(std::as_const(front))())::type, const int&&>);
	STATIC_REQUIRE(std::is_same_v<decltype(back())::type, int&>);
	STATIC_REQUIRE(std::is_same_v<decltype(std::as_const(back)())::type, const int&>);
	STATIC_REQUIRE(std::is_same_v<decltype(std::move(back)())::type, int&&>);
	STATIC_REQUIRE(std::is_same_v<decltype(std::move(std::as_const(back))())::type, const int&&>);
}

TEST_CASE("BindFront and BindBack reject calls with an incompatible wrapper cvref category")
{
	struct ConstLvalueOnly
	{
		int operator()(const int& value) const noexcept { return value; }
		int operator()(int&) const        = delete;
		int operator()(int&&) const       = delete;
		int operator()(const int&&) const = delete;
	};

	using Front = decltype(BindFront<ConstLvalueOnly{}>(42));
	using Back  = decltype(BindBack<ConstLvalueOnly{}>(42));

	STATIC_REQUIRE_FALSE(std::is_invocable_v<Front&>);
	STATIC_REQUIRE(std::is_nothrow_invocable_v<const Front&>);
	STATIC_REQUIRE_FALSE(std::is_invocable_v<Front&&>);
	STATIC_REQUIRE_FALSE(std::is_invocable_v<const Front&&>);
	STATIC_REQUIRE_FALSE(std::is_invocable_v<Back&>);
	STATIC_REQUIRE(std::is_nothrow_invocable_v<const Back&>);
	STATIC_REQUIRE_FALSE(std::is_invocable_v<Back&&>);
	STATIC_REQUIRE_FALSE(std::is_invocable_v<const Back&&>);
}

TEST_CASE("BindFront and BindBack preserve the order within each argument group")
{
	constexpr auto digits = [](int a, int b, int c, int d)
	{
		return 1000 * a + 100 * b + 10 * c + d;
	};

	STATIC_REQUIRE(BindFront<digits>(1, 2)(3, 4) == 1234);
	STATIC_REQUIRE(BindBack<digits>(1, 2)(3, 4) == 3412);
}

TEST_CASE("BindFront and BindBack forward call arguments with no bound arguments")
{
	constexpr auto assign = [](std::unique_ptr<int> value, int& destination) noexcept
	{
		destination = *value;
	};

	const auto front = BindFront<assign>();
	const auto back  = BindBack<assign>();
	STATIC_REQUIRE_FALSE(std::is_invocable_v<decltype(front), std::unique_ptr<int>&, int&>);
	STATIC_REQUIRE_FALSE(std::is_invocable_v<decltype(back), std::unique_ptr<int>, int>);
	STATIC_REQUIRE_FALSE(std::is_invocable_v<decltype(back), std::unique_ptr<int>>);
	STATIC_REQUIRE(std::is_same_v<std::invoke_result_t<decltype(front), std::unique_ptr<int>, int&>, void>);

	int destination = 0;
	front(std::make_unique<int>(17), destination);
	CHECK(destination == 17);
	back(std::make_unique<int>(29), destination);
	CHECK(destination == 29);
}

TEST_CASE("BindFront and BindBack support consuming move-only bound arguments")
{
	constexpr auto subtract = [](std::unique_ptr<int> lhs, std::unique_ptr<int> rhs) noexcept
	{
		return *lhs - *rhs;
	};

	auto front = BindFront<subtract>(std::make_unique<int>(42));
	auto back  = BindBack<subtract>(std::make_unique<int>(42));
	using Argument = std::unique_ptr<int>;
	STATIC_REQUIRE_FALSE(std::is_invocable_v<decltype(front)&, Argument>);
	STATIC_REQUIRE_FALSE(std::is_invocable_v<const decltype(front)&, Argument>);
	STATIC_REQUIRE_FALSE(std::is_invocable_v<const decltype(front)&&, Argument>);
	STATIC_REQUIRE(std::is_nothrow_invocable_v<decltype(front)&&, Argument>);
	STATIC_REQUIRE_FALSE(std::is_invocable_v<decltype(back)&, Argument>);
	STATIC_REQUIRE_FALSE(std::is_invocable_v<const decltype(back)&, Argument>);
	STATIC_REQUIRE_FALSE(std::is_invocable_v<const decltype(back)&&, Argument>);
	STATIC_REQUIRE(std::is_nothrow_invocable_v<decltype(back)&&, Argument>);

	CHECK(std::move(front)(std::make_unique<int>(12)) == 30);
	CHECK(std::move(back)(std::make_unique<int>(12)) == -30);
}

TEST_CASE("BindFront and BindBack invoke member pointers and preserve reference results")
{
	struct Counter
	{
		int Value;

		void Add(int amount) noexcept
		{
			Value += amount;
		}
	};

	Counter counter{10};
	auto front = BindFront<&Counter::Value>(counter);
	auto back  = BindBack<&Counter::Value>(std::ref(counter));
	STATIC_REQUIRE(std::is_same_v<decltype(front()), int&>);
	STATIC_REQUIRE(std::is_same_v<decltype(std::as_const(front)()), const int&>);
	STATIC_REQUIRE(std::is_same_v<decltype(std::as_const(back)()), int&>);

	front() = 20;
	CHECK(counter.Value == 10);
	CHECK(front() == 20);

	std::as_const(back)() = 30;
	BindBack<&Counter::Add>(5)(&counter);
	CHECK(counter.Value == 35);
	CHECK(front() == 20);
}

TEST_CASE("BindFront and BindBack distinguish storage and invocation exception specifications")
{
	constexpr auto length = [](const std::string& value) noexcept
	{
		return value.size();
	};
	constexpr auto fail = [](int)
	{
		throw std::runtime_error("call failed");
	};

	std::string value = "text";
	STATIC_REQUIRE_FALSE(noexcept(BindFront<length>(value)));
	STATIC_REQUIRE_FALSE(noexcept(BindBack<length>(value)));
	STATIC_REQUIRE(noexcept(BindFront<length>(std::move(value))));
	STATIC_REQUIRE(noexcept(BindBack<length>(std::move(value))));

	const auto front = BindFront<length>(value);
	const auto back  = BindBack<length>(value);
	STATIC_REQUIRE(noexcept(front()));
	STATIC_REQUIRE(noexcept(back()));
	CHECK(front() == 4);
	CHECK(back() == 4);

	STATIC_REQUIRE_FALSE(noexcept(BindFront<fail>(1)()));
	STATIC_REQUIRE_FALSE(noexcept(BindBack<fail>(1)()));
	CHECK_THROWS_AS(BindFront<fail>(1)(), std::runtime_error);
	CHECK_THROWS_AS(BindBack<fail>(1)(), std::runtime_error);
}

TEST_CASE("BindFront and BindBack can be used with Ctor")
{
	struct Foo
	{
		int I;
		double D;
		bool operator==(const Foo&) const = default;
	};

	{	auto factory = BindFront<Ctor<Foo>>(42);
		auto foo = factory(3.14);
		CHECK(foo == Foo{42, 3.14});
	}
	{	auto factory = BindBack<Ctor<Foo>>(4.2);
		auto foo = factory(314);
		CHECK(foo == Foo{314, 4.2});
	}
}
