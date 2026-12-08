//
// Created by Andy on 12/4/2026.
//


#include <SecUtility/Functional/SwapArgs.hpp>
#include <catch2/catch_test_macros.hpp>
#include <functional>
#include <memory>
#include <type_traits>
#include <utility>

namespace
{
	struct CopyMoveCallable
	{
		int* copies;
		int* moves;

		CopyMoveCallable(int& copies, int& moves) noexcept : copies(&copies), moves(&moves)
		{
		}

		CopyMoveCallable(const CopyMoveCallable& other) noexcept : copies(other.copies), moves(other.moves)
		{
			++*copies;
		}

		CopyMoveCallable(CopyMoveCallable&& other) noexcept : copies(other.copies), moves(other.moves)
		{
			++*moves;
		}

		int operator()(int a, int b) const noexcept
		{
			return a - b;
		}
	};

	struct MoveOnlyCallable
	{
		std::unique_ptr<int> state;

		explicit MoveOnlyCallable(int value) : state(std::make_unique<int>(value))
		{
		}

		MoveOnlyCallable(const MoveOnlyCallable&) = delete;
		MoveOnlyCallable& operator=(const MoveOnlyCallable&) = delete;

		MoveOnlyCallable(MoveOnlyCallable&&) noexcept = default;
		MoveOnlyCallable& operator=(MoveOnlyCallable&&) noexcept = default;

		int operator()(int a, int b) const noexcept
		{
			return *state + a - b;
		}
	};

	struct ForwardingCallable
	{
		int operator()(int& a, int&& b) const noexcept
		{
			a += b;
			return a;
		}
	};

	struct NoThrowCallable
	{
		int operator()(int a, int b) const noexcept
		{
			return a + b;
		}
	};

	struct ThrowingCallable
	{
		int operator()(int a, int b) const
		{
			return a + b;
		}
	};

	struct ThrowingMoveCallable
	{
		ThrowingMoveCallable() = default;

		ThrowingMoveCallable(ThrowingMoveCallable&&) noexcept(false)
		{
		}

		int operator()(int a, int b) const noexcept
		{
			return a + b;
		}
	};


	struct Accumulator
	{
		int value;

		int Add(int x) const noexcept
		{
			return value + x;
		}
	};
}  // namespace


using SecUtility::SwapArgs;

TEST_CASE("SwapArgs swaps binary callable arguments")
{
	const auto subtract = [](int a, int b) { return a - b; };

	const auto swapped = SwapArgs(subtract);

	REQUIRE(swapped(10, 3) == -7);
	REQUIRE(swapped(3, 10) == 7);
	// REQUIRE(SwapArgs(subtract)(10, 3) == -7);
	// REQUIRE(SwapArgs(subtract)(3, 10) == 7);
}


TEST_CASE("SwapArgs preserves argument value categories")
{
	int value = 10;

	const auto swapped = SwapArgs(ForwardingCallable{});

	// Original argument order:
	// arg0 = rvalue, arg1 = lvalue
	//
	// Underlying callable receives:
	// (arg1 as int&, arg0 as int&&)

	REQUIRE(swapped(5, value) == 15);
	REQUIRE(value == 15);
}


TEST_CASE("SwapArgs copies an lvalue callable")
{
	int copies = 0;
	int moves = 0;

	CopyMoveCallable callable{copies, moves};

	auto swapped = SwapArgs(callable);

	REQUIRE(copies == 1);
	REQUIRE(moves == 0);

	REQUIRE(swapped(10, 3) == -7);
}

TEST_CASE("SwapArgs moves an rvalue callable")
{
	int copies = 0;
	int moves = 0;

	auto swapped = SwapArgs(CopyMoveCallable{copies, moves});

	REQUIRE(copies == 0);
	REQUIRE(moves == 1);

	REQUIRE(swapped(10, 3) == -7);
}

TEST_CASE("SwapArgs supports move-only callables")
{
	auto swapped = SwapArgs(MoveOnlyCallable{42});

	REQUIRE(swapped(10, 3) == 35);
}


TEST_CASE("SwapArgs preserves mutable callable state")
{
	auto counter = [count = 0](int a, int b) mutable { ++count; return count + a - b; };

	auto swapped = SwapArgs(std::move(counter));

	REQUIRE(swapped(10, 3) == -6);
	REQUIRE(swapped(10, 3) == -5);
	REQUIRE(swapped(10, 3) == -4);
}

TEST_CASE("SwapArgs supports reference-wrapped callables")
{
	int count = 0;

	auto callable = [&count](int a, int b)
	{
		++count;
		return a - b;
	};

	auto swapped = SwapArgs(std::ref(callable));

	REQUIRE(swapped(10, 3) == -7);
	REQUIRE(count == 1);
}


TEST_CASE("SwapArgs propagates noexcept correctly")
{
	constexpr auto no_throw = SwapArgs(NoThrowCallable{});
	constexpr auto may_throw = SwapArgs(ThrowingCallable{});

	// Construction
	STATIC_REQUIRE(noexcept(SwapArgs(NoThrowCallable{})));
	STATIC_REQUIRE(!noexcept(SwapArgs(ThrowingMoveCallable{})));

	// Invocation
	STATIC_REQUIRE(noexcept(no_throw(1, 2)));
	STATIC_REQUIRE(!noexcept(may_throw(1, 2)));
}


TEST_CASE("SwapArgs supports constant evaluation")
{
	constexpr auto swapped = SwapArgs([](int a, int b) constexpr noexcept { return a - b; });

	STATIC_REQUIRE(swapped(10, 3) == -7);
	STATIC_REQUIRE(swapped(3, 10) == 7);
	STATIC_REQUIRE(noexcept(swapped(10, 3)));
}

TEST_CASE("SwapArgs supports INVOKE-compatible callables")
{
	Accumulator accumulator{42};

	auto swapped = SwapArgs(&Accumulator::Add);

	// INVOKE(member-function-pointer, object, argument)
	REQUIRE(swapped(8, &accumulator) == 50);
}

TEST_CASE("SwapArgs copies an lvalue callable exactly once")
{
	int copies = 0;
	int moves = 0;

	CopyMoveCallable callable{copies, moves};

	auto swapped = SwapArgs(callable);

	REQUIRE(copies == 1);
	REQUIRE(moves == 0);
}

TEST_CASE("SwapArgs supports const invocation")
{
	const auto swapped = SwapArgs(NoThrowCallable{});

	REQUIRE(swapped(10, 3) == 13);
	STATIC_REQUIRE(noexcept(swapped(10, 3)));
}

TEST_CASE("SwapArgs supports mutable-only callables")
{
	auto callable = [count = 0](int a, int b) mutable { return ++count + a - b; };

	auto swapped = SwapArgs(std::move(callable));

	REQUIRE(swapped(10, 3) == -6);
	REQUIRE(swapped(10, 3) == -5);
}
