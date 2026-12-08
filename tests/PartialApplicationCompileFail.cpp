// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Andy Brown

#include <SecUtility/Functional/PartialApplication.hpp>

#include <memory>

#if defined(BIND_NullFunction)
auto bound = SecUtility::BIND_FACTORY<static_cast<void (*)()>(nullptr)>();
#elif defined(BIND_NullMemberFunction)
struct Object {};
auto bound = SecUtility::BIND_FACTORY<static_cast<void (Object::*)()>(nullptr)>();
#elif defined(BIND_NullMemberObject)
struct Object {};
auto bound = SecUtility::BIND_FACTORY<static_cast<int Object::*>(nullptr)>();
#elif defined(BIND_Nonconstructible)
std::unique_ptr<int> argument;
auto bound = SecUtility::BIND_FACTORY<[](const std::unique_ptr<int>&) {}>(argument);
#elif defined(BIND_Nonmovable)
struct CopyOnly
{
	CopyOnly() = default;
	CopyOnly(const CopyOnly&) = default;
	CopyOnly(CopyOnly&&) = delete;
};

CopyOnly argument;
auto bound = SecUtility::BIND_FACTORY<[](const CopyOnly&) {}>(argument);
#else
#error "A bind compile-failure case must be selected"
#endif
