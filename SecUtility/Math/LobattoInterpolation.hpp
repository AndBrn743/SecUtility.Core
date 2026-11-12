// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Andy Brown

#pragma once

#include <Eigen/Core>
#include <SecUtility/Diagnostic/Exception.hpp>
#include <SecUtility/Math/Constant.hpp>
#include <SecUtility/Math/Core.hpp>
#include <limits>
#include <type_traits>
#include <utility>

namespace SecUtility::Math
{
	namespace Detail::LobattoInterpolation
	{
		// Returns {P_degree(x), P_{degree-1}(x)} in the normalization P_k(1) = 1.
		template <typename Scalar>
		std::pair<Scalar, Scalar> EvaluateLobattoLegendrePair(const Eigen::Index degree, const Scalar x)
		{
			Scalar previous = 1;
			Scalar current = x;
			for (Eigen::Index k = 2; k <= degree; ++k)
			{
				const Scalar order = static_cast<Scalar>(k);
				const Scalar next =
				        ((Scalar{2} * order - Scalar{1}) * x * current - (order - Scalar{1}) * previous) / order;
				previous = current;
				current = next;
			}
			return {current, previous};
		}

		template <typename NodeVector>
		Eigen::Vector<typename NodeVector::Scalar, NodeVector::RowsAtCompileTime> LegendreLobattoWeightsImpl(
		        const Eigen::MatrixBase<NodeVector>& nodes)
		{
			using Scalar = typename NodeVector::Scalar;
			Eigen::Vector<Scalar, NodeVector::RowsAtCompileTime> weights(nodes.size());
			const Eigen::Index degree = nodes.size() - 1;
			// For l(x) = (x*x - 1) P'_degree(x), l'(x_i) = degree*(degree+1)*P_degree(x_i).
			// Drop the common factor: barycentric weights are proportional to 1/P_degree(x_i).
			for (Eigen::Index i = 0; i <= degree; ++i)
			{
				weights[i] = Scalar{1} / EvaluateLobattoLegendrePair(degree, nodes[i]).first;
			}
			return weights;
		}

		template <int DegreeAtCompileTime, typename SampleMatrix>
		Eigen::Vector<typename SampleMatrix::Scalar, SampleMatrix::ColsAtCompileTime> InterpolateLobattoImpl(
		        const typename SampleMatrix::Scalar x,
		        const Eigen::MatrixBase<SampleMatrix>& samples,
		        const Eigen::Vector<typename SampleMatrix::Scalar, DegreeAtCompileTime + 1>& nodes,
		        const Eigen::Vector<typename SampleMatrix::Scalar, DegreeAtCompileTime + 1>& weights)
		{
			static_assert(DegreeAtCompileTime > 0);
			static_assert(SampleMatrix::RowsAtCompileTime == Eigen::Dynamic
			                      || SampleMatrix::RowsAtCompileTime == DegreeAtCompileTime + 1,
			              "Lobatto interpolation needs DegreeAtCompileTime+1 sample rows");
			static_assert(SampleMatrix::ColsAtCompileTime == Eigen::Dynamic || SampleMatrix::ColsAtCompileTime > 0,
			              "Lobatto interpolation needs at least one sample column");
			eigen_assert(samples.rows() == DegreeAtCompileTime + 1);
			eigen_assert(samples.cols() > 0);
			using Scalar = typename SampleMatrix::Scalar;

			using ValueVector = Eigen::Vector<Scalar, SampleMatrix::ColsAtCompileTime>;
			ValueVector numerators = ValueVector::Zero(samples.cols());

			Scalar denominator = 0;
			for (int i = 0; i <= DegreeAtCompileTime; ++i)
			{
				const auto values = samples.row(i).transpose();
				if (x == nodes[i])
				{
					return values;
				}
				// Possible hardening: first scan for exact matches and the nearest-node distance d,
				// then use weights[i] * (d / (x - nodes[i])) in both accumulations below. Compute
				// the distance ratio before multiplying; scaling an overflowing reciprocal is too late.
				// The common factor cancels in the final quotient, and the ratio has magnitude <= 1.
				// This costs an extra node scan and bounds the terms, reducing reciprocal/product
				// overflow near nodes; sums of extreme sample values can still overflow.
				const Scalar weight = weights[i] / (x - nodes[i]);
				denominator += weight;
				numerators += weight * values;
			}
			return numerators / denominator;
		}
	}  // namespace Detail

	/// Returns degree+1 ascending Chebyshev-Lobatto nodes on [-1,1].
	/// degree must be positive. Endpoints and the even-degree midpoint are exact.
	template <typename Scalar>
	Eigen::VectorX<Scalar> ChebyshevLobattoNodes(const Eigen::Index degree)
	{
		eigen_assert(degree > 0);

		Eigen::VectorX<Scalar> nodes(degree + 1);
		for (Eigen::Index i = 0; i <= degree; ++i)  // upper is inclusive
		{
			if (i == 0)
			{
				nodes[i] = Scalar{-1};
			}
			else if (i == degree)
			{
				nodes[i] = Scalar{1};
			}
			else if (2 * i == degree)
			{
				nodes[i] = Scalar{0};
			}
			else
			{
				nodes[i] = -Cos(i * Constant::Pi<Scalar> / degree);
			}
		}
		return nodes;
	}

	/// Shared immutable nodes, initialized once per scalar/degree specialization.
	template <typename Scalar, int DegreeAtCompileTime>
	const Eigen::Vector<Scalar, DegreeAtCompileTime + 1>& ChebyshevLobattoNodes()
	{
		static_assert(DegreeAtCompileTime > 0);
		static const Eigen::Vector<Scalar, DegreeAtCompileTime + 1> nodes =
		        ChebyshevLobattoNodes<Scalar>(DegreeAtCompileTime);
		return nodes;
	}

	/// Barycentric interpolation weights for ChebyshevLobattoNodes<Scalar>(degree).
	/// degree must be positive. These are proportional weights, with alternating
	/// signs and half-sized endpoints, rather than numerical integration weights.
	template <typename Scalar>
	Eigen::VectorX<Scalar> ChebyshevLobattoBarycentricWeights(const Eigen::Index degree)
	{
		eigen_assert(degree > 0);
		Eigen::VectorX<Scalar> weights(degree + 1);
		for (Eigen::Index i = 0; i <= degree; ++i)
		{
			weights[i] = MinusOneToThePowerOf<Scalar>(i) * (i == 0 || i == degree ? Scalar{0.5} : Scalar{1});
		}
		return weights;
	}

	/// Shared immutable barycentric weights for the matching fixed-degree nodes.
	template <typename Scalar, int DegreeAtCompileTime>
	const Eigen::Vector<Scalar, DegreeAtCompileTime + 1>& ChebyshevLobattoBarycentricWeights()
	{
		static_assert(DegreeAtCompileTime > 0);
		static const Eigen::Vector<Scalar, DegreeAtCompileTime + 1> weights =
		        ChebyshevLobattoBarycentricWeights<Scalar>(DegreeAtCompileTime);
		return weights;
	}

	/// Returns degree+1 ascending Legendre-Gauss-Lobatto nodes on [-1,1].
	/// Scalar must be a real floating-point type and degree must be positive.
	/// Interior nodes are roots of P'_degree. Endpoints, symmetry, and the even-degree
	/// midpoint are exact. Uses O(degree^2) work for a bounded number of Newton iterations.
	/// Throws OperationFailedException if iteration fails or nodes are not distinct in Scalar.
	template <typename Scalar>
	Eigen::VectorX<Scalar> LegendreLobattoNodes(const Eigen::Index degree)
	{
		static_assert(std::is_floating_point_v<Scalar>, "Legendre-Lobatto nodes require a real floating-point scalar");
		eigen_assert(degree > 0);
		Eigen::VectorX<Scalar> nodes(degree + 1);
		nodes[0] = Scalar{-1};
		nodes[degree] = Scalar{1};
		if (degree % 2 == 0)
		{
			nodes[degree / 2] = Scalar{0};
		}
		const Scalar tolerance = Scalar{4} * std::numeric_limits<Scalar>::epsilon();
		const Scalar order = static_cast<Scalar>(degree);
		// Solve only the negative roots, then reflect to preserve exact symmetry.
		for (Eigen::Index i = 1; i <= (degree - 1) / 2; ++i)
		{
			Scalar x = -Cos(static_cast<Scalar>(i) * Constant::Pi<Scalar> / order);
			bool converged = false;
			for (int iteration = 0; iteration < 64; ++iteration)
			{
				const auto [pn, previous] = Detail::LobattoInterpolation::EvaluateLobattoLegendrePair(degree, x);
				// Newton on F(x) = x*P_n(x) - P_{n-1}(x), with F'(x) = (n+1)*P_n(x).
				const Scalar next = x - (x * pn - previous) / ((order + Scalar{1}) * pn);
				converged = Abs(next - x) <= tolerance;
				x = next;
				if (converged)
				{
					break;
				}
			}
			if (!converged || !(x > nodes[i - 1] && x < Scalar{0}))
			{
				throw OperationFailedException{"Legendre-Lobatto node iteration failed or produced indistinct nodes"};
			}
			nodes[i] = x;
			nodes[degree - i] = -x;
		}
		return nodes;
	}

	/// Shared immutable Legendre-Gauss-Lobatto nodes, initialized once per specialization.
	template <typename Scalar, int DegreeAtCompileTime>
	const Eigen::Vector<Scalar, DegreeAtCompileTime + 1>& LegendreLobattoNodes()
	{
		static_assert(DegreeAtCompileTime > 0);
		static const Eigen::Vector<Scalar, DegreeAtCompileTime + 1> nodes =
		        LegendreLobattoNodes<Scalar>(DegreeAtCompileTime);
		return nodes;
	}

	/// Proportional barycentric weights 1/P_degree(x_i) for LegendreLobattoNodes<Scalar>(degree).
	/// These are interpolation weights, not numerical integration weights. Node generation
	/// has the same scalar/degree requirements and failure behavior as LegendreLobattoNodes.
	template <typename Scalar>
	Eigen::VectorX<Scalar> LegendreLobattoBarycentricWeights(const Eigen::Index degree)
	{
		const auto nodes = LegendreLobattoNodes<Scalar>(degree);
		return Detail::LobattoInterpolation::LegendreLobattoWeightsImpl(nodes);
	}

	/// Shared immutable barycentric weights; reuses the matching cached Legendre nodes.
	template <typename Scalar, int DegreeAtCompileTime>
	const Eigen::Vector<Scalar, DegreeAtCompileTime + 1>& LegendreLobattoBarycentricWeights()
	{
		static_assert(DegreeAtCompileTime > 0);
		static const Eigen::Vector<Scalar, DegreeAtCompileTime + 1> weights =
		        Detail::LobattoInterpolation::LegendreLobattoWeightsImpl(
		                LegendreLobattoNodes<Scalar, DegreeAtCompileTime>());
		return weights;
	}

	/// Interpolates the columns of a (DegreeAtCompileTime+1)-row sample matrix.
	/// x must be finite; the interpolation interval is [-1,1]. Outside that interval
	/// the same polynomial is extrapolated, without an accuracy guarantee.
	/// Row i contains the values at ChebyshevLobattoNodes<Scalar, DegreeAtCompileTime>()[i].
	/// Storage order, strides, and matrix expressions are handled by Eigen.
	/// Nodes and corresponding weights are shared internally. The caller owns
	/// interval mapping. At least one sample column is required. The result is an
	/// owning column vector whose compile-time size follows the sample column count.
	/// Exact node matches return the corresponding sample row directly. Scalar is
	/// taken from SampleMatrix; the coordinate is converted to that type.
	/// Arithmetic is unscaled: finite inputs and a finite mathematical result do not
	/// guarantee finite intermediate reciprocals, products, or sums, especially near nodes.
	template <int DegreeAtCompileTime, typename SampleMatrix>
	Eigen::Vector<typename SampleMatrix::Scalar, SampleMatrix::ColsAtCompileTime> InterpolateChebyshevLobatto(
	        const typename SampleMatrix::Scalar x, const Eigen::MatrixBase<SampleMatrix>& samples)
	{
		using Scalar = typename SampleMatrix::Scalar;
		return Detail::LobattoInterpolation::InterpolateLobattoImpl<DegreeAtCompileTime>(
		        x,
		        samples,
		        ChebyshevLobattoNodes<Scalar, DegreeAtCompileTime>(),
		        ChebyshevLobattoBarycentricWeights<Scalar, DegreeAtCompileTime>());
	}

	/// Interpolates sample columns at Legendre-Gauss-Lobatto nodes.
	/// Row i contains the values at LegendreLobattoNodes<Scalar, DegreeAtCompileTime>()[i].
	/// Shape, ownership, coordinate, and unscaled-arithmetic contracts match InterpolateChebyshevLobatto.
	/// Scalar must be a real floating-point type. First use can throw OperationFailedException
	/// if the shared Legendre nodes cannot be generated.
	template <int DegreeAtCompileTime, typename SampleMatrix>
	Eigen::Vector<typename SampleMatrix::Scalar, SampleMatrix::ColsAtCompileTime> InterpolateLegendreLobatto(
	        const typename SampleMatrix::Scalar x, const Eigen::MatrixBase<SampleMatrix>& samples)
	{
		using Scalar = typename SampleMatrix::Scalar;
		return Detail::LobattoInterpolation::InterpolateLobattoImpl<DegreeAtCompileTime>(
		        x,
		        samples,
		        LegendreLobattoNodes<Scalar, DegreeAtCompileTime>(),
		        LegendreLobattoBarycentricWeights<Scalar, DegreeAtCompileTime>());
	}
}  // namespace SecUtility::Math
