# Lobatto interpolation

Add `LobattoInterpolation.hpp` in `SecUtility::Math`.
Provides quadrature-independent interpolation on Chebyshev-Lobatto and
Legendre-Gauss-Lobatto grids. The Chebyshev primitive was originally validated
locally in SecGto. Adaptive partitioning and quadrature-family policies are outside
this interface.

## Interface

```cpp
template <typename Scalar>
Eigen::VectorX<Scalar> ChebyshevLobattoNodes(Eigen::Index degree);

template <typename Scalar, int DegreeAtCompileTime>
const Eigen::Vector<Scalar, DegreeAtCompileTime + 1>& ChebyshevLobattoNodes();

template <typename Scalar>
Eigen::VectorX<Scalar> ChebyshevLobattoBarycentricWeights(Eigen::Index degree);

template <typename Scalar, int DegreeAtCompileTime>
const Eigen::Vector<Scalar, DegreeAtCompileTime + 1>&
ChebyshevLobattoBarycentricWeights();

template <int DegreeAtCompileTime, typename SampleMatrix>
Eigen::Vector<typename SampleMatrix::Scalar, SampleMatrix::ColsAtCompileTime>
InterpolateChebyshevLobatto(
    typename SampleMatrix::Scalar x,
    const Eigen::MatrixBase<SampleMatrix>& samples);

template <typename Scalar>
Eigen::VectorX<Scalar> LegendreLobattoNodes(Eigen::Index degree);

template <typename Scalar, int DegreeAtCompileTime>
const Eigen::Vector<Scalar, DegreeAtCompileTime + 1>& LegendreLobattoNodes();

template <typename Scalar>
Eigen::VectorX<Scalar> LegendreLobattoBarycentricWeights(Eigen::Index degree);

template <typename Scalar, int DegreeAtCompileTime>
const Eigen::Vector<Scalar, DegreeAtCompileTime + 1>&
LegendreLobattoBarycentricWeights();

template <int DegreeAtCompileTime, typename SampleMatrix>
Eigen::Vector<typename SampleMatrix::Scalar, SampleMatrix::ColsAtCompileTime>
InterpolateLegendreLobatto(
    typename SampleMatrix::Scalar x,
    const Eigen::MatrixBase<SampleMatrix>& samples);
```

Degree must be positive. The runtime generators return owning vectors; fixed-degree
accessors share immutable, function-local static vectors per scalar/degree
specialization. Nodes and barycentric weights are defined together and selected
internally by interpolation, preventing an arbitrary grid from being paired with
incompatible closed-form weights. No nodes or weights are stored per table object.

Nodes ascend from -1 to 1, with exact endpoints and an exact zero midpoint for even
degrees. Chebyshev nodes use the cosine formula; their alternating barycentric
weights have half-sized endpoints.

Legendre nodes use the endpoints and interior roots of the derivative of the
degree-n Legendre polynomial P_n, normalized by P_n(1)=1. Their proportional
barycentric weights are 1/P_n(x_i). Both families return interpolation weights,
not quadrature integration weights. Their public interpolators pair the matching
nodes and weights and share an internal barycentric evaluation loop. The relation
between Lobatto nodes and barycentric weights is discussed by
[Wang, Huybrechs, and Vandewalle](https://arxiv.org/abs/1202.0154).

Legendre node generation supports real floating-point scalars (`float`, `double`,
and `long double`). It starts from Chebyshev estimates, uses the three-term
Legendre recurrence and at most 64 Newton iterations per negative interior root,
then reflects those roots to enforce exact symmetry. Each iteration updates
`x -= (x*P_n(x) - P_{n-1}(x)) / ((n+1)*P_n(x))`, stopping when the absolute
update is at most four scalar epsilons. Initialization costs O(n^2) work for the
bounded iteration count and O(n) storage. It targets modest degrees and throws
`OperationFailedException` if iteration fails or produces non-distinct or
out-of-order nodes. Fixed-degree weights reuse the cached nodes; the runtime
weight generator computes its nodes internally.

## Matrix and coordinate contracts

The sample matrix has degree+1 rows and at least one column. Row i stores all
sample values at node i; each column is interpolated independently. Fixed-size
shape violations are diagnosed with static assertions, while dynamic dimensions
are checked with Eigen assertions. Assertions follow the usual Eigen build policy.
Samples must use the nodes from the family selected by the interpolation function;
Chebyshev and Legendre tables cannot be interchanged.

Row-major and column-major matrices, blocks, strided maps, and matrix expressions
are accepted. The implementation accesses rows through Eigen and assumes no
contiguous storage. The result is an owning column vector with fixed size when
the sample column count is fixed, and dynamic size otherwise. It remains valid
after an input expression expires or sample storage changes.

The sample scalar determines computation and result precision. The coordinate is
converted to that scalar. Nodes and weights use that same precision; there is no
implicit mixed-precision accumulation policy. Inputs must have suitable finite
floating-point values and x must be finite. The caller maps physical intervals to
[-1,1]. Exact node matches return the stored sample row. Outside [-1,1], the same
formula extrapolates the polynomial, without a numerical accuracy guarantee.

The implementation uses unscaled barycentric terms. Finite inputs and a finite
mathematical result do not guarantee finite intermediate reciprocals, products,
or sums. Very small distances to nodes or large sample magnitudes can therefore
cause overflow and produce infinity or NaN. A possible nearest-node rescaling
is documented beside the accumulation loop in the implementation for future
hardening; it is not currently applied.

## Example using a matrix block

```cpp
#include <SecUtility/Math/LobattoInterpolation.hpp>

using namespace SecUtility::Math;
constexpr int Degree = 3;
const auto& nodes = ChebyshevLobattoNodes<double, Degree>();
Eigen::Matrix<double, 6, 4> storage = Eigen::Matrix<double, 6, 4>::Zero();
auto samples = storage.block<Degree + 1, 2>(1, 1);
for (int i = 0; i <= Degree; ++i)
{
    const double x = nodes[i];
    samples(i, 0) = 1 + x + x*x*x;
    samples(i, 1) = 2 - x*x;
}
const auto values = InterpolateChebyshevLobatto<Degree>(0.25, samples);
// values[0] approximates 1.265625; values[1] approximates 1.9375.
```

For Legendre-Gauss-Lobatto interpolation, fill the rows using
`LegendreLobattoNodes<double, Degree>()` and evaluate with
`InterpolateLegendreLobatto<Degree>(x, samples)`. The matrix and result contracts
are the same.

## Validation and scope

`MathLobattoInterpolationTest` covers exact sample recovery, polynomial
reproduction through the interpolation degree, endpoints and nearby points,
multiple degrees, Eigen layouts/views/expressions, dynamic sample dimensions,
single-column results, runtime/fixed generator agreement, shared immutable data,
and barycentric weights checked against the independent product definition.
Runtime generator tests also exercise long double with precision-relative bounds.
Legendre tests additionally cover analytic low-degree nodes and weights,
derivative residuals using an independently differentiated recurrence, exact
symmetry, degrees through 64 for generators and 31 for polynomial interpolation,
and both odd and even degrees.

The user reports the existing Chebyshev tests pass. The Legendre extension and
shared-loop refactoring have not been compiled or run; numerical validation of
those changes remains pending. Clangd checked the expanded test translation unit
with C++17 flags and zero errors, suppressing the known Catch2 `__COUNTER__`
extension warning and disabling unrelated refactoring checks. No existing
quadrature API is changed.

The interpolation degree remains a compile-time parameter in this proposal.
Runtime-degree interpolator ownership/caching can be designed separately. Generic
piecewise tables, adaptive builders, working precision policy, and quadrature
adapters are later changes.
