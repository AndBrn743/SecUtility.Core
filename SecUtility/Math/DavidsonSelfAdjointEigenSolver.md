# Davidson lowest-eigenpair solver

`DavidsonSelfAdjointEigenSolver` computes one or more lowest algebraic eigenpairs of a real symmetric or complex
Hermitian operator. It is intended for problems where applying the operator is substantially cheaper than storing or
diagonalizing its full matrix. The implementation requires C++20.

The operator must satisfy `SelfAdjointLinearOperator`: it supplies square dimensions, a finite real diagonal, and
`ApplyOn` for either individual vectors or blocks. Block application is preferred when both forms exist. The solver
does not own the operator and does not retain it or any callback after `Compute` returns. `DenseSelfAdjointLinearOperator`
provides an owning convenience adapter when a dense matrix is already available.

```cpp
DenseSelfAdjointLinearOperator denseOperator(matrix);
DavidsonEigenSolverOptions<double> options(2);
auto initialBasis = CoordinateDavidsonInitialBasis<double>(denseOperator.Diagonal(), 2);
DavidsonSelfAdjointEigenSolver<decltype(denseOperator)> solver;
const DavidsonEigenSolverStatus status = solver.Compute(denseOperator, initialBasis, options);
```

## Results and terminal states

Eigenvalues are returned in ascending algebraic order. Eigenvector column and residual-norm entry `i` correspond to
eigenvalue `i`. Every algorithmic terminal status retains the latest coherent approximation when one exists:

- `Converged`: every requested residual satisfies `ResidualNormTolerance` and the optional convergence predicate
  accepts the result.
- `IterationLimitReached`: the configured iteration count was consumed.
- `ExpansionSpaceExhausted`: correction generation produced no independent usable direction.
- `NumericalFailure`: the reduced self-adjoint solve could not produce a valid analysis.
- `StoppedByController`: the controller requested an orderly stop after observing the current analysis.
- `StructuredOperatorUpdateLimitReached`: the final allowed same-iteration update was applied and reanalyzed.
- `NotComputed`: no solve has completed or the solver was reset by a new call.

Every exception clears all observable solver state before propagating, including exceptions from operators and user
callbacks. The status is therefore `NotComputed` after an exceptional return.

Residual convergence is authoritative. `EigenvalueChanges` is exposed to controllers and custom convergence
predicates as diagnostic/application-specific information. A custom convergence predicate is consulted only after
all requested roots satisfy the built-in residual
criterion, so it may veto convergence but cannot accept an unconverged result.

## Subspace and restart invariants

The solver retains aligned matrices `V` and `W = A V`. `V` has orthonormal columns, `W` contains their operator
images, and the reduced matrix is `V.adjoint() * W`. Public access to these matrices is read-only. Ritz vectors,
images, residuals, and reduced eigenvectors are derived from the same Rayleigh–Ritz analysis.

When an expansion would exceed `MaximumSubspaceDimension`, thick restart retains every requested Ritz direction
before up to `AdditionalRestartRitzVectorCount` optional directions. A controller may also request restart. Restart
transforms vectors and cached images with identical coefficients, preserving `W = A V` without new operator work.

## Custom correction and iteration control

The default `DiagonalDavidsonCorrection` uses the supplied operator diagonal. `OlsenDavidsonCorrection` is also
provided. A custom correction callable receives an immutable `DavidsonCorrectionContext` and returns
`DavidsonCorrectionCandidates`; returned dimensions and finite values are validated before the candidates are
orthogonalized.

The iteration controller runs after a coherent Rayleigh–Ritz analysis and before convergence, restart, or expansion
decisions. `DavidsonIterationInfo` references are immutable and valid only for that callback invocation. A controller
may return a `DavidsonIterationAction` or a `DavidsonSelfAdjointLowRankUpdate<Scalar>`. A controller that can produce
either category declares `std::variant<DavidsonIterationAction, DavidsonSelfAdjointLowRankUpdate<Scalar>>` as its
return type.

For a self-adjoint change

```text
delta(A) = U C U.adjoint()
```

return a `DavidsonSelfAdjointLowRankUpdate` with `Factors = U` and self-adjoint `Core = C`. The solver updates the cached
basis images, projection, and diagonal algebraically, then reruns Rayleigh–Ritz analysis in the same iteration. This
path performs no operator application. Invalid dimensions, non-finite data, and non-self-adjoint cores are rejected.
Arbitrary direct mutation or replacement of the reduced matrix is unsupported because it would break consistency
with cached images and residuals.

In a trust-region augmented Hessian, changing the gradient scaling by `delta` gives a rank-two update with factors
`[e0, g]` and core `[[0, delta], [delta, 0]]`, where `e0` is the first coordinate vector and `g` is the gradient
embedded in the remaining coordinates. A controller can choose the scaling in the reduced space, update the
operator's scaling, and return the corresponding low-rank update without repeating Hessian-vector products.

## Initial guesses and statistics

`DavidsonInitialGuess.hpp` provides inspectable matrices for identity-prefix, smallest-diagonal coordinate, seeded
random orthonormal, and order-preserving caller-basis augmentation policies. Guess construction is independent of the
solver lifecycle.

`OperatorApplicationCount` counts calls to `ApplyOn`; `MultipliedVectorCount` counts all columns passed to it.
`MaximumSubspaceDimension`, `RestartCount`, generated/retained correction counts, and
`StructuredOperatorUpdateCount` expose the remaining algorithmic work. Structured updates deliberately do not alter
either operator-application statistic.
