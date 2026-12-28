> Unedited output of the dashboard's **Ask Claude** button (`claude-opus-5-5`, effort `high`) for one
> flagged scikit-learn function. It is a suggestion to review; the refactoring was not applied or tested.

# Review: `_ridge_regression` (`linear_model/_ridge.py`, lines 614–832)

## Why it was flagged
Cyclomatic complexity is **42** and SLOC is **183**. Both sit at the **99.6th percentile** of the repository, and both are roughly 4–5× the cluster medians (9 and 40). The comment ratio of **0.027** (27.6th percentile, cluster median 0.258) means this branching is barely explained.

The function does six jobs in one body:
1. resolving the namespace and solver,
2. checking that options are compatible,
3. validating X and y,
4. applying sample weights,
5. broadcasting alpha,
6. dispatching to a solver and packing the return tuple.

On top of that, two solvers (Cholesky with its primal/dual and fallback paths, and SAG/SAGA with a per-target loop) are implemented inline instead of behind a `_solve_*` helper.

## Recommended refactoring
Keep `_ridge_regression` as a short orchestrator and extract the following, in source order.

1. **`_check_solver_compatibility(solver, positive, return_intercept, is_numpy_namespace, xp)`**
   - Move the four `raise ValueError` guards here: non-numpy without `svd`, `positive` without `lbfgs`, `lbfgs` without `positive`, and `return_intercept` without `sag`.
   - This follows the style of `resolve_solver`: a small guard-clause helper that either raises or returns.
   - Call it right after `resolve_solver` so the order of checks stays the same.

2. **`_validate_ridge_inputs(X, y, solver, X_is_sparse, xp, check_input)` → `X, y, n_samples, n_features, n_targets`**
   - Move the `check_input` block with its `check_array` calls.
   - Move `check_consistent_length`, the `y.ndim > 2` error, the 1-D → 2-D reshape of `y`, and the sample-count mismatch error.

3. **`_prepare_sample_weight(X, y, sample_weight, solver)` → `X, y, sample_weight, sample_weight_sqrt`**
   - Always return `sample_weight_sqrt`, set to `None` when there are no weights or the solver is `sag`/`saga`.
   - This removes the three repeated `sample_weight_sqrt if has_sw else None` expressions and the `has_sw` flag.
   - Keep the existing comment explaining that SAG handles weights natively.

4. **`_broadcast_alpha(alpha, n_targets, xp, device_, dtype)`**
   - Move the `_ravel`/`asarray` conversion, the "number of penalties" error, and the `xp.full` broadcast.

5. **`_solve_cholesky_auto(X, y, alpha, n_samples, n_features)` → `coef` or `None`**
   - Move the primal/dual choice (`n_features > n_samples` → kernel path) and both `try/except LinAlgError` blocks.
   - Return `None` on `LinAlgError`. The caller then sets `solver = "svd"`, so the fallback stays visible in the orchestrator.

6. **`_solve_sag(X, y, alpha, sample_weight, max_iter, tol, verbose, random_state, return_intercept, is_saga)` → `coef, n_iter, intercept`**
   - Move the `max_squared_sum` precompute, the three preallocations, the per-target loop, and the scalar-unwrapping of `intercept`.
   - This follows `_solve_sparse_cg`: preallocate a `coefs` array and fill it column by column inside a dedicated `_solve_*` function.
   - Initialise `intercept = None` in the orchestrator for the non-SAG solvers.

7. **`_pack_ridge_result(coef, n_iter, intercept, solver, return_n_iter, return_intercept, return_solver)`**
   - Move the four-way `res` construction and the `return_solver` tuple extension.

After these extractions, the dispatch stays a flat `if/elif` with one call per branch. I would not convert it to a dict: the solver signatures differ, and the Cholesky → SVD fallback relies on the sequential `if solver == "svd"` that follows.

## Expected result
| Piece | Approx. complexity | Approx. SLOC |
|---|---|---|
| `_ridge_regression` (orchestrator) | ~12–14 | ~60 |
| `_check_solver_compatibility` | ~7 | ~25 |
| `_validate_ridge_inputs` | ~6 | ~25 |
| `_prepare_sample_weight` | ~3 | ~10 |
| `_broadcast_alpha` | ~4 | ~15 |
| `_solve_cholesky_auto` | ~4 | ~15 |
| `_solve_sag` | ~5 | ~40 |
| `_pack_ridge_result` | ~5 | ~12 |

Every piece ends up at or near the cluster median complexity of 9.

## Risks and tests

**Behaviour that must be preserved**
- **Cholesky fallback:** a singular matrix must still switch `solver` to `"svd"`. That changed value is what gets returned when `return_solver=True`, and sparse X must then still raise `TypeError("SVD solver does not support sparse inputs currently")`.
- **Order of checks:** the solver-compatibility errors currently fire before `check_array`/shape errors. Existing tests that use `match=` on error messages would notice a reorder, and the message text must stay identical.
- **Sample-weight semantics:** SAG/SAGA receive the validated but *unrescaled* `sample_weight`. Every other solver receives rescaled X/y and `sample_weight_sqrt`. Collapsing `has_sw` must not change this split.
- **Return values:** `n_iter` stays `None` for `sparse_cg`, `cholesky`, `svd` and `lbfgs`. `intercept` is a scalar when there is one target.
- **Dense numpy input:** `np.asarray(X)` for dense numpy input currently runs *before* validation, including when `check_input=False`. It should stay in the orchestrator.

**Callers to check**
The callers are not in the provided source. Presumably they include the public `ridge_regression` wrapper and `_BaseRidge.fit`, which unpack the return tuple positionally; confirm this before merging.

**Tests to add or confirm**
- A parametrised matrix over solver × `return_n_iter` × `return_intercept` × `return_solver`, asserting tuple shape and contents.
- A singular-matrix case for Cholesky in both the `n_features > n_samples` and `n_features ≤ n_samples` regimes, with `return_solver=True` asserting `"svd"`.
- Sparse X plus singular Cholesky, expecting `TypeError`.
- Multi-target input with a scalar alpha (broadcast), with per-target alpha, and with a mismatched alpha length (error).
- `sample_weight` with SAG compared against `sample_weight` with Cholesky on the same data, to check the results are consistent.
- A non-numpy Array API namespace with a non-`svd` solver, asserting the error.
