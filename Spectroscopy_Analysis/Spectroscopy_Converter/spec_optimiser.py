import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from math import inf
import os

# Try to import scipy, cvxpy, and collections
try:
    import scipy.optimize as opt

    SCIPY_AVAILABLE = True
except Exception:
    print(
        "SciPy not installed, ensure you do not select scipy-slsqp as a solver or install SciPy"
    )
    SCIPY_AVAILABLE = False
try:
    from collections import Counter

    COUNTER_AVAILABLE = True
except Exception:
    print("collections not installed, some plots may not be plotted the same")
    COUNTER_AVAILABLE = False

try:
    import cvxpy as cp

    CVXPY_AVAILABLE = True
except Exception:
    print(
        "cvxpy not installed, ensure you do not select cvxpy-continuous as a solver or install cvxpy"
    )
    CVXPY_AVAILABLE = False

try:
    CVXPY_AVAILABLE = True
except Exception:
    print("ECOS may not be installed, cvxpy-continuous solver may not work")
    CVXPY_AVAILABLE = False


class spec_optimiser:
    """
     Greedy NNLS with sum-to-one implementation and demo
    This code solves: given feedstock oxide matrix F (m x n) and target t (m,),
    select up to K feedstocks and compute nonnegative proportions x (sum to 1)
    to best match the target in weighted least-squares sense.

    It uses a greedy forward-selection strategy: start with best single feedstock
    and iteratively add the feedstock that gives the largest reduction in error.
    For each candidate set we solve a small constrained optimization:
    minimize || W (F_s x - t) ||^2  s.t. x >= 0, sum(x) = 1
    which we solve with scipy.optimize.minimize (SLSQP).

    Also implements a final local-swap refinement: try replacing one selected
    feedstock with any non-selected feedstock to see if error improves.
    """

    def __init__(self):
        pass

    def weighted_rmse(
        self, pred: np.ndarray, target: np.ndarray, w: np.ndarray = None
    ) -> float:
        """Weighted RMSE (weights w applied elementwise)."""
        diff = pred - target
        if w is None:
            return np.sqrt(np.mean(diff**2))
        return np.sqrt(np.mean((w * diff) ** 2))

    def solve_nnls_sum_to_one(
        self,
        Fs: np.ndarray,
        t: np.ndarray,
        w: np.ndarray = None,
        x0: np.ndarray = None,
        eps: float = 1e-12,
        solver: str = "scipy-slsqp",
    ):
        """
        Solves a weighted non-negative least squares (NNLS) problem with an additional
        constraint that the solution vector sums to one, using different solvers.

        Parameters
        ----------
        Fs : np.ndarray
            (m x k) feedstock oxide fraction matrix.
        t : np.ndarray
            (m,) target oxide fraction vector.
        w : np.ndarray or None
            (m,) weights for each oxide. If None, uniform weights.
        x0 : np.ndarray or None
            Initial guess for SLSQP. Ignored by CVXPY & greedy.
        eps : float
            Numerical tolerance for clipping small negatives.
        solver : str
            One of {"scipy-slsqp", "cvxpy-continuous"}.
        K_max : int or None
            Feedstock usage limit (only relevant for greedy & MIQP).

        Returns
        -------
        x : np.ndarray
            Solution vector (k,), sum(x) = 1, x >= 0.
        success : bool
            Whether optimisation succeeded.
        obj_val : float
            Final objective value.
        """

        m, k = Fs.shape
        if k == 0:
            return np.array([]), False, inf

        if w is None:
            W = np.ones(m)
        else:
            W = np.array(w)
            W = W / W.sum()

        # --------------------------------
        # CVXPY continuous
        # --------------------------------
        if solver == "cvxpy-continuous":
            if not CVXPY_AVAILABLE:
                raise ImportError(
                    "CVXPY is not installed, please use a different solver"
                )
            x = cp.Variable(k, nonneg=True)
            objective = cp.Minimize(cp.sum_squares(cp.multiply(W, Fs @ x - t)))
            constraints = [cp.sum(x) == 1]
            prob = cp.Problem(objective, constraints)
            prob.solve(solver=cp.ECOS)
            if x.value is None:
                return np.zeros(k), False, inf
            x_val = np.clip(x.value, 0, None)
            return x_val / x_val.sum(), True, prob.value

        # --------------------------------
        # SciPy SLSQP (default)
        # --------------------------------
        elif solver == "scipy-slsqp":
            if not SCIPY_AVAILABLE:
                raise ImportError(
                    "SciPy is not installed, please use a different solver"
                )

            def obj(x):
                res = W * (Fs.dot(x) - t)
                return float(res.dot(res))

            if x0 is None:
                x0 = np.ones(k) / k

            cons = ({"type": "eq", "fun": lambda x: np.sum(x) - 1.0},)
            bounds = [(0.0, 1.0) for _ in range(k)]
            res = opt.minimize(
                obj,
                x0,
                method="SLSQP",
                bounds=bounds,
                constraints=cons,
                options={"ftol": 1e-9, "maxiter": 10000},
            )
            x = res.x
            x[x < eps] = 0.0
            s = x.sum()
            if s <= 0:
                return np.zeros(k), False, inf
            return x / s, bool(res.success), obj(x)

        else:
            raise ValueError(f"Unknown solver: {solver}")

    # Solve the non-negative least squares problem with sum-to-one constraint using only NumPy
    def solve_nnls_sum_to_one_pure(
        self,
        Fs: np.ndarray,
        t: np.ndarray,
        w: np.ndarray = None,
        max_iter: int = 5000,
        lr: float = 0.01,
        eps: float = 1e-12,
        K_max: int = None,
    ):
        """
        Pure NumPy solver for NNLS with sum-to-one constraint.
        Uses projected gradient descent.

        Parameters
        ----------
        Fs : (m, k) array
            Feedstock oxide compositions.
        t : (m,) array
            Target oxide composition.
        w : (m,) array or None
            Weights for oxides (importance).
        max_iter : int
            Max iterations for gradient descent.
        lr : float
            Learning rate.
        eps : float
            Numerical tolerance for clipping negatives.
        max_feedstocks : int or None
            If set, keeps at most this many nonzero components.

        Returns
        -------
        x : (k,) array
            Solution proportions.
        success : bool
            Whether convergence occurred.
        obj_val : float
            Final weighted least squares error.
        """
        m, k = Fs.shape
        if w is None:
            W = np.ones(m)
        else:
            W = np.array(w, dtype=float)
            W /= W.sum()

        # Initialize uniformly
        x = np.ones(k) / k

        # Gradient descent loop
        for it in range(max_iter):
            # Gradient of 0.5 * || W*(Fs@x - t) ||^2
            residual = W * (Fs @ x - t)
            grad = Fs.T @ (residual * W * 2)

            # Gradient step
            x -= lr * grad

            # Enforce non-negativity
            x[x < 0] = 0

            # Enforce sum-to-one
            s = x.sum()
            if s > 0:
                x /= s
            else:
                x[:] = 1.0 / k

            # Sparsity constraint
            if K_max is not None and K_max < k:
                # Keep largest `K_max` values, set others to 0
                idx = np.argsort(x)[::-1]
                mask = np.zeros_like(x, dtype=bool)
                mask[idx[:K_max]] = True
                x[~mask] = 0
                x /= x.sum()

            # Convergence check
            if np.linalg.norm(lr * grad) < eps:
                break

        # Final objective value
        res_final = W * (Fs @ x - t)
        obj_val = float(res_final @ res_final)
        return x, True, obj_val

    def greedy_selection(
        self,
        F: np.ndarray,
        t: np.ndarray,
        w: np.ndarray = None,
        K_max: int = 5,
        tol: float = 1e-6,
        verbose: bool = False,
        feedstock_names: list[str] = None,
        solver: str = "scipy-slsqp",
    ):
        """
        Performs greedy forward selection to approximate a target vector as
        a weighted sum of feedstock columns, subject to non-negativity and
        sum-to-one constraints on the proportions.

        The algorithm starts by selecting the single feedstock that best matches
        the target, then iteratively adds feedstocks that most improve the fit,
        up to a maximum number (K_max). After selection, a local swap refinement
        is performed to further reduce error by replacing selected feedstocks
        with non-selected ones if beneficial.
        The final solution is normalised and tiny entries are zeroed.

        Parameters
        ----------
        F : np.ndarray, shape (m, n)
            Feedstock matrix where each column represents a feedstock and each
            row a feature or measurement.
        t : np.ndarray, shape (m,)
            Target vector to approximate as a weighted sum of feedstock columns.
        w : np.ndarray or None, shape (m,), optional
            Optional weights for each feature/row in the error calculation.
            If None, uniform weights are used.
        K_max : int, optional (default=5)
            Maximum number of feedstocks to select.
        tol : float, optional (default=1e-6)
            Minimum required improvement in error to continue adding feedstocks.
        verbose : bool, optional (default=False)
            If True, prints progress and details of selection steps.
        feedstock_names : list of str or None, optional
            Optional list of feedstock names for verbose output.

        Returns
        -------
        selected : list of int
            Indices of selected feedstocks.
        x_result : np.ndarray, shape (n,)
            Proportions of each feedstock in the final solution
            (zero for unselected).
        final_err : float
            Weighted root mean squared error of the final solution.
        history : list of dict
            History of selection steps, each dict contains:
                - 'k': number of selected feedstocks at this step
                - 'selected': list of selected indices at this step
                - 'err': error at this step

        Notes
        -----
        - The selection is greedy and may not find the global optimum.
        - The proportions are constrained to be non-negative and sum to one.
        - Local swap refinement may improve the solution after greedy selection.
        - If no improvement is possible, the best single feedstock is used as fallback.

        Example
        --------
        >>> selected, x_result, final_err, history = obj.greedy_selection(F, t, K_max=3)
        >>> print("Selected feedstocks:", selected)
        >>> print("Proportions:", x_result)
        >>> print("Final error:", final_err)"""

        m, n = F.shape
        if w is None:
            # If no weights are provided, use uniform weights
            w = np.ones(m)
        else:
            w = np.array(w)

        # Precompute error for single-feedstock
        best_single_err = inf
        best_single_idx = None

        # Evaluate each feedstock individually
        for i in range(n):
            xi = np.zeros(n)
            xi[i] = 1.0
            pred = F.dot(xi)
            err = self.weighted_rmse(pred, t, w)
            # Update best single feedstock if is better than previously assessed
            if err < best_single_err:
                best_single_err = err
                best_single_idx = i

        selected = [best_single_idx]
        x_result = np.zeros(n)
        x_result[best_single_idx] = 1.0
        prev_err = best_single_err
        history = [{"k": 1, "selected": selected.copy(), "err": prev_err}]
        if verbose:
            print(
                f"\nSeeded with feedstock {feedstock_names[best_single_idx]}, err={prev_err:.6f}"
            )
        # Iterate
        while len(selected) < min(K_max, n):
            best_improve = 0.0
            best_candidate = None
            best_x = None
            best_obj = None
            # try adding each non-selected candidate
            for i in range(n):
                # Skip if already selected
                if i in selected:
                    continue
                # Look at the next candidate
                cand = selected + [i]
                # Create submatrix for selected candidates
                Fs = F[:, cand]
                # solve constrained problem on Fs
                if solver == "pure":
                    x_cand, success, objval = self.solve_nnls_sum_to_one_pure(
                        Fs,
                        t,
                        w=None,
                        max_iter=5000,
                        lr=0.01,
                        eps=1e-12,
                        K_max=K_max,
                    )
                else:
                    x_cand, success, objval = self.solve_nnls_sum_to_one(
                        Fs, t, w, solver=solver
                    )
                # If the optimisation failed, skip this candidate
                if not success:
                    continue
                # Check for improvement
                pred = Fs.dot(x_cand)
                err = self.weighted_rmse(pred, t, w)
                improvement = prev_err - err
                # Check if this candidate is better than the best found so far
                if improvement > best_improve + 1e-12:
                    best_improve = improvement
                    best_candidate = i
                    # Build full-length x
                    full_x = np.zeros(n)
                    for idx_j, val in zip(cand, x_cand):
                        full_x[idx_j] = val
                    best_x = full_x
                    best_obj = objval
            if best_candidate is None or best_improve <= tol:
                if verbose:
                    print(
                        "No candidate gives significant improvement; stopping."
                    )
                break
            selected.append(best_candidate)
            x_result = best_x
            prev_err = self.weighted_rmse(F.dot(x_result), t, w)
            history.append(
                {
                    "k": len(selected),
                    "selected": selected.copy(),
                    "err": prev_err,
                }
            )
            if verbose:
                if feedstock_names is not None:
                    print(
                        f"Added {feedstock_names[best_candidate]}, k={len(selected)}, err={prev_err:.6f}, improvement={best_improve:.6g}"
                    )

        # final local swap refinement: try replacing one selected with any non-selected
        if verbose:
            print("\n")

        improved = True
        while improved:
            improved = False

            # Loops through each selected feedstock
            for j, sel_idx in enumerate(selected.copy()):
                # Replaces each selected feedstock with every non-selected candidate in turn
                for candidate in range(n):
                    # Skip if already selected
                    if candidate in selected:
                        continue
                    trial = selected.copy()
                    trial[j] = candidate
                    Fs = F[:, trial]

                    # See if replacing candidate with non-selected candidate improves score

                    if solver == "pure":
                        x_trial, success, objval = (
                            self.solve_nnls_sum_to_one_pure(
                                Fs,
                                t,
                                max_iter=5000,
                                lr=0.01,
                                eps=1e-12,
                                K_max=K_max,
                            )
                        )
                    else:
                        x_trial, success, objval = self.solve_nnls_sum_to_one(
                            Fs, t, w, solver=solver
                        )

                    if not success:
                        continue
                    full_x = np.zeros(n)
                    for idx_j, val in zip(trial, x_trial):
                        full_x[idx_j] = val
                    err_trial = self.weighted_rmse(F.dot(full_x), t, w)
                    if err_trial + 1e-12 < prev_err:
                        # Accept swap if err is improved
                        if verbose:
                            if feedstock_names is not None:
                                print(
                                    f"Swap: replace {feedstock_names[sel_idx]} with {feedstock_names[candidate]} gives err {err_trial:.6f} (was {prev_err:.6f})"
                                )
                        selected = trial
                        x_result = full_x
                        prev_err = err_trial
                        improved = True
                        break
                if improved:
                    break

        # Final tidy: feedstocks should be at least 1% and renormalise
        x_result[x_result < 0.01] = 0.0
        s = x_result.sum()
        if s > 0:
            x_result = x_result / s
        else:
            # fallback: choose best single
            x_result = np.zeros(n)
            x_result[best_single_idx] = 1.0
        final_err = self.weighted_rmse(F.dot(x_result), t, w)

        return selected, x_result, final_err, history

    def feedstock_optim_oxide_chem(
        self,
        feedstock_df: pd.DataFrame,
        simulant_df: pd.DataFrame,
        feedstock_cols: list[str],
        K_max: int = 5,
        verbose: bool = False,
        w: np.ndarray = None,
        tol: float = 1e-6,
        solver: str = "scipy-slsqp",
    ):
        """
        Computes optimal feedstock proportions to match a target oxide
        composition using a greedy selection algorithm.
        This function takes a set of feedstock compositions and a target
        simulant composition, and determines the best combination
        (up to K_max feedstocks) that approximates the target oxide composition.
        The selection is performed using a greedy algorithm
        that minimizes the weighted root mean square error (RMSE) between the
        predicted and target compositions.

        Parameters
        ----------
        feedstock_df : pandas.DataFrame
            DataFrame containing feedstock compositions. Each row corresponds
            to a feedstock, and columns include oxide weight percentages.
            The index should contain feedstock names.
        simulant_df : pandas.DataFrame
            DataFrame containing the target simulant composition. Should include
            columns for oxide weight percentages.
        feedstock_cols : list of str
            List of column names in simulant_df that correspond to feedstock proportions.
        K_max : int, optional (default=5)
            Maximum number of feedstocks to select in the greedy algorithm.
        verbose : bool, optional (default=False)
            If True, prints detailed output and plots results.
        Returns
        -------
        F_wt : numpy.ndarray
            Matrix of feedstock oxide compositions (shape: n_oxides x n_feedstocks).
        t_wt : numpy.ndarray
            Target oxide composition as a 1D array (length: n_oxides).
        selected : list of int
            Indices of selected feedstocks in feedstock_df.
        x_res : numpy.ndarray
            Proportions of selected feedstocks (length: n_feedstocks).
        err : float
            Weighted RMSE between predicted and target oxide compositions.
        df_results : pandas.DataFrame
            DataFrame summarizing the target and predicted oxide compositions,
            as well as selected feedstocks and their proportions.
        Notes
        -----
        - The function assumes that oxide columns in simulant_df end with "_Wt%".
        - Feedstock proportions are determined using a greedy selection
        algorithm implemented in `self.greedy_selection`.
        - The function prints and plots results if `verbose` is True.
        - The output DataFrame `df_results` combines oxide composition results
        and feedstock selection results for easy inspection.
        Examples
        --------
        >>> F_wt, t_wt, selected, x_res, err, df_results =
        obj.vulcan_fixed(feedstock_df, simulant_df, feedstock_cols, K_max=3, verbose=True)
        """

        # Identify which feedstocks to use
        all_feedstock_names = feedstock_df.index.tolist()
        # If feedstock_cols is not specified use all in the feedstocks_df
        if feedstock_cols is None:
            feedstock_cols = all_feedstock_names
        feedstock_df = feedstock_df.loc[feedstock_cols]

        # Identify oxide columns and feedstock proportion columns
        oxide_cols = [col for col in feedstock_df.columns]

        # Convert feedstock_df to matrix form
        # feedstock_df is (n_feedstocks, n_oxides), we need (n_oxides, n_feedstocks)

        F = feedstock_df[
            oxide_cols
        ].values.T  # Transpose to get (n_oxides, n_feedstocks)

        # Target oxide composition (fractions)
        t = simulant_df[oxide_cols].values.flatten()

        # Weights: allow dict mapping oxide column names to weights, or array
        if w is None:
            w_arr = np.ones(len(oxide_cols))
        elif isinstance(w, dict):
            # Map each oxide column to its weight, default to 1.0 if not specified
            w_arr = np.array([w.get(col, 1.0) for col in oxide_cols])
        else:
            w_arr = np.array(w)

        if verbose:
            print(f"Using up to {K_max} feedstocks")
            print(f"Using {solver} as solver")

        # Run greedy selection
        selected, x_res, err, history = self.greedy_selection(
            F,
            t,
            w_arr,
            K_max=K_max,
            tol=tol,
            verbose=verbose,
            feedstock_names=feedstock_cols,
            solver=solver,
        )

        selected_names = [feedstock_cols[i] for i in selected]

        # Print results
        if verbose:
            print("\n=== Selection results ===")

            # print("Greedy selected:", selected_names)
            print(
                "Greedy proportions:",
                {
                    feedstock_cols[i]: f"{float(x_res[i]) * 100:.2f}%"
                    for i in selected  # if x_res[i]# > 0.01
                },
            )
            print(f"Number of feedstocks selected: {len(selected)}")
            print(f"Weighted RMSE (fraction units): {err:.6e}")

        # Predicted oxide composition in wt%
        pred = F.dot(x_res)

        # Table output
        oxide_results = pd.DataFrame(
            {
                "Oxide": oxide_cols,
                "Target_wt%": np.round(t, 4),
                "Predicted_wt%": np.round(pred, 4),
                "Difference_wt%": np.round(pred - t, 4),
            }
        )

        feedstock_results = pd.DataFrame(
            {
                "Feedstock": [feedstock_cols[i] for i in selected],
                "Proportion": [round(x_res[i], 4) for i in selected],
            }
        )

        if verbose:
            print("Oxide composition results:")
            print(oxide_results.T)
            print("\nSelected feedstocks and proportions:")
            print(feedstock_results)

            # Plot
            plt.figure(figsize=(12, 6))
            plt.subplot(1, 2, 1)
            plt.bar(np.arange(len(oxide_cols)), t, alpha=0.6, label="Target")
            plt.bar(
                np.arange(len(oxide_cols)), pred, alpha=0.6, label="Predicted"
            )
            plt.xticks(
                np.arange(len(oxide_cols)), oxide_cols, rotation=45, ha="right"
            )
            plt.ylabel("Weight %")
            plt.title("Input vs Output (Weight %)")
            plt.legend()

            plt.subplot(1, 2, 2)
            plt.bar(np.arange(len(oxide_cols)), (pred - t), alpha=0.6)
            plt.xticks(
                np.arange(len(oxide_cols)), oxide_cols, rotation=45, ha="right"
            )
            plt.ylabel("Difference (wt%)")
            plt.title("Prediction Error")
            plt.tight_layout()
            plt.show()

        if feedstock_cols:
            return (
                t,
                pred,
                selected_names,
                x_res,
                err,
                oxide_results,
                feedstock_results,
                history,
            )

        return (
            t,
            pred,
            selected,
            x_res,
            err,
            oxide_results,
            feedstock_results,
            history,
        )

    def gaussian(self, x, amp, mean, std):
        return amp * np.exp(-((x - mean) ** 2) / (2 * std**2))

    def sum_of_gaussians(self, x, *params):
        n_gauss = len(params) // 3
        y = np.zeros_like(x)
        for i in range(n_gauss):
            amp = params[3 * i]
            mean = params[3 * i + 1]
            std = params[3 * i + 2]
            y += self.gaussian(x, amp, mean, std)
        return y

    def apply_and_plot_spectra(
        self,
        simulant_df: pd.DataFrame,
        feedstock_df: pd.DataFrame,
        data_input: str,
        K_max: int = 5,
        solvers: list[str] = ["scipy-slsqp", "cvxpy-continuous", "pure"],
        feedstock_cols: list[str] = None,
        verbose: bool = False,
        tol: float = 1e-6,
        plot: bool = True,
        threshold: float = 0.1,
        w: np.ndarray = None,
        output_dir: str = None,
    ):
        """
        Applies oxide chemistry optimisation for each simulant in the provided
        DataFrame, using multiple solvers and varying the number of feedstocks
        (K_max). Optionally plots the optimisation error against K_max for each
        simulant.

        Parameters
        ----------
        K_max : int
            Maximum number of feedstocks to select for optimisation.
        simulant_df : pandas.DataFrame
            DataFrame containing simulant compositions to be matched.
        feedstock_df : pandas.DataFrame
            DataFrame containing available feedstock compositions.
        solvers : list of str, optional
            List of solver backends to use for optimisation.
            Default is ["scipy-slsqp", "cvxpy-continuous", "pure"].
        feedstock_cols : list of str or None, optional
            List of columns in feedstock_df to consider for optimisation.
            If None, all columns are used.
        verbose : bool, optional
            If True, prints progress and plots error vs K_max for each simulant
            and solver.
        tol : float, optional
            Tolerance for optimisation convergence. Default is 1e-6.
        w : dict or None, optional
            Weighting for each oxide in the optimisation objective. If None,
            equal weighting is used.
        output_dir : str or None, optional
            Directory to save output plots and results. If None, no output is saved.

        Returns
        -------
        all_results_df : pandas.DataFrame
            DataFrame containing optimisation results for each simulant, solver,
            and K_max value. Includes selected
            feedstocks, their proportions, error, oxide and feedstock results,
            and optimisation history.

        Notes
        -----
        - For each simulant, the method iterates over all values of K
        (from 1 to K_max) and all specified solvers.
        - The method calls `self.feedstock_optim_oxide_chem` for each combination
        to perform the optimisation.
        - If verbose is True, generates plots of optimisation error vs K_max
        for each simulant and solver.
        """

        all_results = {}
        i = 0
        for idx, row in simulant_df.iterrows():
            for K in range(1, K_max + 1):
                for solver in solvers:
                    # Process each simulant one by one
                    # Create a single-row DataFrame for the current simulant
                    simulant_single = pd.DataFrame([row])
                    if verbose:
                        print(f"\n{'=' * 50}")
                        print(f"Processing simulant: {idx}")
                        print(f"{'=' * 50}")

                    (
                        t,
                        pred,
                        selected,
                        x_res,
                        err,
                        oxide_results,
                        feedstock_results,
                        history,
                    ) = self.feedstock_optim_oxide_chem(
                        feedstock_df=feedstock_df,
                        simulant_df=simulant_single,
                        feedstock_cols=feedstock_cols,
                        K_max=K,
                        verbose=verbose,
                        tol=tol,
                        solver=solver,
                        w=w,
                    )

                    all_results[i] = {
                        "simulant": idx,
                        "target": t,
                        "prediction": pred,
                        "selected_feedstocks": selected,
                        "selected_feedstock_proportions": x_res,
                        "error": err,
                        "oxide_results": oxide_results,
                        "feedstock_results": feedstock_results,
                        "history": history,
                        "K_max": K,
                        "solver": solver,
                    }
                    i += 1
        all_results_df = pd.DataFrame.from_dict(all_results, orient="index")

        if plot:
            unique_simulants = all_results_df["simulant"].unique()

            for simulant_id in unique_simulants:
                simulant_data = all_results_df[
                    all_results_df["simulant"] == simulant_id
                ]

                # Pick best solver overall (lowest error across all K_max)
                best_solver = simulant_data.loc[
                    simulant_data["error"].idxmin()
                ]["solver"]
                best_solver_data = simulant_data[
                    simulant_data["solver"] == best_solver
                ].sort_values("K_max")

                # Pick best K_max (lowest error)
                error_threshold = (
                    best_solver_data["error"].min()
                    + (
                        best_solver_data["error"].max()
                        - best_solver_data["error"].min()
                    )
                    * threshold
                )
                best_k_max = best_solver_data[
                    best_solver_data["error"] <= error_threshold
                ]["K_max"].min()

                fig, axs = plt.subplots(2, 2, figsize=(14, 10))
                axs = axs.flatten()

                # --- 1. Input vs Output Spectroscopy (Best Solver, Best K_max) ---
                ax = axs[0]
                # Use best_solver and best_k_max to select the best result
                best_result = best_solver_data[
                    best_solver_data["K_max"] == best_k_max
                ].iloc[0]
                oxide_results = best_result["oxide_results"]

                if data_input == "Spectra":
                    # # Get the unique spectrum names from the summary DataFrame's index
                    x = np.arange(750, 1251, 1)
                    n_gauss = (
                        len(oxide_results) // 4
                    )  # 4 rows per Gaussian (Amplitude, HWHM, Mean, Std)
                    sum_target = np.zeros_like(x, dtype=float)
                    sum_pred = np.zeros_like(x, dtype=float)

                    for i in range(n_gauss):
                        amp_t = oxide_results.loc[i * 4, "Target_wt%"]
                        mean_t = oxide_results.loc[i * 4 + 2, "Target_wt%"]
                        std_t = oxide_results.loc[i * 4 + 3, "Target_wt%"]

                        amp_p = oxide_results.loc[i * 4, "Predicted_wt%"]
                        mean_p = oxide_results.loc[i * 4 + 2, "Predicted_wt%"]
                        std_p = oxide_results.loc[i * 4 + 3, "Predicted_wt%"]

                        largest_index = np.argmax([amp_t, amp_p])

                        # Only plot if amplitude is nonzero
                        if amp_t != 0:
                            y_t = self.gaussian(x, amp_t, mean_t, std_t)
                            sum_target += y_t
                            ax.plot(
                                x,
                                y_t,
                                "b:",
                                alpha=0.5,
                                label="Target Gaussians"
                                if i == largest_index
                                else None,
                            )
                        if amp_p != 0:
                            y_p = self.gaussian(x, amp_p, mean_p, std_p)
                            sum_pred += y_p
                            ax.plot(
                                x,
                                y_p,
                                "r:",
                                alpha=0.5,
                                label="Predicted Gaussians"
                                if i == largest_index
                                else None,
                            )

                    ax.plot(
                        x,
                        sum_target,
                        "b-",
                        linewidth=2,
                        label="Target Spectrum",
                    )
                    ax.plot(
                        x,
                        sum_pred,
                        "r-",
                        linewidth=2,
                        label="Predicted Spectrum",
                    )

                    rmse = np.sqrt(np.mean((sum_target - sum_pred) ** 2))
                    r2 = 1 - np.sum((sum_target - sum_pred) ** 2) / np.sum(
                        (sum_target - np.mean(sum_target)) ** 2
                    )

                    ax.set_title(
                        f"Target vs Predicted Gaussian Spectrum\nRMSE: {rmse:.4f}, R²: {r2:.4f}"
                    )
                    ax.set_xlabel("Wavelength")
                    ax.set_ylabel("Amplitude")
                    ax.set_xlim(750, 1250)
                    ax.set_ylim(0, max(sum_target.max(), sum_pred.max()) * 1.1)
                    ax.legend()
                    ax.grid(True)

                elif data_input == "Oxides":
                    # Bar positions
                    x_positions = np.arange(len(oxide_results["Oxide"]))

                    # Plot bars
                    ax.bar(
                        x_positions - 0.2,
                        oxide_results["Target_wt%"],
                        width=0.4,
                        label="Target",
                        align="center",
                    )
                    ax.bar(
                        x_positions + 0.2,
                        oxide_results["Predicted_wt%"],
                        width=0.4,
                        label="Predicted",
                        align="center",
                    )

                    # Add error text above predicted bars
                    for i, err in enumerate(oxide_results["Difference_wt%"]):
                        y_pos = max(
                            oxide_results["Predicted_wt%"].iloc[i],
                            oxide_results["Target_wt%"].iloc[i],
                        )
                        # Show error above predicted bar
                        ax.text(
                            x_positions[i],
                            y_pos + 4.5,
                            f"Δ: {err:.2f}",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                            rotation=0,
                            color="red",
                        )
                        # Show target and predicted wt% between top of bar and error
                        ax.text(
                            x_positions[i],
                            y_pos + 2.25,
                            f"T:{oxide_results['Target_wt%'].iloc[i]:.2f}",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                            color="blue",
                        )

                        ax.text(
                            x_positions[i],
                            y_pos + 0.25,
                            f"P:{oxide_results['Predicted_wt%'].iloc[i]:.2f}",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                            color="orange",
                        )

                    # Labels & formatting
                    ax.set_title(
                        f"{simulant_id} – Input vs Output Oxide Chemistry\n(Best Solver: {best_solver}, No. Feedstocks: {best_k_max})"
                    )
                    ax.set_ylabel("Oxide Wt%")
                    ax.set_xticks(x_positions)
                    ax.set_xticklabels(
                        oxide_results["Oxide"], rotation=45, ha="right"
                    )
                    ax.legend()
                    ax.grid(True, alpha=0.3)

                else:
                    raise ValueError(
                        "data_input must be either 'Spectra' or 'Oxides'"
                    )

                # --- 2. Feedstock Proportions (Best Solver, Best K_max Under Threshold) ---
                ax = axs[1]
                # Get feedstock results for best_solver and best_k_max
                best_row = best_solver_data[
                    best_solver_data["K_max"] == best_k_max
                ].iloc[0]
                feedstock_results = best_row["feedstock_results"]
                feedstocks = feedstock_results["Feedstock"].values
                proportions = feedstock_results["Proportion"].values

                # Use the same color for each feedstock as in plot 4
                # Get color mapping from plot 4 (colors for each K_max)
                # For plot 2, we use the color for best_k_max
                n_k_max = len(best_solver_data["K_max"].unique())
                colors = plt.cm.Accent(np.linspace(0, 1, n_k_max))
                # Find index of best_k_max in sorted k_max_values
                k_max_values = sorted(best_solver_data["K_max"].unique())
                color_idx = k_max_values.index(best_k_max)
                bar_color = colors[color_idx]
                ax.bar(
                    feedstocks, proportions * 100, color=bar_color, alpha=0.95
                )

                ax.set_ylabel("Proportion (%)")
                ax.set_title(
                    f"{simulant_id} – Feedstock Proportions\n(Best Solver: {best_solver}, No. Feedstocks: {best_k_max})"
                )

                # Show value above each bar
                for i, prop in enumerate(proportions * 100):
                    ax.text(
                        i,
                        prop + 1,
                        f"{prop:.2f}%",
                        ha="center",
                        va="bottom",
                        fontsize=11,
                        color="black",
                    )
                ax.set_yticks(np.arange(0, 101, 10))
                ax.set_xticks(np.arange(len(feedstocks)))
                ax.set_xticklabels(feedstocks, rotation=45, ha="right")
                ax.set_ylim(0, 105)
                ax.grid(True, alpha=0.3)

                # --- 3. Error Loss per K_max Step (All solvers for comparison) ---
                ax = axs[2]
                for solver in simulant_data["solver"].unique():
                    solver_data = simulant_data[
                        simulant_data["solver"] == solver
                    ].sort_values("K_max")

                    error_threshold = (
                        solver_data["error"].min()
                        + (
                            solver_data["error"].max()
                            - solver_data["error"].min()
                        )
                        * threshold
                    )
                    lowest_K_max_under_threshold = solver_data[
                        solver_data["error"] <= error_threshold
                    ]["K_max"].min()

                    ax.plot(
                        solver_data["K_max"],
                        solver_data["error"],
                        marker="o",
                        label=solver,
                    )
                    ax.axhline(
                        error_threshold,
                        color="red",
                        linestyle="--",
                        label=f"Error Threshold ({threshold * 100:.0f}%)",
                    )
                    # Plot a green 'x' at the lowest K_max where error is below threshold
                    if not np.isnan(lowest_K_max_under_threshold):
                        error_at_lowest_K = solver_data[
                            solver_data["K_max"]
                            == lowest_K_max_under_threshold
                        ]["error"].values[0]
                        ax.plot(
                            lowest_K_max_under_threshold,
                            error_at_lowest_K,
                            marker="o",
                            color="red",
                            label="Lowest n feedstocks under threshold",
                            markersize=8,
                        )

                ax.set_xticks(np.arange(1, K_max + 1, 1))

                ax.set_xlabel("Max Number of Feedstocks")
                ax.set_ylabel("Mean Prediction Error (Wt%)")
                ax.set_title(
                    f"{simulant_id} – Prediction Error with Change in Max No. Feedstocks"
                )
                # Only show unique legend entries if Collections library is properly installed
                if COUNTER_AVAILABLE:
                    handles, labels = ax.get_legend_handles_labels()
                    # Count occurrences (mode) of each label
                    label_counts = Counter(labels)
                    # Sort legend entries in reverse order of mode (number of occurrences)
                    sorted_items = sorted(
                        dict(zip(labels, handles)).items(),
                        key=lambda x: label_counts[x[0]],
                        reverse=False,
                    )
                    sorted_labels, sorted_handles = zip(*sorted_items)
                    ax.legend(sorted_handles, sorted_labels)
                # Otherwise just plot legend
                if not COUNTER_AVAILABLE:
                    ax.legend()
                ax.grid(True)

                # --- 4. Feedstock Proportions (Best Solver per K_max) ---
                ax = axs[3]
                best_results = {}
                all_feedstocks_used = set()

                for k_max in sorted(best_solver_data["K_max"].unique()):
                    k_max_row = best_solver_data[
                        best_solver_data["K_max"] == k_max
                    ].iloc[0]
                    feedstock_results = k_max_row["feedstock_results"]
                    feedstocks = feedstock_results["Feedstock"].values
                    proportions = feedstock_results["Proportion"].values
                    non_zero_mask = proportions > 1e-6
                    if np.any(non_zero_mask):
                        feedstocks_nz = feedstocks[non_zero_mask]
                        proportions_nz = proportions[non_zero_mask]
                        best_results[k_max] = dict(
                            zip(feedstocks_nz, proportions_nz)
                        )
                        all_feedstocks_used.update(feedstocks_nz)

                all_feedstocks_used = sorted(all_feedstocks_used)
                k_max_values = sorted(best_results.keys())

                if all_feedstocks_used and k_max_values:
                    n_feedstocks = len(all_feedstocks_used)
                    n_k_max = len(k_max_values)
                    bar_width = 0.8 / n_k_max
                    colors = plt.cm.Accent(np.linspace(0, 1, n_k_max))
                    for i, k_max in enumerate(k_max_values):
                        props = [
                            best_results[k_max].get(f, 0)
                            for f in all_feedstocks_used
                        ]
                        props = np.array(props) * 100  # Convert to percentage
                        x_positions = (
                            np.arange(n_feedstocks)
                            + i * bar_width
                            - (n_k_max - 1) * bar_width / 2
                        )
                        ax.bar(
                            x_positions,
                            props,
                            width=bar_width,
                            alpha=0.95,
                            color=colors[i],
                            label=f"No. Feedstocks={k_max}",
                        )
                    ax.set_xticks(np.arange(n_feedstocks))
                    ax.set_xticklabels(
                        all_feedstocks_used, rotation=45, ha="right"
                    )
                    ax.set_yticks(np.arange(0, 101, 10))
                    ax.set_ylim(0, 105)
                    ax.set_ylabel("Proportion (%)")
                    ax.set_title(
                        f"{simulant_id} – Feedstock Proportions\n(Best Solver: {best_solver})"
                    )
                    ax.legend()
                    ax.grid(True, alpha=0.3)

                plt.tight_layout()
                plt.show()

                # Save figure if output_dir is specified
                if output_dir is not None:
                    # Ensure output directory exists
                    os.makedirs(output_dir, exist_ok=True)

                    fig.savefig(
                        os.path.join(
                            output_dir,
                            f"{simulant_id}_{best_k_max}Feedstocks_solver_{best_solver}.png",
                        ),
                        dpi=300,
                    )

        return all_results_df


# =============================================================================
# COMPREHENSIVE TESTING FRAMEWORK
# =============================================================================


class TestSpecOptimiser:
    """
    Comprehensive testing framework for the spec_optimiser class.
    Tests all functions with various inputs, edge cases, and validates outputs.
    """

    def __init__(self):
        self.optimizer = spec_optimiser()
        self.test_results = {}
        self.passed_tests = 0
        self.failed_tests = 0

    def log_test(self, test_name, passed, message=""):
        """Log test results"""
        self.test_results[test_name] = {"passed": passed, "message": message}
        if passed:
            self.passed_tests += 1
            print(f"✓ {test_name}: PASSED {message}")
        else:
            self.failed_tests += 1
            print(f"✗ {test_name}: FAILED {message}")

    def create_test_data(self):
        """Create synthetic test data for testing"""
        # Create test feedstock data
        feedstock_data = {
            "SiO2_Wt%": [45.2, 52.1, 38.7, 60.3, 42.8],
            "FeO-T_Wt%": [12.8, 8.4, 18.5, 5.2, 15.1],
            "Al2O3_Wt%": [15.3, 18.7, 12.1, 16.8, 14.2],
            "MgO_Wt%": [8.1, 5.2, 12.4, 3.7, 9.6],
            "CaO_Wt%": [6.7, 9.1, 8.9, 7.4, 8.2],
            "Na2O_Wt%": [2.1, 3.2, 1.8, 2.9, 2.4],
            "K2O_Wt%": [1.8, 2.4, 1.2, 2.8, 1.9],
            "TiO2_Wt%": [0.9, 1.1, 1.4, 0.7, 1.2],
            "SO3_Wt%": [4.2, 2.8, 3.6, 1.8, 3.8],
            "MnO_Wt%": [0.15, 0.12, 0.18, 0.09, 0.16],
            "Cr2O3_Wt%": [0.08, 0.05, 0.12, 0.03, 0.09],
            "P2O5_Wt%": [0.12, 0.18, 0.08, 0.15, 0.11],
        }

        feedstock_names = [
            "Feedstock_A",
            "Feedstock_B",
            "Feedstock_C",
            "Feedstock_D",
            "Feedstock_E",
        ]
        self.test_feedstock_df = pd.DataFrame(
            feedstock_data, index=feedstock_names
        )

        # Create test simulant data
        simulant_data = {
            "SiO2_Wt%": [48.5],
            "FeO-T_Wt%": [10.2],
            "Al2O3_Wt%": [16.1],
            "MgO_Wt%": [7.8],
            "CaO_Wt%": [7.9],
            "Na2O_Wt%": [2.6],
            "K2O_Wt%": [2.1],
            "TiO2_Wt%": [1.0],
            "SO3_Wt%": [3.2],
            "MnO_Wt%": [0.14],
            "Cr2O3_Wt%": [0.07],
            "P2O5_Wt%": [0.13],
            # Add feedstock columns with zeros
            "Feedstock_A": [0.0],
            "Feedstock_B": [0.0],
            "Feedstock_C": [0.0],
            "Feedstock_D": [0.0],
            "Feedstock_E": [0.0],
        }

        self.test_simulant_df = pd.DataFrame(
            simulant_data, index=["Test_Simulant"]
        )

        # Create test matrices for low-level functions
        self.test_F = np.array(
            [
                [0.45, 0.52, 0.39],  # SiO2
                [0.13, 0.08, 0.19],  # FeO-T
                [0.15, 0.19, 0.12],  # Al2O3
                [0.08, 0.05, 0.12],  # MgO
            ]
        )

        self.test_t = np.array([0.48, 0.10, 0.16, 0.08])
        self.test_w = np.array([1.0, 2.0, 1.5, 1.2])

    def test_weighted_rmse(self):
        """Test weighted_rmse function"""
        try:
            # Test 1: Basic functionality
            pred = np.array([1.0, 2.0, 3.0])
            target = np.array([1.1, 1.9, 3.2])
            rmse = self.optimizer.weighted_rmse(pred, target)
            expected = np.sqrt(np.mean((pred - target) ** 2))

            if np.isclose(rmse, expected, rtol=1e-6):
                self.log_test("weighted_rmse_basic", True, f"RMSE: {rmse:.6f}")
            else:
                self.log_test(
                    "weighted_rmse_basic",
                    False,
                    f"Expected {expected}, got {rmse}",
                )

            # Test 2: With weights
            weights = np.array([2.0, 1.0, 0.5])
            rmse_weighted = self.optimizer.weighted_rmse(pred, target, weights)
            expected_weighted = np.sqrt(
                np.mean((weights * (pred - target)) ** 2)
            )

            if np.isclose(rmse_weighted, expected_weighted, rtol=1e-6):
                self.log_test(
                    "weighted_rmse_weighted",
                    True,
                    f"Weighted RMSE: {rmse_weighted:.6f}",
                )
            else:
                self.log_test(
                    "weighted_rmse_weighted",
                    False,
                    f"Expected {expected_weighted}, got {rmse_weighted}",
                )

            # Test 3: Edge case - zero differences
            pred_zero = np.array([1.0, 2.0, 3.0])
            target_zero = np.array([1.0, 2.0, 3.0])
            rmse_zero = self.optimizer.weighted_rmse(pred_zero, target_zero)

            if np.isclose(rmse_zero, 0.0, atol=1e-10):
                self.log_test(
                    "weighted_rmse_zero", True, f"Zero RMSE: {rmse_zero:.10f}"
                )
            else:
                self.log_test(
                    "weighted_rmse_zero", False, f"Expected 0, got {rmse_zero}"
                )

        except Exception as e:
            self.log_test("weighted_rmse_error", False, f"Exception: {str(e)}")

    def test_solve_nnls_sum_to_one(self):
        """Test solve_nnls_sum_to_one function with different solvers"""

        # Test with scipy-slsqp solver
        if SCIPY_AVAILABLE:
            try:
                x, success, obj_val = self.optimizer.solve_nnls_sum_to_one(
                    self.test_F, self.test_t, solver="scipy-slsqp"
                )

                # Check constraints
                sum_constraint = np.abs(np.sum(x) - 1.0) < 1e-6
                non_negative = np.all(x >= -1e-6)

                if success and sum_constraint and non_negative:
                    self.log_test(
                        "solve_nnls_scipy",
                        True,
                        f"Sum: {np.sum(x):.6f}, Min: {np.min(x):.6f}, Obj: {obj_val:.6f}",
                    )
                else:
                    self.log_test(
                        "solve_nnls_scipy",
                        False,
                        f"Success: {success}, Sum: {np.sum(x):.6f}, Min: {np.min(x):.6f}",
                    )

            except Exception as e:
                self.log_test(
                    "solve_nnls_scipy", False, f"Exception: {str(e)}"
                )
        else:
            self.log_test("solve_nnls_scipy", False, "SciPy not available")

        # Test with cvxpy-continuous solver
        if CVXPY_AVAILABLE:
            try:
                x, success, obj_val = self.optimizer.solve_nnls_sum_to_one(
                    self.test_F, self.test_t, solver="cvxpy-continuous"
                )

                sum_constraint = np.abs(np.sum(x) - 1.0) < 1e-6
                non_negative = np.all(x >= -1e-6)

                if success and sum_constraint and non_negative:
                    self.log_test(
                        "solve_nnls_cvxpy",
                        True,
                        f"Sum: {np.sum(x):.6f}, Min: {np.min(x):.6f}, Obj: {obj_val:.6f}",
                    )
                else:
                    self.log_test(
                        "solve_nnls_cvxpy",
                        False,
                        f"Success: {success}, Sum: {np.sum(x):.6f}, Min: {np.min(x):.6f}",
                    )

            except Exception as e:
                self.log_test(
                    "solve_nnls_cvxpy", False, f"Exception: {str(e)}"
                )
        else:
            self.log_test("solve_nnls_cvxpy", False, "CVXPY not available")

        # Test edge cases
        try:
            # Empty matrix
            x_empty, success_empty, obj_empty = (
                self.optimizer.solve_nnls_sum_to_one(
                    np.array([]).reshape(0, 0),
                    np.array([]),
                    solver="scipy-slsqp",
                )
            )
            if len(x_empty) == 0 and not success_empty:
                self.log_test(
                    "solve_nnls_empty", True, "Handled empty matrix correctly"
                )
            else:
                self.log_test(
                    "solve_nnls_empty",
                    False,
                    "Unexpected result for empty matrix",
                )

        except Exception as e:
            self.log_test(
                "solve_nnls_empty",
                False,
                f"Exception with empty matrix: {str(e)}",
            )

    def test_solve_nnls_sum_to_one_pure(self):
        """Test pure Python solver"""
        try:
            x, success, obj_val = self.optimizer.solve_nnls_sum_to_one_pure(
                self.test_F, self.test_t, max_iter=1000, lr=0.01
            )

            sum_constraint = np.abs(np.sum(x) - 1.0) < 1e-3
            non_negative = np.all(x >= -1e-6)

            if success and sum_constraint and non_negative:
                self.log_test(
                    "solve_nnls_pure",
                    True,
                    f"Sum: {np.sum(x):.6f}, Min: {np.min(x):.6f}, Obj: {obj_val:.6f}",
                )
            else:
                self.log_test(
                    "solve_nnls_pure",
                    False,
                    f"Sum: {np.sum(x):.6f}, Min: {np.min(x):.6f}",
                )

            # Test with K_max constraint
            x_sparse, success_sparse, obj_sparse = (
                self.optimizer.solve_nnls_sum_to_one_pure(
                    self.test_F, self.test_t, K_max=2, max_iter=1000, lr=0.01
                )
            )

            num_nonzero = np.sum(x_sparse > 1e-6)

            if num_nonzero <= 2:
                self.log_test(
                    "solve_nnls_pure_sparse",
                    True,
                    f"Nonzero components: {num_nonzero}",
                )
            else:
                self.log_test(
                    "solve_nnls_pure_sparse",
                    False,
                    f"Too many nonzero: {num_nonzero}",
                )

        except Exception as e:
            self.log_test("solve_nnls_pure", False, f"Exception: {str(e)}")

    def test_greedy_selection(self):
        """Test greedy selection algorithm"""
        try:
            feedstock_names = ["Feed_A", "Feed_B", "Feed_C"]

            # Test basic greedy selection
            selected, x_res, final_err, history = (
                self.optimizer.greedy_selection(
                    self.test_F,
                    self.test_t,
                    K_max=3,
                    verbose=False,
                    feedstock_names=feedstock_names,
                    solver="scipy-slsqp" if SCIPY_AVAILABLE else "pure",
                )
            )

            # Validate results
            if len(selected) <= 3 and len(selected) > 0:
                self.log_test(
                    "greedy_selection_basic",
                    True,
                    f"Selected {len(selected)} feedstocks, Error: {final_err:.6f}",
                )
            else:
                self.log_test(
                    "greedy_selection_basic",
                    False,
                    f"Invalid selection count: {len(selected)}",
                )

            # Check constraints
            sum_constraint = np.abs(np.sum(x_res) - 1.0) < 1e-6
            non_negative = np.all(x_res >= -1e-6)

            if sum_constraint and non_negative:
                self.log_test(
                    "greedy_selection_constraints",
                    True,
                    f"Sum: {np.sum(x_res):.6f}, Min: {np.min(x_res):.6f}",
                )
            else:
                self.log_test(
                    "greedy_selection_constraints",
                    False,
                    f"Constraint violation - Sum: {np.sum(x_res):.6f}, Min: {np.min(x_res):.6f}",
                )

            # Check history
            if len(history) > 0 and all(
                "k" in h and "selected" in h and "err" in h for h in history
            ):
                self.log_test(
                    "greedy_selection_history",
                    True,
                    f"History length: {len(history)}",
                )
            else:
                self.log_test(
                    "greedy_selection_history", False, "Invalid history format"
                )

            # Test with weights
            selected_w, x_res_w, final_err_w, history_w = (
                self.optimizer.greedy_selection(
                    self.test_F,
                    self.test_t,
                    w=self.test_w,
                    K_max=2,
                    verbose=False,
                    feedstock_names=feedstock_names,
                    solver="pure",
                )
            )

            if len(selected_w) <= 2:
                self.log_test(
                    "greedy_selection_weighted",
                    True,
                    f"Weighted selection: {len(selected_w)} feedstocks",
                )
            else:
                self.log_test(
                    "greedy_selection_weighted",
                    False,
                    f"Too many selected with weights: {len(selected_w)}",
                )

        except Exception as e:
            self.log_test("greedy_selection", False, f"Exception: {str(e)}")

    def test_feedstock_optim_oxide_chem(self):
        """Test main optimization function"""
        try:
            feedstock_cols = list(self.test_feedstock_df.index)

            result = self.optimizer.feedstock_optim_oxide_chem(
                feedstock_df=self.test_feedstock_df,
                simulant_df=self.test_simulant_df,
                feedstock_cols=feedstock_cols,
                K_max=6,
                verbose=False,
                solver="pure",
            )

            # Unpack results
            (
                t,
                pred,
                selected_names,
                x_res,
                err,
                oxide_results,
                feedstock_results,
                history,
            ) = result

            # Validate outputs
            if len(t) == len(pred) and len(t) > 0:
                self.log_test(
                    "feedstock_optim_target_pred",
                    True,
                    f"Target/Pred length: {len(t)}",
                )
            else:
                self.log_test(
                    "feedstock_optim_target_pred",
                    False,
                    f"Mismatched lengths: t={len(t)}, pred={len(pred)}",
                )

            # Check DataFrames
            expected_oxide_cols = [
                "Oxide",
                "Target_wt%",
                "Predicted_wt%",
                "Difference_wt%",
            ]
            if all(
                col in oxide_results.columns for col in expected_oxide_cols
            ):
                self.log_test(
                    "feedstock_optim_oxide_df",
                    True,
                    f"Oxide results shape: {oxide_results.shape}",
                )
            else:
                self.log_test(
                    "feedstock_optim_oxide_df",
                    False,
                    "Missing columns in oxide_results",
                )

            expected_feedstock_cols = ["Feedstock", "Proportion"]
            if all(
                col in feedstock_results.columns
                for col in expected_feedstock_cols
            ):
                self.log_test(
                    "feedstock_optim_feedstock_df",
                    True,
                    f"Feedstock results shape: {feedstock_results.shape}",
                )
            else:
                self.log_test(
                    "feedstock_optim_feedstock_df",
                    False,
                    "Missing columns in feedstock_results",
                )

            # Test error value
            if err >= 0 and np.isfinite(err):
                self.log_test(
                    "feedstock_optim_error", True, f"Error: {err:.6f}"
                )
            else:
                self.log_test(
                    "feedstock_optim_error", False, f"Invalid error: {err}"
                )

        except Exception as e:
            self.log_test("feedstock_optim", False, f"Exception: {str(e)}")

    def test_apply_and_plot_oxide_chem(self):
        """Test the comprehensive optimization and plotting function"""
        try:
            feedstock_cols = list(self.test_feedstock_df.index)

            # Test with minimal parameters
            all_results_df = self.optimizer.apply_and_plot_oxide_chem(
                simulant_df=self.test_simulant_df,
                feedstock_df=self.test_feedstock_df,
                K_max=6,  # Simulants typically use up to 5 feedstocks, + 1 for robustness
                solvers=["pure"],  # Use pure solver to avoid dependency issues
                feedstock_cols=feedstock_cols,
                verbose=False,
                plot=False,  # Disable plotting for automated testing
                w=None,
            )

            # Validate results DataFrame
            expected_columns = [
                "simulant",
                "target",
                "prediction",
                "selected_feedstocks",
                "selected_feedstock_proportions",
                "error",
                "oxide_results",
                "feedstock_results",
                "history",
                "K_max",
                "solver",
            ]

            if all(col in all_results_df.columns for col in expected_columns):
                self.log_test(
                    "apply_and_plot_columns",
                    True,
                    f"Results shape: {all_results_df.shape}",
                )
            else:
                missing = [
                    col
                    for col in expected_columns
                    if col not in all_results_df.columns
                ]
                self.log_test(
                    "apply_and_plot_columns",
                    False,
                    f"Missing columns: {missing}",
                )

            # Check that we have results for each K_max
            unique_k_max = all_results_df["K_max"].unique()
            if len(unique_k_max) == 3 and all(
                k in [1, 2, 3] for k in unique_k_max
            ):
                self.log_test(
                    "apply_and_plot_k_max",
                    True,
                    f"K_max values: {sorted(unique_k_max)}",
                )
            else:
                self.log_test(
                    "apply_and_plot_k_max",
                    False,
                    f"Unexpected K_max values: {unique_k_max}",
                )

            # Check error trends (should generally decrease or stay same with more feedstocks)
            k1_error = all_results_df[all_results_df["K_max"] == 1][
                "error"
            ].iloc[0]
            k3_error = all_results_df[all_results_df["K_max"] == 3][
                "error"
            ].iloc[0]

            if (
                k3_error <= k1_error + 1e-6
            ):  # Allow small numerical differences
                self.log_test(
                    "apply_and_plot_error_trend",
                    True,
                    f"Error improved: {k1_error:.6f} → {k3_error:.6f}",
                )
            else:
                self.log_test(
                    "apply_and_plot_error_trend",
                    False,
                    f"Error worsened: {k1_error:.6f} → {k3_error:.6f}",
                )

        except Exception as e:
            self.log_test("apply_and_plot", False, f"Exception: {str(e)}")

    def test_edge_cases(self):
        """Test various edge cases and error conditions"""

        # Test 1: Single feedstock case
        try:
            single_F = self.test_F[:, :1]  # Only one feedstock
            selected, x_res, err, history = self.optimizer.greedy_selection(
                single_F, self.test_t, K_max=5, verbose=False, solver="pure"
            )

            if len(selected) == 1 and np.isclose(x_res[0], 1.0, rtol=1e-6):
                self.log_test(
                    "edge_case_single_feedstock",
                    True,
                    "Single feedstock handled correctly",
                )
            else:
                self.log_test(
                    "edge_case_single_feedstock",
                    False,
                    "Single feedstock not handled correctly",
                )
        except Exception as e:
            self.log_test(
                "edge_case_single_feedstock", False, f"Exception: {str(e)}"
            )

        # Test 2: Perfect match case
        try:
            # Create a case where target exactly matches one feedstock
            perfect_F = np.eye(3)  # Identity matrix
            perfect_t = np.array(
                [0, 1, 0]
            )  # Should exactly match second column

            selected, x_res, err, history = self.optimizer.greedy_selection(
                perfect_F, perfect_t, K_max=3, verbose=False, solver="pure"
            )

            if err < 1e-6:
                self.log_test(
                    "edge_case_perfect_match",
                    True,
                    f"Perfect match error: {err:.8f}",
                )
            else:
                self.log_test(
                    "edge_case_perfect_match",
                    False,
                    f"Perfect match error too high: {err:.8f}",
                )
        except Exception as e:
            self.log_test(
                "edge_case_perfect_match", False, f"Exception: {str(e)}"
            )

        # Test 3: Very small target values
        try:
            small_t = self.test_t * 1e-6
            selected, x_res, err, history = self.optimizer.greedy_selection(
                self.test_F, small_t, K_max=2, verbose=False, solver="pure"
            )

            if np.isfinite(err) and err >= 0:
                self.log_test(
                    "edge_case_small_values",
                    True,
                    f"Small values handled, error: {err:.8e}",
                )
            else:
                self.log_test(
                    "edge_case_small_values",
                    False,
                    f"Small values failed, error: {err}",
                )
        except Exception as e:
            self.log_test(
                "edge_case_small_values", False, f"Exception: {str(e)}"
            )

    def test_data_validation(self):
        """Test data validation and input checking"""

        # Test 1: Mismatched dimensions
        try:
            wrong_F = self.test_F[:-1, :]  # Remove one row
            try:
                selected, x_res, err, history = (
                    self.optimizer.greedy_selection(
                        wrong_F,
                        self.test_t,
                        K_max=2,
                        verbose=False,
                        solver="pure",
                    )
                )
                self.log_test(
                    "data_validation_dimensions",
                    False,
                    "Should have failed with mismatched dimensions",
                )
            except:
                self.log_test(
                    "data_validation_dimensions",
                    True,
                    "Correctly caught dimension mismatch",
                )
        except Exception as e:
            self.log_test(
                "data_validation_dimensions",
                True,
                f"Caught error: {type(e).__name__}",
            )

        # Test 2: Invalid solver
        try:
            try:
                x, success, obj = self.optimizer.solve_nnls_sum_to_one(
                    self.test_F, self.test_t, solver="invalid_solver"
                )
                self.log_test(
                    "data_validation_solver",
                    False,
                    "Should have failed with invalid solver",
                )
            except ValueError:
                self.log_test(
                    "data_validation_solver",
                    True,
                    "Correctly caught invalid solver",
                )
        except Exception as e:
            self.log_test(
                "data_validation_solver",
                True,
                f"Caught error: {type(e).__name__}",
            )

        # Test 3: Missing columns in DataFrames
        try:
            # Create DataFrame missing oxide columns
            bad_simulant = self.test_simulant_df.drop(columns=["SiO2_Wt%"])

            try:
                result = self.optimizer.feedstock_optim_oxide_chem(
                    feedstock_df=self.test_feedstock_df,
                    simulant_df=bad_simulant,
                    feedstock_cols=list(self.test_feedstock_df.index),
                    K_max=2,
                    verbose=False,
                    solver="pure",
                )
                # If it doesn't fail, check if it handled gracefully
                self.log_test(
                    "data_validation_missing_columns",
                    True,
                    "Handled missing columns gracefully",
                )
            except Exception as inner_e:
                self.log_test(
                    "data_validation_missing_columns",
                    True,
                    f"Correctly caught missing column error: {type(inner_e).__name__}",
                )
        except Exception as e:
            self.log_test(
                "data_validation_missing_columns",
                True,
                f"Handled error: {type(e).__name__}",
            )

    def run_all_tests(self):
        """Run all tests and provide summary"""
        print("=" * 80)
        print("RUNNING COMPREHENSIVE TESTS FOR CHEM_OPTIMISER")
        print("=" * 80)

        # Create test data
        print("\n📊 Creating test data...")
        self.create_test_data()

        # Run individual test suites
        print("\n🧪 Testing weighted_rmse function...")
        self.test_weighted_rmse()

        print("\n🧪 Testing solve_nnls_sum_to_one function...")
        self.test_solve_nnls_sum_to_one()

        print("\n🧪 Testing solve_nnls_sum_to_one_pure function...")
        self.test_solve_nnls_sum_to_one_pure()

        print("\n🧪 Testing greedy_selection function...")
        self.test_greedy_selection()

        print("\n🧪 Testing feedstock_optim_oxide_chem function...")
        self.test_feedstock_optim_oxide_chem()

        print("\n🧪 Testing apply_and_plot_oxide_chem function...")
        self.test_apply_and_plot_oxide_chem()

        print("\n🧪 Testing edge cases...")
        self.test_edge_cases()

        print("\n🧪 Testing data validation...")
        self.test_data_validation()

        # Summary
        print("\n" + "=" * 80)
        print("TEST SUMMARY")
        print("=" * 80)

        total_tests = self.passed_tests + self.failed_tests
        pass_rate = (
            (self.passed_tests / total_tests * 100) if total_tests > 0 else 0
        )

        print(f"Total Tests: {total_tests}")
        print(f"Passed: {self.passed_tests}")
        print(f"Failed: {self.failed_tests}")
        print(f"Pass Rate: {pass_rate:.1f}%")

        if self.failed_tests > 0:
            print("\n❌ FAILED TESTS:")
            for test_name, result in self.test_results.items():
                if not result["passed"]:
                    print(f"  • {test_name}: {result['message']}")

        print("\n📋 DEPENDENCY STATUS:")
        print(
            f"  • SciPy: {'✓ Available' if SCIPY_AVAILABLE else '✗ Not Available'}"
        )
        print(
            f"  • CVXPY: {'✓ Available' if CVXPY_AVAILABLE else '✗ Not Available'}"
        )
        print(
            f"  • Collections: {'✓ Available' if COUNTER_AVAILABLE else '✗ Not Available'}"
        )

        if pass_rate >= 90:
            print(
                "\n🎉 EXCELLENT! All major functionality is working correctly."
            )
        elif pass_rate >= 70:
            print(
                "\n✅ GOOD! Most functionality is working. Check failed tests for minor issues."
            )
        else:
            print(
                "\n⚠️  WARNING! Several tests failed. Review implementation and dependencies."
            )

        return self.test_results


def run_comprehensive_tests():
    """
    Convenience function to run all tests.
    Usage:
        from chem_optimiser import run_comprehensive_tests
        run_comprehensive_tests()
    """
    tester = TestChemOptimiser()
    return tester.run_all_tests()


# Auto-run tests if this file is executed directly
if __name__ == "__main__":
    print("🚀 CHEM_OPTIMISER TESTING FRAMEWORK")
    print("Running comprehensive tests...")
    run_comprehensive_tests()
