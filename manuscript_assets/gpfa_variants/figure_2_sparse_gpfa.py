"""Single-group variational inducing-point GPFA."""

import time
import warnings

import numpy as np
from scipy import linalg, optimize
from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    Product,
    RBF,
    RationalQuadratic,
    Sum,
    WhiteKernel,
)
from tqdm import trange

from blockinvgpfa import BlockInvGPFA


class SparseGPFA(BlockInvGPFA):
    """Variational GPFA with uniform or ELBO-optimized inducing locations."""

    def __init__(
        self,
        num_inducing=20,
        optimize_inducing=False,
        inducing_update_maxiter=100,
        inducing_update_maxfun=1000,
        inducing_update_ftol=1e-7,
        inducing_update_gtol=1e-5,
        gp_update_maxiter=1,
        jitter=1e-6,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.num_inducing = num_inducing
        self.optimize_inducing = optimize_inducing
        self.inducing_update_maxiter = inducing_update_maxiter
        self.inducing_update_maxfun = inducing_update_maxfun
        self.inducing_update_ftol = inducing_update_ftol
        self.inducing_update_gtol = inducing_update_gtol
        self.gp_update_maxiter = gp_update_maxiter
        self.jitter = jitter
        self.inducing_locations_ = {}

    def _inducing_points(self, trial_id, T):
        M = min(self.num_inducing, T)
        if trial_id not in self.inducing_locations_:
            self.inducing_locations_[trial_id] = np.linspace(
                0.0, (T - 1) * self.bin_size, M
            )[:, None]
        return self.inducing_locations_[trial_id]

    def _kernel_matrices(self, trial_id, T, target_times=None):
        times = (
            np.arange(T) * self.bin_size
            if target_times is None
            else np.asarray(target_times)
        )[:, None]
        inducing = self._inducing_points(trial_id, T)
        M = len(inducing)
        K_uu_blocks = []
        K_fu = np.zeros((self.z_dim * len(times), self.z_dim * M))
        prior_variances = np.empty((len(times), self.z_dim))
        for latent_id, kernel in enumerate(self.gp_kernel):
            K_uu_blocks.append(kernel(inducing) + self.jitter * np.eye(M))
            K_fu[
                latent_id::self.z_dim,
                latent_id * M:(latent_id + 1) * M,
            ] = kernel(times, inducing)
            prior_variances[:, latent_id] = np.diag(kernel(times))
        return linalg.block_diag(*K_uu_blocks), K_fu, prior_variances

    def _mapping_and_residual(self, trial_id, T, target_times=None):
        K_uu, K_fu, prior_variances = self._kernel_matrices(
            trial_id, T, target_times
        )
        mapping = linalg.solve(K_uu, K_fu.T, assume_a="pos").T
        projected = np.sum(mapping * K_fu, axis=1).reshape(
            (len(prior_variances), self.z_dim)
        )
        return K_uu, mapping, np.maximum(0.0, prior_variances - projected)

    def _latent_moments(self, mapping, residual, posterior):
        T = len(residual)
        mean = mapping @ posterior["mean"]
        Z_mu = mean.reshape((self.z_dim, T), order="F")
        mapping_by_time = mapping.reshape((T, self.z_dim, -1))
        Z_cov = np.empty((self.z_dim, self.z_dim, T))
        for t in range(T):
            covariance = mapping_by_time[t] @ posterior["cov"] @ mapping_by_time[t].T
            covariance.flat[::self.z_dim + 1] += residual[t]
            Z_cov[:, :, t] = covariance
        return Z_mu, Z_cov

    def _variational_e_step(self, X, trial_ids=None):
        if trial_ids is None:
            trial_ids = range(len(X))
        trial_ids = list(trial_ids)
        if len(trial_ids) != len(X):
            raise ValueError("trial_ids must have one entry per trial.")
        R_inv = np.diag(1.0 / np.diag(self.R_))
        C_R_inv = self.C_.T @ R_inv
        C_R_C = C_R_inv @ self.C_
        posterior_w = {}
        latent_seqs = np.empty(
            len(X),
            dtype=[("X", object), ("Z_mu", object), ("Z_cov", object), ("Z_covGP", object)],
        )
        for trial_id, trial in enumerate(X):
            latent_seqs[trial_id]["X"] = trial

        for local_id, (trial_id, trial) in enumerate(zip(trial_ids, X)):
            T = trial.shape[1]
            K_uu, mapping, residual = self._mapping_and_residual(trial_id, T)
            K_uu_inv = linalg.inv(K_uu)
            mapping_by_time = mapping.reshape((T, self.z_dim, -1))
            precision_update = np.einsum(
                "tqi,qr,trj->ij", mapping_by_time, C_R_C, mapping_by_time, optimize=True
            )
            covariance = linalg.inv(K_uu_inv + precision_update)
            covariance = (covariance + covariance.T) / 2
            projected = C_R_inv @ (trial - self.d_[:, None])
            mean = covariance @ mapping.T @ projected.reshape(-1, order="F")
            posterior = {"mean": mean, "cov": covariance}
            Z_mu, Z_cov = self._latent_moments(mapping, residual, posterior)
            latent_seqs[local_id]["Z_mu"] = Z_mu
            latent_seqs[local_id]["Z_cov"] = Z_cov
            latent_seqs[local_id]["Z_covGP"] = None
            posterior_w[local_id] = posterior
        return latent_seqs, posterior_w

    def _update_observation_parameters(self, X, latent_seqs, var_floor):
        X_all = np.hstack(X)
        Z_all = np.hstack(latent_seqs["Z_mu"])
        total_bins = X_all.shape[1]
        second_moment = np.zeros((self.z_dim, self.z_dim))
        for seq in latent_seqs:
            second_moment += seq["Z_cov"].sum(axis=2) + seq["Z_mu"] @ seq["Z_mu"].T
        sum_Z = Z_all.sum(axis=1)[:, None]
        normal = np.vstack(
            [
                np.hstack([second_moment, sum_Z]),
                np.hstack([sum_Z.T, np.array([[total_bins]])]),
            ]
        )
        parameters = np.linalg.solve(
            normal.T, np.hstack([X_all @ Z_all.T, X_all.sum(axis=1)[:, None]]).T
        ).T
        self.C_, self.d_ = parameters[:, :self.z_dim], parameters[:, -1]
        centered = X_all - self.d_[:, None]
        residual = (
            np.sum(centered**2, axis=1)
            - 2 * np.sum((centered @ Z_all.T) * self.C_, axis=1)
            + np.sum((self.C_ @ second_moment) * self.C_, axis=1)
        ) / total_bins
        self.R_ = np.diag(np.maximum(var_floor, residual))

    def _elbo(self, X, posterior_w, trial_ids=None):
        if trial_ids is None:
            trial_ids = range(len(X))
        trial_ids = list(trial_ids)
        if len(trial_ids) != len(X):
            raise ValueError("trial_ids must have one entry per trial.")
        R_inv = np.diag(1.0 / np.diag(self.R_))
        logdet_R = np.log(np.diag(self.R_)).sum()
        C_R_C = self.C_.T @ R_inv @ self.C_
        value = 0.0
        for local_id, (trial_id, trial) in enumerate(zip(trial_ids, X)):
            T = trial.shape[1]
            K_uu, mapping, residual = self._mapping_and_residual(trial_id, T)
            posterior = posterior_w[local_id]
            Z_mu, Z_cov = self._latent_moments(mapping, residual, posterior)
            centered = trial - self.d_[:, None] - self.C_ @ Z_mu
            expected_error = np.sum((R_inv @ centered) * centered)
            expected_error += sum(np.trace(C_R_C @ Z_cov[:, :, t]) for t in range(T))
            value -= 0.5 * (
                T * (trial.shape[0] * np.log(2 * np.pi) + logdet_R) + expected_error
            )
            K_inv = linalg.inv(K_uu)
            sign_K, logdet_K = np.linalg.slogdet(K_uu)
            sign_S, logdet_S = np.linalg.slogdet(posterior["cov"])
            if sign_K <= 0 or sign_S <= 0:
                return -np.inf
            dimension = len(posterior["mean"])
            value -= 0.5 * (
                np.trace(K_inv @ posterior["cov"])
                + posterior["mean"] @ K_inv @ posterior["mean"]
                - dimension
                + logdet_K
                - logdet_S
        )
        return float(value)

    def _kernel_location_gradient_y(self, kernel, X, Y):
        """Kernel values and gradients with respect to each 1D point in Y."""
        if isinstance(kernel, Sum):
            left, left_grad = self._kernel_location_gradient_y(kernel.k1, X, Y)
            right, right_grad = self._kernel_location_gradient_y(kernel.k2, X, Y)
            return left + right, left_grad + right_grad
        if isinstance(kernel, Product):
            left, left_grad = self._kernel_location_gradient_y(kernel.k1, X, Y)
            right, right_grad = self._kernel_location_gradient_y(kernel.k2, X, Y)
            return left * right, left_grad * right + left * right_grad
        if isinstance(kernel, ConstantKernel):
            values = kernel(X, Y)
            return values, np.zeros_like(values)
        if isinstance(kernel, WhiteKernel):
            values = kernel(X, Y)
            return values, np.zeros_like(values)
        if isinstance(kernel, RBF):
            values = kernel(X, Y)
            length_scale = float(np.ravel(kernel.length_scale)[0])
            distances = X[:, [0]] - Y[:, 0][None, :]
            return values, values * distances / length_scale**2
        if isinstance(kernel, RationalQuadratic):
            values = kernel(X, Y)
            length_scale = float(kernel.length_scale)
            alpha = float(kernel.alpha)
            distances = X[:, [0]] - Y[:, 0][None, :]
            base = 1.0 + distances**2 / (2.0 * alpha * length_scale**2)
            return values, values * distances / (length_scale**2 * base)
        raise NotImplementedError(
            "Analytic inducing-location gradients currently support sums and "
            "products of ConstantKernel, RBF, RationalQuadratic, and WhiteKernel."
        )

    def _kernel_inducing_location_derivative(self, kernel, inducing, location_id):
        _, gradient_y = self._kernel_location_gradient_y(kernel, inducing, inducing)
        derivative = np.zeros_like(gradient_y)
        derivative[:, location_id] += gradient_y[:, location_id]
        derivative[location_id, :] -= gradient_y[location_id, :]
        derivative = (derivative + derivative.T) / 2
        return derivative

    def _elbo_and_inducing_gradient(self, X, posterior_w, trial_ids=None):
        if len(X) != 1:
            raise ValueError("Inducing gradients are computed for one trial.")
        if trial_ids is None:
            trial_ids = [0]
        trial_ids = list(trial_ids)
        if len(trial_ids) != 1:
            raise ValueError("trial_ids must identify the single trial.")
        trial_id = trial_ids[0]
        T = X[0].shape[1]
        inducing = self._inducing_points(trial_id, T)
        M = len(inducing)
        times = (np.arange(T) * self.bin_size)[:, None]
        K_uu, K_fu, prior_variances = self._kernel_matrices(trial_id, T)
        K_uu_inv = linalg.inv(K_uu)
        mapping = K_fu @ K_uu_inv
        projected = np.sum(mapping * K_fu, axis=1).reshape((T, self.z_dim))
        residual_unclipped = prior_variances - projected
        residual_mask = (residual_unclipped.reshape(-1) > 0.0).astype(float)
        value = self._elbo(X, posterior_w, trial_ids)
        if not np.isfinite(value):
            return value, np.zeros(M)

        R_inv = np.diag(1.0 / np.diag(self.R_))
        C_R_inv = self.C_.T @ R_inv
        C_R_C = C_R_inv @ self.C_
        diag_C_R_C = np.diag(C_R_C)
        n_latent_times = self.z_dim * T
        n_inducing = self.z_dim * M
        mapping_by_time = mapping.reshape((T, self.z_dim, n_inducing))
        gradient_mapping = np.zeros_like(mapping)
        gradient_residual = np.zeros(n_latent_times)
        gradient_K_uu = np.zeros_like(K_uu)

        for local_id, trial in enumerate(X):
            posterior = posterior_w[local_id]
            mean = posterior["mean"]
            covariance = posterior["cov"]
            Z_mu = (mapping @ mean).reshape((self.z_dim, T), order="F")
            centered = trial - self.d_[:, None] - self.C_ @ Z_mu
            projected_observations = C_R_inv @ centered
            gradient_mapping += np.outer(
                projected_observations.reshape(-1, order="F"),
                mean,
            )
            for time_id in range(T):
                rows = slice(time_id * self.z_dim, (time_id + 1) * self.z_dim)
                gradient_mapping[rows] -= (
                    C_R_C @ mapping_by_time[time_id] @ covariance
                )
                gradient_residual[rows] -= 0.5 * diag_C_R_C
            second_moment = covariance + np.outer(mean, mean)
            gradient_K_uu += 0.5 * (
                K_uu_inv @ second_moment @ K_uu_inv - K_uu_inv
            )

        gradient = np.zeros(M)
        kernel_location_gradients = [
            self._kernel_location_gradient_y(kernel, times, inducing)[1]
            for kernel in self.gp_kernel
        ]
        for location_id in range(M):
            dK_uu = np.zeros_like(K_uu)
            dK_fu = np.zeros_like(K_fu)
            for latent_id, kernel in enumerate(self.gp_kernel):
                inducing_slice = slice(latent_id * M, (latent_id + 1) * M)
                dK_uu[
                    inducing_slice,
                    inducing_slice,
                ] = self._kernel_inducing_location_derivative(
                    kernel, inducing, location_id
                )
                dK_fu[
                    latent_id::self.z_dim,
                    latent_id * M + location_id,
                ] = kernel_location_gradients[latent_id][:, location_id]

            d_mapping = (dK_fu - mapping @ dK_uu) @ K_uu_inv
            d_projected = np.sum(d_mapping * K_fu + mapping * dK_fu, axis=1)
            d_residual = -d_projected * residual_mask
            gradient[location_id] = (
                np.sum(gradient_mapping * d_mapping)
                + gradient_residual @ d_residual
                + np.sum(gradient_K_uu * dK_uu)
            )
        return value, gradient

    def _optimize_inducing_points(self, X):
        optimization_info = []
        for trial_id, trial in enumerate(X):
            T = trial.shape[1]
            initial = self._inducing_points(trial_id, T)[:, 0].copy()
            upper = (T - 1) * self.bin_size
            objective_values = []

            def objective(locations):
                self.inducing_locations_[trial_id] = locations[:, None]
                try:
                    _, posterior = self._variational_e_step(
                        [trial], trial_ids=[trial_id]
                    )
                    value, gradient = self._elbo_and_inducing_gradient(
                        [trial], posterior, trial_ids=[trial_id]
                    )
                    if not np.isfinite(value):
                        return np.inf, np.zeros_like(locations)
                    objective_values.append(float(-value))
                    return -value, -gradient
                except (ValueError, np.linalg.LinAlgError):
                    return np.inf, np.zeros_like(locations)

            result = optimize.minimize(
                objective,
                initial,
                jac=True,
                method="L-BFGS-B",
                bounds=[(0.0, upper)] * len(initial),
                options={
                    "maxiter": self.inducing_update_maxiter,
                    "maxfun": self.inducing_update_maxfun,
                    "ftol": self.inducing_update_ftol,
                    "gtol": self.inducing_update_gtol,
                },
            )
            self.inducing_locations_[trial_id] = np.sort(result.x)[:, None]
            initial_objective = (
                objective_values[0] if objective_values else float("nan")
            )
            optimization_info.append(
                {
                    "trial_id": int(trial_id),
                    "trial_length": int(T),
                    "success": bool(result.success),
                    "status": int(result.status),
                    "message": str(result.message),
                    "iterations": int(result.nit),
                    "function_evaluations": int(result.nfev),
                    "gradient_evaluations": int(result.njev),
                    "initial_objective": initial_objective,
                    "objective": float(result.fun),
                    "objective_improvement": float(
                        initial_objective - result.fun
                    ),
                    "max_abs_gradient": float(np.max(np.abs(result.jac))),
                    "max_location_change": float(
                        np.max(np.abs(result.x - initial))
                    ),
                    "ftol": float(self.inducing_update_ftol),
                    "gtol": float(self.inducing_update_gtol),
                    "maxiter": int(self.inducing_update_maxiter),
                    "maxfun": int(self.inducing_update_maxfun),
                }
            )
        return optimization_info

    def _learn_sparse_gp_params(self, X, posterior_w):
        for kernel in self.gp_kernel:
            if len(kernel.theta) == 0:
                continue
            initial = kernel.theta.copy()

            def objective(theta):
                kernel.theta = theta
                value = self._elbo(X, posterior_w)
                return np.inf if not np.isfinite(value) else -value

            result = optimize.minimize(
                objective,
                initial,
                method="L-BFGS-B",
                bounds=kernel.bounds,
                options={"maxiter": self.gp_update_maxiter},
            )
            kernel.theta = result.x

    def _em(self, X):
        var_floor = self.min_var_frac * np.diag(np.cov(np.hstack(X)))
        iteration_times, e_step_times, inducing_times, lower_bounds = [], [], [], []
        inducing_optimization_info = []
        previous_bound = None
        latent_seqs = None
        with trange(
            self.em_max_iters, desc="Sparse EM iteration", disable=(self.verbose <= 0)
        ) as progress:
            for _ in progress:
                iteration_start = time.perf_counter()
                inducing_start = time.perf_counter()
                if self.optimize_inducing:
                    optimization_info = self._optimize_inducing_points(X)
                else:
                    optimization_info = []
                inducing_optimization_info.append(optimization_info)
                inducing_times.append(time.perf_counter() - inducing_start)
                e_step_start = time.perf_counter()
                latent_seqs, posterior_w = self._variational_e_step(X)
                e_step_times.append(time.perf_counter() - e_step_start)
                self._update_observation_parameters(X, latent_seqs, var_floor)
                if self.notes_["learnKernelParams"]:
                    self._learn_sparse_gp_params(X, posterior_w)
                bound = self._elbo(X, posterior_w)
                lower_bounds.append(bound)
                iteration_times.append(time.perf_counter() - iteration_start)
                delta = np.inf
                if previous_bound is not None:
                    delta = (bound - previous_bound) / max(1.0, abs(previous_bound))
                if previous_bound is not None and 0 <= delta < self.em_tol:
                    break
                if previous_bound is not None and bound < previous_bound:
                    warnings.warn("Sparse GPFA ELBO decreased during fitting.")
                previous_bound = bound
        latent_seqs, _ = self._variational_e_step(X)
        self.fit_info_ = {
            "iteration_time": iteration_times,
            "e_step_time": e_step_times,
            "inducing_optimization_time": inducing_times,
            "inducing_optimization_info": inducing_optimization_info,
            "lower_bounds": lower_bounds,
            "log_likelihoods": lower_bounds,
        }
        return latent_seqs

    def predict_latent_means(self, X, target_times):
        _, posterior_w = self._variational_e_step(X)
        predictions = []
        for trial_id, times in enumerate(target_times):
            T = X[trial_id].shape[1]
            _, mapping, _ = self._mapping_and_residual(trial_id, T, times)
            mean = mapping @ posterior_w[trial_id]["mean"]
            predictions.append(mean.reshape((self.z_dim, len(times)), order="F"))
        return predictions

    def _infer_latents(self, X, get_ll=True):
        latent_seqs, posterior_w = self._variational_e_step(X)
        if get_ll:
            return latent_seqs, self._elbo(X, posterior_w)
        return latent_seqs
