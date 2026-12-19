"""VME-GMETV baseline (Selesnick-style GMETV after VME), copied from src/eog_clean/paper_methods.py."""
import numpy as np


def difference_adjoint(values):
    """D.T @ values for forward differences with nonperiodic boundaries."""
    return np.concatenate([-values[:1], values[:-1] - values[1:], values[-1:]])


def gmetv(signal, regularization=0.5, gamma=0.8, tolerance=1e-6, maximum=300):
    """Selesnick et al. 2020, Algorithm 3, equations 62a–c, C=cI.

    B=cD, c²=gamma/(4*lambda), so lambda*||B||² < gamma < 1.
    Inner L1 problem is exactly soft thresholding; classical TV uses Condat.
    This diagonal-C member is an adaptation, not the ocular paper's unknown B.
    """
    try:
        from condat_tv import tv_denoise
    except ModuleNotFoundError:  # same exact Condat (2013) algorithm, in-repo (super_frontal_v3/tv.py)
        import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); from tv import tv1d as tv_denoise

    if regularization <= 0 or not 0 <= gamma < 1:
        raise ValueError("Require lambda>0 and 0<=gamma<1 for convexity")
    y = np.ascontiguousarray(signal, dtype=np.float64)
    estimate = tv_denoise(y, regularization)
    coefficient = gamma / (4 * regularization)
    if gamma == 0:
        return estimate, {"iterations": 1, "converged": True, "convexity_bound": 0.0}
    for iteration in range(maximum):
        gradient = np.diff(estimate)
        inner = np.sign(gradient) * np.maximum(np.abs(gradient) - 1 / coefficient, 0)
        perturbation = coefficient * difference_adjoint(gradient - inner)
        updated = tv_denoise(
            np.ascontiguousarray(y + regularization * perturbation), regularization
        )
        difference = np.linalg.norm(updated - estimate) / max(np.linalg.norm(estimate), 1e-12)
        estimate = updated
        if difference < tolerance:
            break
    return estimate, {
        "iterations": iteration + 1,
        "converged": bool(difference < tolerance),
        "convexity_bound": gamma,
    }


def vme_gmetv(signal, fs=200, config=None):
    from pysdkit import VME

    config = config or {}
    original = np.asarray(signal, float)
    scale = max(float(np.sqrt(np.mean(original**2))), 1e-12)
    alpha = float(config.get("alpha", 20000))
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("VME alpha must be positive and finite")
    maximum = int(config.get("max_iter", 300))
    if maximum < 2:
        raise ValueError("VME needs at least two iterations")
    solver = VME(
        alpha=alpha,
        omega_init=config.get("omega_init", 0),
        fs=fs,
        tau=0,
        tol=config.get("tol", 1e-7),
        max_iter=maximum,
    )
    mode = solver.fit_transform(original / scale)
    artifact, evidence = gmetv(
        mode, regularization=config.get("lambda", 0.5), gamma=config.get("gamma", 0.8)
    )
    if not np.isfinite(artifact).all():
        raise ValueError("VME–GMETV produced nonfinite artifact")
    return original - artifact * scale, {
        "modes": mode[None] * scale,
        "residual": original - mode * scale,
        "centers_hz": np.array([solver.omega * fs]),
        "vme_iterations": solver.n_iter,
        "vme_iteration_cap_reached": solver.n_iter >= maximum - 1,
        "resolved_settings": dict(
            alpha=alpha,
            omega_init=config.get("omega_init", 0),
            tol=config.get("tol", 1e-7),
            max_iter=maximum,
            regularization=config.get("lambda", 0.5),
            gamma=config.get("gamma", 0.8),
        ),
        **evidence,
    }
