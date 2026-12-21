"""Aster's discovered single-cell denoising program, TRANSCRIBED by hand from the arXiv PDF
(arXiv 2602.07040, Appendix A "Single-Cell Denoising Program", pages 11-12; pdftotext -layout of
https://arxiv.org/pdf/2602.07040 fetched 2026-11-22). No code repository is published.
Only changes: typographic quotes -> ASCII quotes; indentation restored from the layout; unused imports
dropped. Logic and constants are as printed.
"""
import numpy as np
import graphtools
import scprep


def magic_denoise(X, knn=5, t=3, n_pca=100, solver="approximate", decay=1, knn_max=None,
                  random_state=None, n_jobs=1, verbose=False):
    if knn_max is None:
        knn_max = knn * 3

    raw_counts = scprep.utils.toarray(X).astype(np.float64)
    libsize = raw_counts.sum(axis=1)
    libsize[libsize == 0] = 1.0

    # Freeman-Tukey VST: sqrt(x) + sqrt(x+1) for Poisson stabilization
    X_work = np.sqrt(raw_counts) + np.sqrt(raw_counts + 1.0)
    # Reversed normalization anchor: normalize on VST space to unit scale
    X_work = scprep.normalize.library_size_normalize(X_work, rescale=1)
    # Log-stabilization suppresses outliers, improving k-NN graph quality
    X_work = np.log1p(X_work)

    graph = graphtools.Graph(
        X_work,
        n_pca=n_pca if X_work.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )

    diff_op = graph.diff_op

    if solver == "approximate":
        data = graph.data_nu
    else:
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    data_orig = scprep.utils.toarray(data)

    # Multi-scale Diffusion: aggregate multiple scales via harmonic weightings
    diffusion_states = []
    curr = data_orig.copy()
    for _ in range(t):
        curr = diff_op.dot(curr)
        diffusion_states.append(curr.copy())

    if len(diffusion_states) > 0:
        weights = 1.0 / np.arange(1, len(diffusion_states) + 1)
        weights /= weights.sum()
        data_imputed = np.tensordot(weights, np.array(diffusion_states), axes=(0, 0))

        # Adaptive Blending: Residual connection to preserve individual cell signals
        diff_dist = np.linalg.norm(data_imputed - data_orig, axis=1) + 1e-12
        orig_norm = np.linalg.norm(data_orig, axis=1) + 1e-12
        alpha_cell = 0.70 + 0.25 * np.clip(diff_dist / (diff_dist + orig_norm), 0, 1)
        data_imputed = alpha_cell[:, None] * data_imputed + (1.0 - alpha_cell[:, None]) * data_orig
    else:
        data_imputed = data_orig

    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # Inverse Transformation Chain: log1p -> VST -> Library Size
    data_imputed = np.expm1(np.maximum(data_imputed, 0))
    data_imputed = np.square(data_imputed * 0.5)  # Inverse FT VST approx
    data_imputed = scprep.utils.matrix_vector_elementwise_multiply(data_imputed, libsize, axis=0)

    # Poisson-targeted non-linear noise floor contraction
    if data_imputed.any():
        med_lib = np.median(libsize)
        depth_factor = libsize / med_lib

        # Depth-aware exponent: more aggressive on low-depth cells prone to noise
        dyn_exp = (2.1 - 0.4 * np.clip(depth_factor, 0, 1.2))[:, None]
        thr = 0.14 * depth_factor[:, None]

        # Smoothly contract values below the threshold instead of hard zeroing
        data_imputed = np.where(
            data_imputed < thr,
            np.power(np.maximum(data_imputed, 0), dyn_exp),
            data_imputed
        )

    return data_imputed
