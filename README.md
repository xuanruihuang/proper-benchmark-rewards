# Program Search Optimizes the Evaluator

Code and preregistration documents for

> Xuanrui Huang. *Program Search Optimizes the Evaluator: Benchmark Scores Must Be Proper Before They Serve as Rewards.* Preprint, 2026.

The paper shows that the primary metric of the Open Problems single-cell RNA-seq denoising task omits the depth rescaling that molecular cross-validation requires, so its optimum is the truth shrunk toward zero; that the gains LLM-guided program-search systems report on it are mostly this shrinkage; that changing only the reward moves the search toward the truth; and it gives four checks for whether a benchmark score can serve as a reward.

## Layout

- `code/` — every script behind the numbers, tables and figures. Scripts are numbered in the order they were written; each starts with a docstring that says what it computes, which preregistration item it serves and how to run it. `opd.py` holds the shared data loading, splitting and criteria (primary metric, U1, U2); `methods.py` wraps the expert methods and the released programs of the audited systems. Subfolders: `bi/` batch integration, `ccc/` cell-cell communication, `sld/` the SLDBench negative control.
- `preregistration/` — the preregistration documents exactly as committed before the computations they specify (in Chinese, the working language of the project). Table 5 of the paper lists them with their dates; the full commit history will be released with the published version.
  - `openproblems_denoise_prereg.md`, `openproblems_denoise_prereg_addendum.md`: preregistration and addendum one (2026-11-22).
  - `openproblems_denoise_icml_plan.md`: addenda two to six and the implementation details (2026-12-05 to 2026-12-11).
  - `openproblems_denoise_census.md`, section 6: the analysis part of addendum four.
  - `openproblems_denoise_prereg_e7c.md`: addendum seven (2026-12-15).
  - `openproblems_denoise_prereg_limits.md`: addenda eight to ten and their recorded deviations (2026-12-15 to 2026-12-19).

## Running

The analyses ran on Linux servers with Python 3.10; the root directory is set by the environment variable `OPD_ROOT`. Data come from the Open Problems denoising task (CELLxGENE Census datasets and the v1.0.0 datasets; `code/10_v1_data.py` downloads the latter) and are not redistributed here. The released programs of the audited systems are taken from their public repositories; Aster's program is transcribed from its paper's appendix (`code/aster_transcribed.py`). Server host names and ports in the run scripts have been replaced by placeholders.

## License

MIT, see `LICENSE`. Third-party programs keep their own licenses.
