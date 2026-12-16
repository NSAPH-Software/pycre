# pyCRE 0.0.2

## Fixed
- Make `pycre` an importable package: add `pycre/__init__.py` and use
  package-relative imports. The 0.0.1 distribution on PyPI contained no
  modules, so `pip install pycre` followed by `import pycre` failed.
- Declare runtime dependencies (`install_requires`), fix the project URL and
  the license classifier.
- README usage example: `model.plot()` -> `model.visualize()`.

# pyCRE (Development)

## Added
- Causal Rule Ensemble algorithm (see [Bargagli-Stoffi et al. (2023)]
(https://arxiv.org/abs/2009.09036))
- New Uncertainty Quantification for estimation (i.e., bootstrapping)
- New Splitting Criteria for Rules Generation ("het")
- New `maxrules` filtering for Rules Generation

## Changed
- Stability Selection with error controll (t_ss, pfer) -> 
Standard Stability Selection (tss, alphas)

## Removed
- 
