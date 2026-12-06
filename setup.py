"""Build configuration for the compiled extensions of structureboost.

All project metadata lives in pyproject.toml; this file only declares the
Cython extension modules, which are compiled from the .pyx sources at build
time.
"""

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup

MODULES = [
    "graphs",
    "structure_dt",
    "structure_dt_multi",
    "structure_gb",
    "structure_gb_multi",
    "pdf_discrete",
    "pdf_group",
    "pdf_set",
    "pdf_conformal",
    "prob_regr_unit",
    "prob_regressor",
    "coarsage",
]

extensions = [
    Extension(
        f"structureboost.{name}",
        [f"structureboost/{name}.pyx"],
        include_dirs=[numpy.get_include()],
        define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
    )
    for name in MODULES
]

setup(
    ext_modules=cythonize(
        extensions,
        compiler_directives={"language_level": "3"},
    ),
)
