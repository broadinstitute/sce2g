"""Sphinx configuration."""

import os
from importlib.metadata import version as _version

project = "abc-model"
author = "abc-model contributors"
copyright = "2026, abc-model contributors"
release = _version("abc-model")
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
]

myst_enable_extensions = ["amsmath", "colon_fence", "dollarmath"]
nb_execution_mode = os.environ.get("ABCMODEL_DOCS_EXECUTE", "off")
nb_execution_timeout = 600

autosummary_generate = True
autodoc_typehints = "description"
autodoc_member_order = "bysource"
napoleon_google_docstring = False
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "**.ipynb_checkpoints"]

html_theme = "sphinx_book_theme"
html_title = "abc-model"
html_static_path = ["_static"]
html_theme_options = {"show_toc_level": 2}
