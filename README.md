# StructureBoost

StructureBoost is a package to do Gradient Boosting in a manner that exploits the **structure** of categorical variables.

Have you ever used "US state" as a variable in a prediction problem and thought "Why can't my algorithm use the geography of the states to make better predictions?"

Or you've used the month of the year as a predictor, but noticed that January should border December the same way that June borders July. (or hour of the day, or day of the week)

StructureBoost can help.  Read the documentation and references below.  Or dive into some [examples](https://github.com/numeristical/structureboost/tree/master/examples)

## Video Lectures

There are some explanatory videos on the [Numeristical Youtube Channel](https://www.youtube.com/channel/UCfsbASar8nsLs4NbhQwuaVg)


## Documentation
[Read the Docs](https://structureboost.readthedocs.io/)

## References:

Lucena, B. "Exploiting Categorical Structure with Tree-Based Methods. Proceedings of the Twenty Third International Conference on Artificial Intelligence and Statistics, PMLR 108:2949-2958, 2020. [http://proceedings.mlr.press/v108/lucena20a/lucena20a.pdf](http://proceedings.mlr.press/v108/lucena20a/lucena20a.pdf)

Lucena, B. "StructureBoost: Efficient Gradient Boosting for Structured Categorical Variables." [https://arxiv.org/abs/2007.04446](https://arxiv.org/abs/2007.04446)

## Development

The compiled modules are generated from the Cython sources (`structureboost/*.pyx`) at build time, so a C compiler is needed to build from source.

```bash
pip install .            # build and install
pytest                   # run the test suite against the installed package
python -m build          # build an sdist and wheel into dist/
```

Run `pytest` rather than `python -m pytest`: the latter puts the repository root on the import path, so the uncompiled `structureboost/` source folder would shadow the installed package.

### Releasing

Releases are built and published by GitHub Actions (`.github/workflows/release.yml`); nothing is uploaded from a local machine.

1. Update `__version__` in `structureboost/__init__.py` and merge to `master`.
2. Tag the merged commit and push the tag:
   ```bash
   git tag v0.8.0
   git push origin v0.8.0
   ```
3. The workflow checks that the tag matches `__version__`, builds and tests wheels for Linux, macOS and Windows (Python 3.10–3.14), uploads them to PyPI via trusted publishing, and creates a GitHub Release.

To test the wheel builds without publishing, run the `release` workflow by hand from the Actions tab.
