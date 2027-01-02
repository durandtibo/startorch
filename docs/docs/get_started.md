# Get Started

It is highly recommended to install in
a [virtual environment](https://packaging.python.org/guides/installing-using-pip-and-virtual-environments/)
to keep your system in order.

## Installing with `pip` (recommended)

The following command installs the latest version of the library:

```shell
pip install startorch
```

To make the package as slim as possible, only the packages required to use `startorch` are
installed.
It is possible to install all the optional dependencies by running the following command:

```shell
pip install 'startorch[matplotlib,arrow]'
```

The `arrow` extra is only needed to write Parquet or Arrow files with `startorch.data.write_shards`.
This command also installs the optional packages used by `startorch.plot`: `matplotlib` and `numpy`,
and `pyarrow`.
It is also possible to install the optional packages manually or to select the packages to install.
In the following example, only matplotlib is installed:

```shell
pip install startorch matplotlib
```

## Installing from source

`startorch` requires Python 3.11 or later and uses [`uv`](https://docs.astral.sh/uv/) to manage
the dependencies.

```shell
git clone git@github.com:durandtibo/startorch.git
cd startorch
uv sync --all-extras
```

`uv sync` creates the virtual environment `.venv` with the library and the development tools.
Test the installation with:

```shell
uv run pytest tests/unit tests/integration
```

The documentation tools and the notebook tools are in the dependency groups `docs` and
`notebooks`:

```shell
uv sync --all-extras --group docs --group notebooks
uv run inv doc.serve       # preview the documentation
uv run inv test.doctest    # run the examples of the docstrings and of the Markdown files
uv run inv test.notebooks  # run the notebooks
```

## Check the installation

```shell
python -c "import startorch; print(startorch.__version__)"
```
