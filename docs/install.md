# Installation

```bash
pixi install            # from a clone: the default environment has scanpy and snapatac2
pip install sce2g       # or with uv; extras: hic, sc (scanpy), train (scikit-learn), plot
```

sce2g calls peaks with MACS3 3.1 (through abc-model). snapatac2 requires `macs3<3.1`, although
it works with 3.1 (`snap.tl.macs3` included). The pixi environment overrides that requirement
(`[pypi-options.dependency-overrides]` in `pixi.toml`). With uv, add the same override:

```toml
[tool.uv]
override-dependencies = ["macs3>=3.1"]
```

pip cannot override it, so snapatac2 and sce2g cannot be installed together with pip.
