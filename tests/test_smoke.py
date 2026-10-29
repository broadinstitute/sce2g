from click.testing import CliRunner

import sce2g
from sce2g import cli


def test_import():
    assert sce2g.__version__
    assert sce2g.model.__doc__


def test_cli_help():
    result = CliRunner().invoke(cli.main, ["--help"])
    assert result.exit_code == 0


def test_train_is_lazy_submodule():
    assert sce2g.train.fit


def test_listed_submodules_import():
    import sce2g.abc

    for package in (sce2g, sce2g.abc):
        for name in package._SUBMODULES:
            assert getattr(package, name).__name__ == f"{package.__name__}.{name}"


def test_unknown_model_names_directory_and_available(tmp_path, monkeypatch):
    import pytest

    from sce2g import model

    (tmp_path / "models" / "my_model").mkdir(parents=True)
    monkeypatch.setenv("SCE2G_DATA", str(tmp_path))
    with pytest.raises(ValueError, match=r"'nope'.*models; available: my_model"):
        model.Model.load("nope")
