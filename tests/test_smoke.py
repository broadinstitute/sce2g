from click.testing import CliRunner

import sce2g
from sce2g import cli


def test_import():
    assert sce2g.__version__
    assert sce2g.model.__doc__


def test_cli_help():
    result = CliRunner().invoke(cli.main, ["--help"])
    assert result.exit_code == 0
