"""Test that analysis can be used without the rest of the workbench."""

import re
from pathlib import Path

from ema_workbench import analysis


def test_analysis_only_depends_on_util():
    pattern = re.compile(r"^\s*(?:from|import) (?:\.\.|ema_workbench\.?)(\w*)", re.M)
    for path in Path(analysis.__file__).parent.glob("*.py"):
        imported = set(pattern.findall(path.read_text(encoding="utf-8")))
        assert imported <= {"analysis", "util"}, path.name
