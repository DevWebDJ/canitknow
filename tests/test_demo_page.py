"""The demo page embeds the example cases. Keep it in step with the package."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "build_demo.py"

pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="demo page is not part of this install")


def test_demo_page_has_the_same_examples_as_the_package():
    spec = importlib.util.spec_from_file_location("build_demo", SCRIPT)
    build_demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_demo)
    assert build_demo.embedded() == build_demo.packaged(), "run: python scripts/build_demo.py"


def test_demo_examples_use_flat_situations_the_page_can_toggle():
    from canitknow import builtin
    from canitknow.casefile import builtin_names
    for name in builtin_names():
        for case in builtin(name).cases:
            assert all(not isinstance(v, dict) for v in case["situation"].values()), name
