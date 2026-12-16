"""Application notebooks are committed without outputs so the repository stays small and diffs stay readable.
Text-only tutorial notebooks under `examples/tutorial/` keep plain-text outputs so printed tables read on GitHub."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ALL_NOTEBOOKS = sorted(path for path in ROOT.glob("examples/**/*.ipynb") if ".ipynb_checkpoints" not in path.parts)
TUTORIAL_NOTEBOOKS = [path for path in ALL_NOTEBOOKS if path.is_relative_to(ROOT / "examples/tutorial")]
APP_NOTEBOOKS = [path for path in ALL_NOTEBOOKS if not path.is_relative_to(ROOT / "examples/tutorial")]


@pytest.mark.parametrize("notebook", APP_NOTEBOOKS, ids=lambda path: str(path.relative_to(ROOT)))
def test_notebook_has_no_outputs(notebook):
    cells = json.loads(notebook.read_text())["cells"]
    dirty = [index for index, cell in enumerate(cells)
             if cell["cell_type"] == "code" and (cell["outputs"] or cell["execution_count"] is not None)]
    assert not dirty, f"cells with outputs: {dirty}; strip them with nbstripout or `jupyter nbconvert --clear-output`"


@pytest.mark.parametrize("notebook", TUTORIAL_NOTEBOOKS, ids=lambda path: str(path.relative_to(ROOT)))
def test_tutorial_notebook_has_only_text_outputs(notebook):
    cells = json.loads(notebook.read_text())["cells"]
    bad = []
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        for output in cell["outputs"]:
            if output.get("output_type") == "error" or output.get("name") == "stderr":
                bad.append((index, "error/stderr"))
            data = output.get("data", {})
            non_text = [mime for mime in data if mime != "text/plain"]
            if non_text:
                bad.append((index, non_text))
    assert not bad, f"tutorial notebook contains non-text or error outputs: {bad}"
