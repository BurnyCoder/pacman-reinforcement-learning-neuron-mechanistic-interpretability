"""Every marked number and table in README, reports, paper and docs is one that `pacneuron.report` generates.

Local: parses the `<!--n:key-->value<!--/n-->` inline markers and `<!-- BEGIN:key -->...<!-- END:key -->` blocks.
Global: guards the rule "no hand-typed result numbers" (AGENTS.md): a marker whose key the report does not produce
would never be refreshed, so its value could silently go stale.
"""

import json
import re

from pacneuron.config import RESULTS_DIR
from pacneuron.report import _targets

INLINE = re.compile(r"<!--n:(.+?)-->")  # key of each inline marker
BEGIN = re.compile(r"<!-- BEGIN:(\S+) -->")  # key of each block opening
END = re.compile(r"<!-- END:(\S+) -->")  # key of each block closing
BLOCK = re.compile(r"<!-- BEGIN:(\S+) -->(.*?)<!-- END:(\S+) -->", re.S)  # whole block, body in group 2


def _docs():
    """(file name, text) of every document the report rewrites."""
    return [(p.name, p.read_text(encoding="utf-8")) for p in _targets() if p.exists()]


def test_inline_markers_have_generated_values():
    # report_numbers.json is written by the report phase: it holds exactly the inline values it generates
    nums = json.loads((RESULTS_DIR / "report_numbers.json").read_text(encoding="utf-8"))
    missing = sorted({(name, k) for name, text in _docs() for k in INLINE.findall(text) if k not in nums})
    assert not missing, f"inline markers with no generated value: {missing}"


def test_blocks_are_paired_and_filled():
    for name, text in _docs():
        assert BEGIN.findall(text) == END.findall(text), f"{name}: unmatched BEGIN/END markers"
        for key, body, end in BLOCK.findall(text):
            assert key == end, f"{name}: block {key} closed by {end}"
            assert body.strip(), f"{name}: block {key} is empty (run `--phase report`)"
