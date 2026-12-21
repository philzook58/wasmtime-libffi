from pathlib import Path
import runpy
import sys
import unittest


@unittest.skipUnless(sys.implementation.name == "cpython", "requires CPython")
class CPythonAPI(unittest.TestCase):
    def test_live_tuple(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "cpython_tuple.py"
        first_item = runpy.run_path(str(example))["first_item"]

        marker = object()
        self.assertIs(first_item((marker, object())), marker)
        self.assertIsNone(first_item(()))
