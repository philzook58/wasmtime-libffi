from pathlib import Path
import runpy
import sys
import unittest

import wasmtime


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@unittest.skipUnless(sys.implementation.name == "cpython", "requires CPython")
class CPythonAPI(unittest.TestCase):
    def test_live_tuple(self):
        first_item = runpy.run_path(str(EXAMPLES / "cpython_tuple.py"))["first_item"]

        marker = object()
        self.assertIs(first_item((marker, object())), marker)
        self.assertIsNone(first_item(()))

    def test_call_native_python_method(self):
        make_caller = runpy.run_path(str(EXAMPLES / "numpy_argmax.py"))["make_caller"]

        with wasmtime.Store() as store:
            call = make_caller(store)
            marker = object()
            items = [marker] * 3
            self.assertIs(call(items.pop, 3), marker)
            self.assertEqual(items, [])
            with self.assertRaisesRegex(IndexError, "pop from empty list"):
                call([marker].pop, 2)
            self.assertIs(call([marker].pop), marker)
