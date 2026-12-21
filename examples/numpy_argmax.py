"""Call a bound NumPy method on its existing array from trusted Wasm."""

import ctypes as c
from inspect import isbuiltin
from statistics import median
import sys
from timeit import repeat

import wasmtime
from wasmtime_libffi import bind


def make_caller(store):
    """Build a no-argument caller for a default store in the main CPython interpreter."""
    if sys.implementation.name != "cpython":
        raise RuntimeError("this example requires CPython")

    signatures = (
        ("PyGILState_Ensure", [], c.c_int),
        ("PyGILState_Release", [c.c_int], None),
        ("PyObject_CallNoArgs", [c.c_void_p], c.c_void_p),
        ("Py_DecRef", [c.c_void_p], None),
        ("PyErr_GetRaisedException", [], c.c_void_p),
    )
    functions = {}
    for name, args, result in signatures:
        function = c.pythonapi[name]
        function.argtypes = args
        function.restype = result
        functions[name] = function

    # The default store keeps the GIL scope synchronous and free of fuel or
    # epoch interruption. Each intermediate result owns a reference to drop.
    module = wasmtime.Module(store.engine, """
        (module
          (import "python" "PyGILState_Ensure" (func $ensure (result i32)))
          (import "python" "PyGILState_Release" (func $release (param i32)))
          (import "python" "PyObject_CallNoArgs" (func $call (param i64) (result i64)))
          (import "python" "Py_DecRef" (func $decref (param i64)))
          (import "python" "PyErr_GetRaisedException" (func $take_error (result i64)))
          (func (export "invoke") (param $callable i64) (param $count i32) (result i64 i64)
            (local $state i32)
            (local $value i64)
            (local $error i64)
            (local.set $state (call $ensure))
            (block $done
              (loop $again
                (local.set $value (call $call (local.get $callable)))
                (if (i64.eqz (local.get $value))
                  (then (local.set $error (call $take_error)) (br $done)))
                (local.set $count (i32.sub (local.get $count) (i32.const 1)))
                (br_if $done (i32.eqz (local.get $count)))
                (call $decref (local.get $value))
                (br $again)))
            (call $release (local.get $state))
            (local.get $value)
            (local.get $error)))
    """)
    instance = wasmtime.Instance(store, module, [bind(store, f) for f in functions.values()])
    invoke = instance.exports(store)["invoke"]
    decref = functions["Py_DecRef"]

    def call(function, count=1):
        if not 0 < count < 2**31:
            raise ValueError("count must be a positive i32")
        address, error = invoke(store, id(function), count)
        pointer = address or error
        if not pointer:
            raise RuntimeError("CPython returned NULL without setting an exception")
        try:
            value = c.cast(pointer, c.py_object).value
        finally:
            decref(pointer)
        if error:
            raise value
        return value

    return call


def main():
    import numpy as np

    print(f"CPython {sys.version.split()[0]}, NumPy {np.__version__}")
    batch = 1_000
    with wasmtime.Store() as store:
        call = make_caller(store)
        for size in (16, 131_072):
            array = np.arange(size, dtype=np.float64)
            argmax = array.argmax
            assert isbuiltin(argmax)
            assert argmax() == call(argmax) == call(argmax, batch) == size - 1

            def python_loop():
                for _ in range(batch):
                    result = argmax()
                return result

            print(f"\n{size:,} float64 elements")
            cases = (
                ("Python single", argmax, batch, 1),
                ("Wasm single", lambda: call(argmax), batch, 1),
                ("Python loop", python_loop, 5, batch),
                ("Wasm loop", lambda: call(argmax, batch), 5, batch),
            )
            for label, run, runs, calls in cases:
                elapsed = median(repeat(run, number=runs, repeat=7))
                print(f"{label:14} {elapsed * 1e9 / (runs * calls):9.1f} ns/call")


if __name__ == "__main__":
    main()
