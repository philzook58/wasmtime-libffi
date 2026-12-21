"""Read a live tuple from trusted Wasm in the main CPython interpreter."""

import ctypes as c
import sys

import wasmtime
from wasmtime_libffi import bind


def first_item(items: tuple) -> object:
    """Return the tuple's first object, or None for an empty tuple."""
    if sys.implementation.name != "cpython":
        raise RuntimeError("this example requires CPython")
    if type(items) is not tuple:
        raise TypeError("expected a tuple")

    signatures = (
        ("PyGILState_Ensure", [], c.c_int),
        ("PyGILState_Release", [c.c_int], None),
        ("PyTuple_Size", [c.c_void_p], c.c_ssize_t),
        ("PyTuple_GetItem", [c.c_void_p, c.c_ssize_t], c.c_void_p),
    )
    # Use a fresh, default store. This guest code runs synchronously without
    # fuel or epoch interruption between acquiring and releasing the GIL.
    with wasmtime.Store() as store:
        imports = []
        for name, args, result in signatures:
            function = c.pythonapi[name]  # A fresh ctypes wrapper for this signature.
            function.argtypes = args
            function.restype = result
            imports.append(bind(store, function))

        module = wasmtime.Module(store.engine, """
            (module
              (import "python" "PyGILState_Ensure" (func $ensure (result i32)))
              (import "python" "PyGILState_Release" (func $release (param i32)))
              (import "python" "PyTuple_Size" (func $size (param i64) (result i64)))
              (import "python" "PyTuple_GetItem" (func $get (param i64 i64) (result i64)))
              (func (export "first_item") (param $tuple i64) (result i64)
                (local $state i32)
                (local $item i64)
                (local.set $state (call $ensure))
                (if (i64.ne (call $size (local.get $tuple)) (i64.const 0))
                  (then (local.set $item (call $get (local.get $tuple) (i64.const 0)))))
                (call $release (local.get $state))
                (local.get $item)))
        """)
        instance = wasmtime.Instance(store, module, imports)
        address = instance.exports(store)["first_item"](store, id(items))

    # CPython's id is the object's address. GetItem borrows its result from
    # items, which remains alive while ctypes reads it into a Python reference.
    return c.cast(address, c.py_object).value if address else None


if __name__ == "__main__":
    items = ({"message": "hello from CPython"}, "another item")
    result = first_item(items)
    assert result is items[0]
    print(result)
