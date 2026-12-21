"""Call a native PyTorch method on a Wasm-backed tensor from inside Wasm."""

import argparse
import ctypes as c
from inspect import isbuiltin
import sys

import wasmtime
from wasmtime_libffi import bind


TENSOR_WAT = """
    (module
      (import "python" "PyGILState_Ensure" (func $ensure (result i32)))
      (import "python" "PyGILState_Release" (func $release (param i32)))
      (import "python" "PyObject_CallOneArg" (func $call (param i64 i64) (result i64)))
      (import "python" "Py_DecRef" (func $decref (param i64)))
      (import "python" "PyErr_GetRaisedException" (func $take_error (result i64)))
      (memory (export "memory") 1 1)
      (func (export "scale") (param $ptr i32) (param $count i32) (param $factor f32)
        (block $done
          (loop $next
            (br_if $done (i32.eqz (local.get $count)))
            (f32.store (local.get $ptr)
              (f32.mul (f32.load (local.get $ptr)) (local.get $factor)))
            (local.set $ptr (i32.add (local.get $ptr) (i32.const 4)))
            (local.set $count (i32.sub (local.get $count) (i32.const 1)))
            (br $next))))
      (func (export "call_and_read") (param $method i64) (param $arg i64)
                                    (param $ptr i32) (result f32 i64)
        (local $state i32)
        (local $result i64)
        (local $error i64)
        (local.set $state (call $ensure))
        (local.set $result (call $call (local.get $method) (local.get $arg)))
        (if (i64.eqz (local.get $result))
          (then (local.set $error (call $take_error)))
          (else (call $decref (local.get $result))))
        (call $release (local.get $state))
        (if (result f32) (i64.eqz (local.get $result))
          (then (f32.const 0))
          (else (f32.load (local.get $ptr))))
        (local.get $error)))
"""


def instantiate(store):
    """Use a default store and the main CPython interpreter for this trusted guest."""
    if sys.implementation.name != "cpython":
        raise RuntimeError("this example requires CPython")

    signatures = (
        ("PyGILState_Ensure", [], c.c_int),
        ("PyGILState_Release", [c.c_int], None),
        ("PyObject_CallOneArg", [c.c_void_p, c.c_void_p], c.c_void_p),
        ("Py_DecRef", [c.c_void_p], None),
        ("PyErr_GetRaisedException", [], c.c_void_p),
    )
    functions = {}
    for name, args, result in signatures:
        function = c.pythonapi[name]
        function.argtypes = args
        function.restype = result
        functions[name] = function

    module = wasmtime.Module(store.engine, TENSOR_WAT)
    imports = [bind(store, function) for function in functions.values()]
    exports = wasmtime.Instance(store, module, imports).exports(store)
    invoke = exports["call_and_read"]
    decref = functions["Py_DecRef"]

    def call_and_read(method, arg, offset):
        value, error = invoke(store, id(method), id(arg), offset)
        if error:
            try:
                raise c.cast(error, c.py_object).value
            finally:
                decref(error)
        return value

    return exports, call_and_read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    options = parser.parse_args()

    import torch

    if options.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires a CUDA-enabled PyTorch installation and a GPU")

    with wasmtime.Store() as store:
        exports, call_and_read = instantiate(store)

        # Use an aligned subrange of the fixed-size Wasm memory.
        count = 4
        offset = 16
        buffer = exports["memory"].get_buffer_ptr(store, size=count * 4, offset=offset)
        tensor = torch.frombuffer(buffer, dtype=torch.float32)
        tensor.copy_(torch.tensor([1, 2, 3, 4], dtype=torch.float32))

        scale = exports["scale"]
        scale(store, offset, count, 2.0)
        torch.testing.assert_close(tensor, torch.tensor([2., 4., 6., 8.]))

        # On CPU, .to() returns the existing view. On CUDA it makes a copy.
        updated = tensor.to(options.device)
        add = updated.add_
        assert isbuiltin(add)
        first = call_and_read(add, 1, offset)
        if options.device == "cuda":
            assert first == 2.0  # The in-place add ran on the CUDA copy.
            tensor.copy_(updated)
        else:
            assert first == 3.0  # This value came from a Wasm f32.load.
        print(f"Wasm loaded {first} after calling PyTorch add_ on {options.device}")

        scale(store, offset, count, 3.0)
        torch.testing.assert_close(tensor, torch.tensor([9., 15., 21., 27.]))
        print(f"{options.device}: {tensor.tolist()}")
        del add, updated, tensor, buffer  # Release the views before closing the store.


if __name__ == "__main__":
    main()
