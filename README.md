# wasmtime-libffi

This is vibe-coded obviously. Your mileage may vary

Expose a native C function to Wasm using its existing `ctypes` signature. The
bridge prepares the call once with libffi. The native callback then calls the
C function directly on each invocation.

```python
import ctypes
import ctypes.util

import wasmtime
from wasmtime_libffi import bind

libc = ctypes.CDLL(ctypes.util.find_library("c"))  # On Linux
absolute = libc.abs
absolute.argtypes = [ctypes.c_int]
absolute.restype = ctypes.c_int

store = wasmtime.Store()
module = wasmtime.Module(store.engine, """
(module
  (import "c" "abs" (func $abs (param i32) (result i32)))
  (func (export "absolute") (param i32) (result i32)
    local.get 0
    call $abs))
""")
instance = wasmtime.Instance(store, module, [bind(store, absolute)])
assert instance.exports(store)["absolute"](store, -7) == 7
```

`bind_address(store, address, argtypes, restype, keepalive=owner)` accepts an
address from another FFI, including CFFI. `argtypes` and `restype` use `ctypes`
types. Pass the library object as `keepalive` when it owns the native address.
`bind` retains its `ctypes` function automatically for the lifetime of the
Wasmtime import. Set `restype = None` for a C function returning `void`.
When the address points to a `CFUNCTYPE` wrapper around a Python function,
calling that address still runs Python.

The prototype supports fixed signatures of up to 32 arguments using the host's
default C calling convention. Integers up to 32 bits and booleans use `i32`,
64-bit integers and host pointers use `i64`, and floating-point values use
`f32` or `f64`. A pointer denotes a native address. Bind pointer-taking
functions only in trusted Wasm that respects the pointer's type, ownership and
lifetime. Strings, variadic calls, structs by value, callbacks and translation
from Wasm memory offsets are outside the current interface. The adapter also
skips Python-side `ctypes` conversions and `errcheck` hooks.

## Call the CPython C API

Run `python examples/cpython_tuple.py` to have Wasm fetch the first object from
a live Python tuple. The [example](examples/cpython_tuple.py) uses `bind` with
symbols from `ctypes.pythonapi` and gets back the same object by identity.

The trusted guest attaches the current thread with `PyGILState_Ensure`, reads
the tuple, and calls `PyGILState_Release`. The host keeps the tuple alive while
it turns the borrowed result into a Python reference. This example runs in the
main CPython interpreter with a default store and synchronous execution.

With NumPy installed, run `python examples/numpy_argmax.py` to call a bound
`ndarray.argmax` method via `PyObject_CallNoArgs`. The method uses the live
array and runs NumPy's native implementation in the host process. The
[example](examples/numpy_argmax.py) compares individual calls and batches of
1,000 calls with the same method called from Python. It excludes Wasm module
setup and NumPy array allocation from the timings.

## Call PyTorch on a Wasm-backed tensor

With PyTorch installed, run `python examples/pytorch_tensor.py`. The
[example](examples/pytorch_tensor.py) creates a CPU tensor view over fixed-size
Wasmtime memory with `torch.frombuffer`. The guest calls the native bound
`tensor.add_` method through a libffi import of `PyObject_CallOneArg`, then
reads the changed value with `f32.load` before returning to the host. The
store owns the memory and stays alive until the tensor view is released.

Use `--device cuda` to run the PyTorch operation on a CUDA GPU and copy the
result back into the Wasm-backed tensor before the next kernel call.

## Build and measure

Install the libffi development headers and a C compiler to build the wheel.
On Debian or Ubuntu, install `libffi-dev` and `pkg-config`. On macOS, install
`libffi` and `pkgconf` from Homebrew and set `PKG_CONFIG_PATH` to libffi's
`lib/pkgconfig` directory. On Windows, use a static libffi build with the DLL C
runtime and set `CMAKE_PREFIX_PATH` to its install prefix.

```sh
python -m pip wheel --wheel-dir dist --no-deps .
python -m pip install 'dist/<wheel-file>[test]'
python -m unittest discover -s tests
python examples/z3_walk.py
```

The [GitHub Actions workflow](.github/workflows/wheels.yml) builds and tests
wheel artifacts on Linux x86-64 and ARM64, macOS 15+ Intel and ARM64, and Windows
x86-64. Installing a built wheel requires no compiler. The benchmark uses a
live Z3Py expression. A direct Python loop, a Wasm import via a Python callback,
and a Wasm import via libffi all call the same Z3 symbol.

The package targets little-endian 64-bit hosts. Wasmtime's Python binding
currently exposes the native callback registration through private bindings,
so the dependency is constrained to the 47.x API used here.
