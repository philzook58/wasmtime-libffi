"""Compare Python ctypes and two Wasm imports on a live Z3 term."""

import ctypes as c
from statistics import median
from timeit import repeat

import wasmtime
from wasmtime_libffi import bind
import z3


def main():
    depth = 10_000
    leaf = z3.Int("leaf")
    step = z3.Function("step", z3.IntSort(), z3.IntSort())
    root = leaf
    for _ in range(depth):
        root = step(root)

    # Reuse the symbol that Z3Py resolved, with plain ctypes pointer values.
    z3_child = z3.z3core.Z3_get_app_arg.__defaults__[0].f
    address = c.cast(z3_child, c.c_void_p).value
    raw_child = c.CFUNCTYPE(c.c_void_p, c.c_void_p, c.c_void_p, c.c_uint32)(address)
    ctx, ast = root.ctx_ref().value, root.as_ast().value
    expected = leaf.as_ast().value

    def walk_python():
        node = ast
        for _ in range(depth):
            node = raw_child(ctx, node, 0)
        return node

    assert walk_python() == expected
    calls = 20
    seconds = median(repeat(walk_python, number=calls, repeat=5))
    print(
        f"{'Python walk + raw ctypes':30s} {seconds * 1e9 / (depth * calls):9.1f} ns/edge"
    )

    with wasmtime.Store() as store:
        module = wasmtime.Module(
            store.engine,
            """
        (module
          (import "z3" "child" (func $child (param i64 i64 i32) (result i64)))
          (func (export "walk") (param $ctx i64) (param $node i64) (param $n i32) (result i64)
            (loop $walk
              (local.set $node (call $child (local.get $ctx) (local.get $node) (i32.const 0)))
              (local.set $n (i32.sub (local.get $n) (i32.const 1)))
              (br_if $walk (local.get $n)))
            (local.get $node)))
        """,
        )
        ty = module.imports[0].type
        for label, callback, calls in (
            ("Python callback + raw ctypes", wasmtime.Func(store, ty, raw_child), 4),
            ("Native libffi callback", bind(store, raw_child), 100),
        ):
            walk = wasmtime.Instance(store, module, [callback]).exports(store)["walk"]
            assert walk(store, ctx, ast, depth) == expected
            seconds = median(
                repeat(lambda: walk(store, ctx, ast, depth), number=calls, repeat=5)
            )
            print(f"{label:30s} {seconds * 1e9 / (depth * calls):9.1f} ns/edge")


if __name__ == "__main__":
    main()
