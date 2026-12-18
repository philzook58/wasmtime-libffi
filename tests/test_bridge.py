import ctypes as c
import gc
import unittest
import weakref

import wasmtime
from wasmtime_libffi import bind, bind_address
import z3


class NativeImports(unittest.TestCase):
    def test_mixed_signature_and_signed_narrow_return(self):
        @c.CFUNCTYPE(c.c_int8, c.c_int16, c.c_uint32, c.c_float, c.c_double, c.c_bool)
        def calculate(a, b, x, y, flag):
            return a + (b >> 31) + int(x) + int(y) + int(flag)

        with wasmtime.Store() as store:
            func = bind(store, calculate)
            self.assertEqual(func(store, -100, 1 << 31, 0.5, 0.25, 256), -98)

    def test_float_and_double_results(self):
        for typ in (c.c_float, c.c_double):
            with self.subTest(typ=typ), wasmtime.Store() as store:
                native = c.CFUNCTYPE(typ, typ)(lambda x: x * 0.5)
                self.assertEqual(bind(store, native)(store, 1.5), 0.75)

    def test_void_and_pointer(self):
        @c.CFUNCTYPE(None, c.POINTER(c.c_uint64), c.c_uint64)
        def set_value(pointer, value):
            pointer[0] = value

        value = c.c_uint64()
        with wasmtime.Store() as store:
            func = bind(store, set_value)
            self.assertIsNone(func(store, c.addressof(value), (1 << 64) - 1))
            self.assertEqual(value.value, (1 << 64) - 1)

    def test_zero_arguments_and_u64_result(self):
        native = c.CFUNCTYPE(c.c_uint64)(lambda: (1 << 64) - 1)
        with wasmtime.Store() as store:
            # Wasmtime presents the i64 bit pattern as a signed Python integer.
            self.assertEqual(bind(store, native)(store), -1)

    def test_instance_keeps_callback_alive(self):
        with wasmtime.Store() as store:
            native = c.CFUNCTYPE(c.c_int, c.c_int)(lambda n: n + 1)
            witness = weakref.ref(native)
            module = wasmtime.Module(
                store.engine,
                '(module (import "c" "inc" (func (param i32) (result i32))) (export "inc" (func 0)))',
            )
            instance = wasmtime.Instance(store, module, [bind(store, native)])
            del native
            gc.collect()
            self.assertIsNotNone(witness())
            self.assertEqual(instance.exports(store)["inc"](store, 5), 6)
        gc.collect()
        self.assertIsNone(witness())

    def test_live_z3_expression(self):
        x = z3.Int("x")
        root = x + 2
        child = z3.z3core.Z3_get_app_arg.__defaults__[0].f
        ctx, app = root.ctx_ref().value, root.as_ast().value
        with wasmtime.Store() as store:
            module = wasmtime.Module(
                store.engine,
                '(module (import "z3" "child" (func (param i64 i64 i32) (result i64))) (export "child" (func 0)))',
            )
            instance = wasmtime.Instance(store, module, [bind(store, child)])
            result = instance.exports(store)["child"](store, ctx, app, 0)
            self.assertEqual(result, x.as_ast().value)

    def test_invalid_addresses_and_signatures(self):
        with wasmtime.Store() as store:
            with self.assertRaises(ValueError):
                bind_address(store, 0, [], None)
            with self.assertRaises(ValueError):
                bind_address(store, 1, [c.c_int] * 33, None)
            with self.assertRaises(TypeError):
                bind_address(store, 1, [c.c_char_p], None)
            with self.assertRaises(TypeError):
                bind_address(store, 1, [None], None)


if __name__ == "__main__":
    unittest.main()
