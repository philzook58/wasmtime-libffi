"""Bind fixed-signature C functions as native Wasmtime imports."""

from __future__ import annotations

import ctypes as c
from collections.abc import Iterable
from pathlib import Path
import sys

import wasmtime
from wasmtime import _bindings as ffi

__all__ = ["bind", "bind_address"]

if sys.byteorder != "little" or c.sizeof(c.c_void_p) != 8:
    raise ImportError("wasmtime-libffi requires a little-endian 64-bit host")

_extension = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
_bridge = c.CDLL(str(Path(__file__).with_name(f"_bridge{_extension}")))
_bridge.bridge_prepare.argtypes = (c.c_size_t, c.c_char_p, c.c_char, c.c_size_t)
_bridge.bridge_prepare.restype = c.c_void_p
_bridge.bridge_release.argtypes = (c.c_void_p,)
_bridge.bridge_release.restype = None
_invoke = c.cast(_bridge.bridge_invoke, ffi.wasmtime_func_unchecked_callback_t)
_slot_size = c.sizeof(ffi.wasmtime_val_raw_t)

_signed = {c.c_byte, c.c_short, c.c_int, c.c_long, c.c_longlong, c.c_ssize_t}
_unsigned = {c.c_ubyte, c.c_ushort, c.c_uint, c.c_ulong, c.c_ulonglong, c.c_size_t}
_integers = {
    **{typ: {1: b"b", 2: b"h", 4: b"i", 8: b"l"}[c.sizeof(typ)] for typ in _signed},
    **{typ: {1: b"B", 2: b"H", 4: b"I", 8: b"L"}[c.sizeof(typ)] for typ in _unsigned},
}
_scalars = {**_integers, c.c_bool: b"?", c.c_float: b"f", c.c_double: b"d"}
_wasm_types = {
    b"l": wasmtime.ValType.i64,
    b"L": wasmtime.ValType.i64,
    b"p": wasmtime.ValType.i64,
    b"f": wasmtime.ValType.f32,
    b"d": wasmtime.ValType.f64,
}

# Wasm instances may retain an import after Python drops its Func wrapper.
_owners: dict[int, object] = {}


@c.CFUNCTYPE(None, c.c_void_p)
def _release(handle: int) -> None:
    _bridge.bridge_release(handle)
    _owners.pop(handle, None)


def _kind(typ: type) -> bytes:
    if typ in _scalars:
        return _scalars[typ]
    if isinstance(typ, type) and issubclass(typ, (c.c_void_p, c._Pointer)):
        return b"p"
    raise TypeError(f"unsupported C type {typ!r}")


def _wasm_type(kind: bytes) -> wasmtime.ValType:
    return _wasm_types.get(kind, wasmtime.ValType.i32)()


def bind_address(
    store: wasmtime.Store,
    address: int,
    argtypes: Iterable[type],
    restype: type | None,
    *,
    keepalive: object = None,
) -> wasmtime.Func:
    """Bind an address with a ctypes signature and retain its optional owner.

    Use only with trusted guests and valid native pointers. Pointer parameters
    and results are i64 values containing host addresses. None means C void.
    """
    if not isinstance(store, wasmtime.Store):
        raise TypeError("store must be a wasmtime.Store")
    if not isinstance(address, int) or not 0 < address < 1 << 64:
        raise ValueError("address must be a nonzero native function address")
    args = tuple(_kind(typ) for typ in argtypes)
    if len(args) > 32:
        raise ValueError("at most 32 arguments are supported")
    result = b"v" if restype is None else _kind(restype)
    ty = wasmtime.FuncType(
        [_wasm_type(arg) for arg in args],
        [] if result == b"v" else [_wasm_type(result)],
    )
    raw = ffi.wasmtime_func_t()
    handle = _bridge.bridge_prepare(address, b"".join(args), result, _slot_size)
    if not handle:
        raise RuntimeError("libffi could not prepare the native signature")
    _owners[handle] = keepalive
    try:
        ffi.wasmtime_func_new_unchecked(
            store._context(), ty.ptr(), _invoke, handle, _release, c.byref(raw)
        )
    except (TypeError, c.ArgumentError):
        _release(handle)
        raise
    return wasmtime.Func._from_raw(raw)


def bind(store: wasmtime.Store, function: c._CFuncPtr) -> wasmtime.Func:
    """Bind a fixed-arity ctypes function with declared argtypes and restype."""
    if not isinstance(function, c._CFuncPtr) or function.argtypes is None:
        raise TypeError("expected a ctypes function with declared argtypes and restype")
    return bind_address(
        store,
        c.cast(function, c.c_void_p).value,
        function.argtypes,
        function.restype,
        keepalive=function,
    )
