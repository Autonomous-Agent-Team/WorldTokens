"""Numeric NumPy arrays and scalars over MessagePack, without pickle fallback."""

import functools
import math

import msgpack
import numpy as np

MAX_MESSAGE_BYTES = 16 * 1024 * 1024
# Wire descriptors are dtype.str values. Never parse arbitrary dtype expressions.
_DTYPES = {
    dtype.str: dtype
    for code in ("?", "u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f2", "f4", "f8")
    for dtype in (np.dtype("<" + code), np.dtype(">" + code))
}


def pack_array(obj):
    if not isinstance(obj, (np.ndarray, np.generic)) or obj.dtype.str not in _DTYPES:
        raise TypeError(f"Unsupported MessagePack value: {type(obj).__name__}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}


def unpack_array(obj):
    array = b"__ndarray__" in obj
    scalar = b"__npgeneric__" in obj
    if not array and not scalar:
        return obj
    descriptor = obj.get(b"dtype")
    if array == scalar or not isinstance(descriptor, str) or descriptor not in _DTYPES:
        raise ValueError("Invalid NumPy marker or dtype")
    dtype = _DTYPES[descriptor]
    data = obj.get(b"data")
    if scalar:
        if type(data) not in (int, float, bool):
            raise ValueError("Invalid NumPy scalar")
        return dtype.type(data)

    shape = obj.get(b"shape")
    if not isinstance(shape, (list, tuple)) or len(shape) > 8 or any(
        type(n) is not int or not 0 <= n <= MAX_MESSAGE_BYTES for n in shape
    ):
        raise ValueError("Invalid array shape")
    size = math.prod(shape) * dtype.itemsize
    if not isinstance(data, bytes) or size > MAX_MESSAGE_BYTES or len(data) != size:
        raise ValueError("Invalid array byte length")
    return np.frombuffer(data, dtype=dtype).reshape(shape)


Packer = functools.partial(msgpack.Packer, default=pack_array)
packb = functools.partial(msgpack.packb, default=pack_array)
Unpacker = functools.partial(msgpack.Unpacker, object_hook=unpack_array, max_buffer_size=MAX_MESSAGE_BYTES)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array)
