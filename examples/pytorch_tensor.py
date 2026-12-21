"""Share a CPU PyTorch tensor with a Wasm kernel through linear memory."""

import argparse

import wasmtime


SCALE_WAT = """
    (module
      (memory (export "memory") 1 1)
      (func (export "scale") (param $ptr i32) (param $count i32) (param $factor f32)
        (block $done
          (loop $next
            (br_if $done (i32.eqz (local.get $count)))
            (f32.store (local.get $ptr)
              (f32.mul (f32.load (local.get $ptr)) (local.get $factor)))
            (local.set $ptr (i32.add (local.get $ptr) (i32.const 4)))
            (local.set $count (i32.sub (local.get $count) (i32.const 1)))
            (br $next)))))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    options = parser.parse_args()

    import torch

    if options.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires a CUDA-enabled PyTorch installation and a GPU")

    with wasmtime.Store() as store:
        module = wasmtime.Module(store.engine, SCALE_WAT)
        exports = wasmtime.Instance(store, module, []).exports(store)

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
        updated.add_(1)
        if options.device == "cuda":
            tensor.copy_(updated)

        scale(store, offset, count, 3.0)
        torch.testing.assert_close(tensor, torch.tensor([9., 15., 21., 27.]))
        print(f"{options.device}: {tensor.tolist()}")
        del updated, tensor, buffer  # Release the views before closing the store.


if __name__ == "__main__":
    main()
