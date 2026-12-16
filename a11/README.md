# A11

A11 is a C++ tensor library for the tensor types commonly used in
recommendation systems: dense, jagged, keyed-jagged, dict and related
categorical tensors. It gives engines a higher-level API over these tensors,
with operations such as concatenation, splitting and encoding, so that they
don't have to manipulate the underlying values, offsets and lengths by hand.

A11 is a thin C++ layer on top of ATen, PyTorch's tensor library: every A11
tensor is a set of ATen tensors, so the data can be handed to PyTorch without
conversion.

This directory holds the tensor types and their operations (concatenation,
splitting, serialization). `encoder/` holds the encoders, which build A11
tensors from Velox vectors, and `py/` the Python (TorchBind) bindings;
`tests/`, `benchmarks/`, and `fuzzer/` cover testing, benchmarking, and
fuzzing.

## License

A11 is licensed under the Apache License 2.0; see the `LICENSE` file.
