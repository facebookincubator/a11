# A11

A11 is a C++ tensor library for the tensor types commonly used in
recommendation systems: dense, jagged, keyed-jagged, dict and related
categorical tensors. It gives engines a higher-level API over these tensors,
with operations such as concatenation, splitting and encoding, so that they
don't have to manipulate the underlying values, offsets and lengths by hand.

A11 is a thin C++ layer on top of ATen, PyTorch's tensor library: every A11
tensor is a set of ATen tensors, so the data can be handed to PyTorch without
conversion. A11 also has Python (TorchBind) bindings.

## Layout

- `a11/`: the tensor types and their operations (concatenation, splitting,
  serialization).
- `a11/encoder/`: the encoders, which build A11 tensors from Velox vectors.
- `a11/py/`: the Python bindings.
- `a11/tests/`, `a11/benchmarks/`, `a11/fuzzer/`: tests, benchmarks and
  fuzzers.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md).

## License

A11 is licensed under the Apache License 2.0; see the [LICENSE](LICENSE) file.
