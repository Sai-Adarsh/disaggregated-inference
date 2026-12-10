# Disaggregated prefill and decode

## What it is

A CPU demo splits prefill and decode across two processes. The client sends KV state over TCP, and the decode worker streams tokens back.

## How to run

Use CMake 3.21+ and a C++20 compiler. From the repo root, build and start the decode worker.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/split_inference serve-loop tcp 127.0.0.1 8123 2
```

Open a second terminal in the repo root and send a prompt.

```sh
./build/split_inference prefill tcp 127.0.0.1 8123 "hello inference" 24
```

## Reference

[Benchmarks, RDMA, and tests](docs/reference.md)
