# Disaggregated prefill and decode reference

Run the commands from the repository root.

The prefill client sends model state to a separate decode worker over TCP or RDMA. The paired benchmark compares the split with a run in one process. Both use the same prompt and backend.

## Run the TCP fixture

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/split_inference serve-loop tcp 127.0.0.1 8123 2
```

In a second terminal:

```sh
./build/split_inference compare tcp 127.0.0.1 8123 "hello inference" 24 9 > comparison.csv
./build/split_inference prefill tcp 127.0.0.1 8123 "hello inference" 24
```

`compare` drops one warmup pair, alternates run order, and writes two CSV rows per confirmed pair. It exits on a token mismatch or a failed CSV write.

### Timing columns

- `ttft_ms` and `total_ms` start at client prefill. In a split run, time to first token ends when the client receives the first token. Total time ends when it receives a valid completion record.
- `connect_send_ms` covers connection setup, serialization, and the client send. The worker records how long it spends receiving state and decoding.
- Monolithic GPU execution reuses K/V already on the GPU. Split GPU execution stages the state in host memory.

### Worker limits

`serve` accepts one request. `serve-loop` takes 1 to 64 worker threads and leaves excess connections in the transport backlog. TCP clients have 30 seconds to connect. Once connected, reads and writes time out after 30 seconds of inactivity at either TCP endpoint. CUDA handlers share the default device stream.

Pass a connection limit after the backend to stop the worker after that many connections. Use port `0` to let the OS choose a free port. The worker logs the selected port and drains accepted connections before exiting.

### Recorded loopback run

Both processes ran on an Apple M3 Pro with macOS 27.2.1 and Apple Clang 21.0.0 in a Release build. All 48 tokens matched in each of nine measured KV03 pairs. Each split request sent 295,168 bytes of model state plus 12 bytes for the header. Each response sent 48 token bytes and 8 completion bytes. [Raw samples](../measurements/m3-pro-tcp-loopback.csv)

| Path | Median prefill | Median TTFT | Median total |
|---|---:|---:|---:|
| Monolithic | 6.774 ms | 6.786 ms | 8.496 ms |
| Split over TCP | 6.878 ms | 7.742 ms | 10.345 ms |

Use the same worker to rerun the benchmark with a prompt of 288 bytes.

```sh
unit=0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789
./build/split_inference compare tcp 127.0.0.1 8123 "$unit$unit$unit$unit" 48 9 cpu
```

## Model and KV03 wire format

The synthetic decoder uses deterministic, untrained weights. It has two attention layers, four heads per layer, a hidden width of 64, and an output vocabulary of 27 symbols. Each symbol takes one byte. At each prompt position, prefill applies dense Q/K/V projections, causal attention with scaled dot products and softmax, and a residual output projection. The second layer consumes the first layer's output.

- **Request header** uses three fields of 32 bits in network byte order. They give the version, prompt length, and generation length.
- **Model state** follows as FP32 arrays in network byte order. They contain both layers' K/V and the last hidden row. For a prompt of `T` bytes, the payload is `4 × (2 × 2 × T × 64 + 64)` bytes, plus 12 bytes for the header.
- **Response** streams one byte per token. After decode, the worker sends the `DONE` marker and the emitted token count as two fields of 32 bits in network byte order.

Upgrade the prefill client and decode worker together. The client exits with an error if the completion record is missing or invalid, even after printing tokens.

<a name="run-the-h100-to-l40-rdma-experiment"></a>

## Run RDMA from H100 to L40

Use Linux, CUDA, `rdma-core` development files, and a working InfiniBand or RoCE route. Replace the example decode host address. Use a trusted lab network.

```sh
cmake -S . -B build-rdma -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON \
  -DENABLE_RDMA=ON '-DCMAKE_CUDA_ARCHITECTURES=89;90'
cmake --build build-rdma -j

# L40
./build-rdma/split_inference serve-loop rdma 10.20.0.2 8123 1 cuda

# H100
./build-rdma/split_inference compare rdma 10.20.0.2 8123 "hello inference" 24 9 cuda > comparison.csv
```

The H100/L40 comparison has no recorded results. The procedure compares a split across two hosts with a baseline that runs on the H100 alone. The rsocket path transfers host buffers, so timings include copies between the GPU and host in both directions. Repeat with a colocated TCP control. Record hardware, link, and prompt length before attributing differences to RDMA.

Checkpoint throughput, saturated model FLOP utilization, GPUDirect RDMA, and continuous batching are outside the fixture's scope.

[rsocket API](https://github.com/linux-rdma/rdma-core/blob/master/librdmacm/man/rsocket.7.in)

## Tests and coverage

The suite starts TCP workers on ephemeral loopback ports.

- Causal prefix invariance, streamed tokens, output parity between split and local runs, and invalid frames.
- Idle timeouts at both endpoints, interrupted syscalls, and broken pipe errors after a peer reset.
- Client rejection of missing, truncated, or invalid completion frames after a complete token stream.
- Client timeout when the Linux accept queue is full.
- CPU decode with zero steps, invalid cache shapes, and failed stdout writes on Linux.

### Coverage command

```sh
cmake -S . -B build/coverage -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fprofile-instr-generate -fcoverage-mapping"
cmake --build build/coverage -j
profiles="$(mktemp -d)"
LLVM_PROFILE_FILE="$profiles/%m-%p.profraw" ctest --test-dir build/coverage --output-on-failure
xcrun llvm-profdata merge -sparse "$profiles"/*.profraw -o "$profiles/merged.profdata"
xcrun llvm-cov report build/coverage/split_inference \
  -object build/coverage/split_inference_tests -instr-profile="$profiles/merged.profdata" \
  --show-branch-summary main.cpp model.cpp transport.cpp model.hpp feature.hpp transport.hpp
```

On Linux, use `llvm-profdata` and `llvm-cov` from the same Clang toolchain without the `xcrun` prefix.

The recorded AppleClang CPU run covered 561/566 lines (99.12%) and 182/214 branches (85.05%). Uncovered CPU lines include transport initialization failure after accept and a send that returns zero bytes. CUDA and RDMA verification require separate builds and hardware.
