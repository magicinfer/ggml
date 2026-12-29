# AllSpark VMM workspace pool

This experimental pool is disabled by default. It serves ACLIB workspace on
one backend stream. Tensor storage, graph temporaries, quantization scratch,
copies and the ggml allocator retain their existing allocation paths.

## Build and run

Add the following arguments to an existing AllSpark CMake configuration.

```sh
-DGGML_ALLSPARK_USE_VMM=ON \
-DALLSPARK_VMM_INCLUDE_DIRS="/path/to/allspark_include;/path/to/runtime/src/include"
```

Use provider headers from the exact Runtime build being linked. The adapter
requires `internal/include/art/blockPool.h`, `npu_spec.h`, the VA group APIs
and a linkable Runtime block manager. The block manager is a version-specific
C++ interface. A successful link cannot verify binary compatibility. Leave
the option off for SDKs that only forward-declare `Block`. Graph support
is configured independently with `GGML_ALLSPARK_USE_GRAPH`.

| Environment variable | Behavior |
| --- | --- |
| `GGML_ALLSPARK_VMM=off` | Default. Use the normal best-fit pool. |
| `GGML_ALLSPARK_VMM=auto` | Use eligible mappings when available. Fall back on unsupported configurations or physical block exhaustion. |
| `GGML_ALLSPARK_VMM=on` | Require provider support and report reservation and allocation failures. Eligibility and safety checks still apply. |
| `GGML_ALLSPARK_VMM_RESERVE_MIB` | Virtual address limit in MiB. Defaults to 8. Must be a positive multiple of 2. |

## Scope and lifetime

The initial allowlist matches the F32 ACLIB MmOp descriptors validated on
GX815P, device zero, cluster group zero, with dense inputs and padded output.
Dimensions and strides below are in elements.

| Left | Right | Output row stride |
| --- | --- | --- |
| 128 x 32 | 32 x 128 | 136 |
| 1024 x 32 | 32 x 768 | 776 |

Common ggml MUL_MAT paths with transposed weights and ArgsortOp continue
to use ordinary workspace. A graph shares one peak allocation. Every task
requesting nonzero workspace must match the allowlist to use VMM. A zero
cache budget, an oversized request or an outstanding borrow selects the
ordinary pool. Check the VMM counters to confirm actual use.

The first eligible request reserves one segment. Growth appends 2 MiB
physical blocks at a confirmed idle boundary with one registered AllSpark
backend. An outstanding submission defers growth until a future request
after synchronization. Existing graph bindings never move. Replay performs
no mapping or extra host wait.

An ambiguous APPEND failure blocks use of that group. After successful
synchronization, the backend drops affected cached graphs and releases the
group before returning the physical blocks. Cache trimming charges mapped
capacity once, regardless of the number of graphs sharing it.

## Verification

Run `test-allspark-vmm` on the simulator. It injects provider errors and
uses an aligned device allocation to emulate mappings during real ACLIB
execution. With Graph enabled it checks the old binding after growth, four
alternating launches and 128 consecutive launches, including output padding.
Use `test-allspark-vmm --stress` for 128 alternating launches as well.
The fault cases deliberately emit error diagnostics.

On a supported device, run `test-allspark-vmm --native` with matching
headers and libraries. This requires the real provider and checks the
growth counters and the stable address. Run `test-allspark-graph` for the
general capture, cache eviction and replay regression suite.
