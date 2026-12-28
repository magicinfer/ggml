# Quantized SET_ROWS on AllSpark

A preallocated KV cache fixes the device of the SET_ROWS result because
[ggml_set_rows](../src/ggml.c) returns a view of the target. The scheduler
cannot move that write to a CPU that cannot access the device buffer.
The [AllSpark implementation](../src/ggml-allspark/allspark_ops.cpp)
accepts F32 updates into Q4_0 and Q8_0 targets with complete 32-value
blocks and I32 or I64 indices. This does not change placement or add
support for other cache consumers.

## Block conversion

The reference is [quantize_row_q4_0_ref and quantize_row_q8_0_ref](../src/ggml-quants.c).
The [CUDA block converters](../src/ggml-cuda/cpy-utils.cuh) use the same
order of operations. The [CANN SET_ROWS implementation](../src/ggml-cann/aclnn_ops.cpp)
also iterates over batch planes, but its [type checks](../src/ggml-cann/ggml-cann.cpp)
exclude both quantized targets.

For each plane, flatten the updated rows to an F32 matrix with 32 columns.
Copy padded rows into dense storage first. Compute one F32 scale d per
block, then multiply by the reciprocal to form y. NanToNum maps the
infinite reciprocal of a zero scale to zero. The actual d is cast to F16
only for the stored header. Static affine QuantizeOp always receives a
single positive unit scale and no zero point.

| Format | Scale | Input to QuantizeOp | Stored block |
| --- | --- | --- | --- |
| Q4_0 | Gather the first signed value with maximum magnitude, add positive zero, multiply by -0.125 | floor(y + 8.5), saturated to [0, 15] by QuantizeOp | F16 and 16 packed bytes |
| Q8_0 | max(abs(x)) / 127 | Adjust half-integer ties, then quantize to [-127, 127] | F16 and 32 signed bytes |

For Q4_0, the F32 view with shape [blocks, 16, 2] and element strides
[32, 1, 16] pairs columns j and j + 16. UINT4_X2 places the former in the
low nibble and the latter in the high nibble.

For Q8_0, reinterpret y as I32 and OR with 1 before reinterpreting it as
F32. Within the code range every half-integer has a clear low bit, so
this moves ties one ULP away from zero. The adjacent smaller magnitude
already has the bit set. No other value crosses a rounding boundary.
This reproduces roundf with the tested ACLIB nearest-even conversion.
The intended inputs are finite KV activations with representable F32
reciprocals. Optimized CPU kernels can use different tie rules.

## Writeback and lifetime

Concatenate the F16 header and packed payload as bytes per block. Use
ggml_row_size for the resulting row width and the original byte stride
for the destination. Scatter distinct rows with a broadcast index view.
A single row uses one device copy. Repeated indices use ordered copies
so the last update wins. The existing host index check validates every
plane before any writes. Overlapping inputs are snapshotted before the
first plane, including when the index planes repeat across batches.

Descriptors and operators remain in the backend's in-flight list. Scratch
blocks are reused in stream order after their last submission. A failed
submission keeps outstanding borrows deferred until synchronization.
There is one constant upload per node. A dense plane with multiple
distinct rows uses 14 ACLIB submissions for Q4_0 or 11 for Q8_0 including
scatter. Padded multi-row inputs add one copy. These are submission
counts, not latency measurements.

## Regression checks

With a configured AllSpark build and runtime, run

```sh
./build/bin/test-allspark-set-rows
./build/bin/test-allspark-buffer-reuse
./build/bin/test-backend-ops test -b allspark:0 -o SET_ROWS
```

The [device test](../tests/allspark-tests/test-allspark-set-rows.cpp)
checks full buffer bytes against from_float_ref, including signed zero,
equal extrema, ties and adjacent F32 values, row padding and untouched
storage. It also covers bounds, duplicates, repeated planes and aliases.

For an end-to-end check with a model having head dimension 64, run
llama-completion with -ngl 99 and compare to -ngl 0 for each combination.

| -ctk | -ctv | -fa |
| --- | --- | --- |
| q8_0 | f16 | off |
| q8_0 | q8_0 | on |
| q4_0 | q4_0 | on |
| f16 | q8_0 | on |

Confirm that the cache is allocated on allspark:0, that SET_ROWS runs
there for prompt processing and decode, and that generation completes.
