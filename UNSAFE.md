# `ldpc` (`ldpc-codec`) Unsafe Residue Ledger

The `ldpc` library target (`src/lib.rs`) carries `#![forbid(unsafe_code)]`
and contains **zero** `unsafe` code.

The only `unsafe` blocks in this repository live in the isolated
counting-allocator test harness and the standalone unpublished C++ FFI
comparison bridge (`benches/compare/`). Each item carries per-item
`#[allow(unsafe_code)]` and an adjacent `SINCE–THUS` safety proof (`RULES.md`
`K1`):

| Where | Why unsafe remains |
| --- | --- |
| `tests/zero_alloc.rs`: `Counting` (`GlobalAlloc` impl: `alloc`, `alloc_zeroed`, `dealloc`, `realloc`) | Integration-test allocation counter delegating unchanged layouts and pointers to `std::alloc::System`. |
| `benches/compare/src/lib.rs`: `extern "C"` FFI decls and C++ AFF3CT bridge wrappers (`ldpc_aff3ct_ctx_new`, `ldpc_aff3ct_ctx_free`, `ldpc_aff3ct_layered_oms_i8`, `ldpc_aff3ct_layered_oms_f32`, `ldpc_aff3ct_layered_spa_f32`, `ldpc_aff3ct_flooding_spa_f32`) | Benchmark-only C ABI wrappers for pinned AFF3CT `v4.8.0` `Aff3ctBridge` decoder comparison routines; require asserted slice lengths, owned `NonNull` C++ handles, and disjoint mutable borrows. |
