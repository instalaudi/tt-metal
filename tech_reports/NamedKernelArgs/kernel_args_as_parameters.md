# Kernel Arguments as Function Parameters

**Status:** Design proposal
**Scope:** Device-side kernel authoring ergonomics for runtime/common/compile-time args in tt-metal
**Builds on:** Metal 2.0 named-argument infrastructure (`experimental/kernel_args.h`, per-kernel `kernel_args_generated.h`)

## 1. Motivation

Today a kernel reads its arguments positionally, tracking L1 indices by hand:

```cpp
void kernel_main() {
    uint32_t src_addr  = get_arg_val<uint32_t>(0);
    uint32_t num_tiles = get_arg_val<uint32_t>(1);
    uint32_t dst_addr  = get_arg_val<uint32_t>(2);
    // ...
}
```

Indices are manual, meaningless, and easy to desync from the host's `SetRuntimeArgs`
call. Insert an argument in the middle and every downstream index shifts silently.

Metal 2.0 already removes the raw indices by giving arguments **names**. The host
registers ordered arg names; the JIT emits a per-kernel `kernel_args_generated.h`
with one accessor constant per name, and the kernel reads by name:

```cpp
void kernel_main() {
    auto src_addr  = get_arg(args::src_addr);
    auto num_tiles = get_arg(args::num_tiles);
    auto dst_addr  = get_arg(args::dst_addr);
}
```

This proposal takes the **last step**: let the user write the kernel as an ordinary
typed function whose parameters *are* the arguments. The user never writes
`get_arg`, never writes `kernel_main`, never sees L1 at all.

```cpp
[[tt::kernel_main]]
void my_awesome_kernel(uint32_t src_addr, uint32_t num_tiles, uint32_t dst_addr) {
    // src_addr, num_tiles, dst_addr are just here.
}
```

On the host, the user supplies a name→value map (or zipped key/value vectors):

```cpp
SetRuntimeArgs(program, kernel, core, {
    {"src_addr",  src.address()},
    {"num_tiles", 64},
    {"dst_addr",  dst.address()},
});
```

## 2. Key insight: the shim is dispatch-kind-agnostic

The Metal 2.0 accessor layer (`tt_metal/hw/inc/experimental/kernel_args.h`) defines
three accessor kinds and one overloaded `get_arg`:

```cpp
template <typename T> struct RtaArg  { uint32_t byte_offset; };  // per-core runtime arg
template <typename T> struct CrtaArg { uint32_t byte_offset; };  // common runtime arg
template <typename T> struct CtaVal  { T value; };               // compile-time constant

template <typename T> FORCE_INLINE T get_arg(RtaArg<T> a);   // reads per-core L1
template <typename T> FORCE_INLINE T get_arg(CrtaArg<T> a);  // reads common L1
template <typename T> FORCE_INLINE constexpr T get_arg(CtaVal<T> a);  // returns the constant
```

Crucially **all three return `T` (today `uint32_t`)**. Which one is selected is decided
entirely by the *type* of the generated `args::<name>` constant, which in turn is decided
by the **host schema**, not by the kernel source. The kernel just sees a `uint32_t`.

That means a generated call site like

```cpp
my_awesome_kernel(get_arg(args::src_addr), get_arg(args::num_tiles), get_arg(args::dst_addr));
```

compiles and does the right thing **regardless** of whether each name is dispatched as
an RTA, a CRTA, or a CTA. Promoting `num_tiles` from a per-core runtime arg to a
compile-time constant becomes a one-line host change with **zero** kernel edits — the
exact property the existing header comment already advertises, now extended to the call
site.

This is what makes the feature cheap: we are not inventing a new device-side fetch path.
We are generating a thin `kernel_main()` that calls the user function through the
accessors that already exist.

## 3. Architecture

No changes to firmware or to the host L1 write path. The firmware
(`tt_metal/hw/firmware/src/tt-1xx/brisck.cc:80`, and the ncrisc/trisc equivalents) keeps
calling a bare `kernel_main()`. We add exactly two things:

1. **Host:** a name→value runtime-arg API that reconciles against the registered schema.
2. **JIT codegen:** generate a `kernel_main()` shim that fetches each parameter by name
   and calls the user's `[[tt::kernel_main]]`-marked function.

```
 user kernel.cpp                     host program
 ┌────────────────────────────┐      ┌─────────────────────────────────────┐
 │ [[tt::kernel_main]]         │      │ CreateKernel(..., {arg names})       │
 │ void my_kernel(             │      │ SetRuntimeArgs(prog, k, core,        │
 │     uint32_t src_addr,      │      │   {{"src_addr",a},{"num_tiles",64}}) │
 │     uint32_t num_tiles) {…} │      └───────────────┬─────────────────────┘
 └──────────────┬─────────────┘                      │ ordered runtime_arg_names
                │ parsed at JIT                       │ + per-core values (existing path)
                ▼                                      ▼
        ┌─────────────────────────────────────────────────────────┐
        │ genfiles.cpp                                              │
        │  • write_kernel_args_generated_header()  (exists)         │
        │      namespace args { RtaArg<uint32_t> src_addr{0}; … }   │
        │  • write_kernel_main_shim()              (NEW)            │
        │      void kernel_main() {                                 │
        │        my_kernel(get_arg(args::src_addr),                 │
        │                  get_arg(args::num_tiles));               │
        │      }                                                    │
        └───────────────────────────┬─────────────────────────────┘
                                     ▼
                  kernel_includes.hpp  =  generated headers
                                       +  user source
                                       +  generated kernel_main() shim
                                     ▼
                       brisck.cc calls kernel_main()  (unchanged)
```

## 4. Device-side authoring contract

### 4.1 The marker

The entry function is annotated with `[[tt::kernel_main]]`, surfaced to users as a macro
so it is both compiler-benign and a reliable textual anchor for the parser:

```cpp
// in a public kernel header
#define TT_KERNEL_MAIN [[tt::kernel_main]]
```

`[[tt::kernel_main]]` is a vendor-namespaced attribute; the riscv toolchain ignores
unknown attributes (we already build kernels with `-Wno-attributes` or can add it). The
attribute carries no semantics for the compiler — it exists so codegen can locate the
entry unambiguously without heuristics about "the one free function."

Exactly one `[[tt::kernel_main]]` per kernel translation unit. Zero → fall back to the
classic hand-written `void kernel_main()` (full backward compatibility). Two → JIT error.

### 4.2 Parameters bind by name

Each parameter binds to the host arg whose **name equals the parameter name**. Order in
the signature is irrelevant to correctness; the generated shim emits
`get_arg(args::<paramname>)` per parameter in signature order, and `args::<paramname>`
is keyed by name. Consequences:

- Reordering parameters is safe.
- A parameter whose name was never registered on the host produces a compile error
  (`args::<name>` does not exist) — caught at JIT time, with a clear generated-file
  location. We additionally emit a host-side pre-check (Section 5.3) for a friendlier
  message.
- Parameter *types* are plain `uint32_t` today. The host schema, not the signature,
  decides RTA vs CRTA vs CTA (Section 2).

### 4.3 What the user does *not* write

No `get_arg`, no `args::`, no `kernel_main`, no L1 addresses, no indices. The
`kernel_args_generated.h` and the shim are generated and live only in the JIT build dir.

## 5. Host-side API

### 5.1 Declaring the schema (exists, lightly extended)

Names are registered at `CreateKernel` time via the kernel spec's ordered
`runtime_arg_names` / `common_runtime_arg_names` (already present;
`tt_metal/api/tt-metalium/kernel_types.hpp`). No change required to declare names.

### 5.2 Setting values by name (new overload)

Add overloads alongside the existing positional `SetRuntimeArgs`
(`tt_metal/api/tt-metalium/host_api.hpp`):

```cpp
// name → value; reconciled against the kernel's registered runtime_arg_names.
void SetRuntimeArgs(
    const Program&, KernelHandle,
    const std::variant<CoreCoord, CoreRange, CoreRangeSet>&,
    const std::unordered_map<std::string, uint32_t>& named_args);

// zipped key/value vectors (the user's other requested form)
void SetRuntimeArgs(
    const Program&, KernelHandle,
    const std::variant<CoreCoord, CoreRange, CoreRangeSet>&,
    stl::Span<const std::string_view> names,
    stl::Span<const uint32_t> values);

void SetCommonRuntimeArgs(
    const Program&, KernelHandle,
    const std::unordered_map<std::string, uint32_t>& named_args);
```

Implementation reorders the map into the registered name order and then funnels into the
**existing** positional `set_runtime_args` path — i.e. the L1 layout, offsets
(`dispatch.cpp`), and `WriteRuntimeArgsToDevice` are entirely unchanged. This is pure
host-side name→index resolution.

### 5.3 Validation

At `SetRuntimeArgs` and again at program finalize:

- every registered name has a value (or a documented default policy);
- no unknown names supplied;
- (optional, strongest) every `[[tt::kernel_main]]` parameter name is a registered name.
  The last check requires the parsed parameter list to be available on the host; see
  Section 6.4 on threading parse results back.

## 6. JIT codegen changes

All changes are in `tt_metal/jit_build/genfiles.cpp`, adjacent to the existing
`write_kernel_args_generated_header()` (`genfiles.cpp:200`) and
`jit_build_genfiles_kernel_include()` (`genfiles.cpp:282`).

### 6.1 Parse the entry signature

We need, from the user source: the **function name** and the **ordered parameter
(type, name) list**, anchored on `[[tt::kernel_main]]`.

Two implementation options:

- **(A) Lightweight tokenizer (recommended for v1).** Kernels are small and the anchor is
  exact. Scan for `[[tt::kernel_main]]`, then read the following
  `ident ( params )` up to the matching `{`, splitting params on top-level commas. Handles
  the realistic surface (plain `uint32_t name`, trailing commas, comments, line breaks).
  No new build dependency. Reject — with a clear error — anything it cannot parse
  unambiguously (templates, defaulted params, macros in the signature), pushing those
  authors to the classic `kernel_main()`.
- **(B) libclang parse (hardening / v2).** Robust against arbitrary C++. Adds a host-side
  libclang dependency to the JIT path and a parse pass over the (preprocessed) source.
  Worth it once we support non-`uint32_t` parameter types and want exact type info.

Recommendation: ship (A), keep the parser behind a single function
(`parse_kernel_main_signature(source) -> {name, params}`) so (B) can replace it without
touching the codegen.

### 6.2 Emit the shim

New `write_kernel_main_shim(out_dir, settings, parsed_sig)` emits, into a generated
header included **after** the user source:

```cpp
// AUTO-GENERATED — do not edit.
void kernel_main() {
    my_awesome_kernel(
        get_arg(args::src_addr),
        get_arg(args::num_tiles),
        get_arg(args::dst_addr));
}
```

One `get_arg(args::<paramname>)` per parameter, in signature order. Because `args::*`
constants already exist (from `write_kernel_args_generated_header`), and `get_arg`
dispatches on their type, this is the whole shim.

### 6.3 Ordering in `kernel_includes.hpp`

Current `jit_build_genfiles_kernel_include()` builds:

```
kernel_bindings_generated.h
kernel_args_generated.h
<user source>
```

New order:

```
kernel_bindings_generated.h
kernel_args_generated.h
<user source>            // declares my_awesome_kernel + the [[tt::kernel_main]] marker
kernel_main_shim.h       // NEW: defines kernel_main() that calls my_awesome_kernel(...)
```

The shim must follow the user source so the entry function is already declared. The TRISC
path (`jit_build_genfiles_triscs_src`, `genfiles.cpp:305`) gets the same shim include in
each `chlkc_*.cpp` wrapper.

### 6.4 Threading parse results to the host (for 5.3)

The parser runs at genfiles time (host process). To enable the strongest host-side
validation, store the parsed parameter names on the kernel object when the source is first
read, so `SetRuntimeArgs` can cross-check. If we prefer to keep the parser purely in
codegen for v1, we rely on the JIT compile error from a missing `args::<name>` instead.

## 7. Backward compatibility

- Kernels with no `[[tt::kernel_main]]` and a hand-written `void kernel_main()` are
  untouched — no shim generated.
- Metal 1.0 indexed `get_arg_val` kernels are untouched.
- Metal 2.0 `get_arg(args::x)` kernels with a hand-written `kernel_main()` are untouched.
- The feature is purely additive codegen gated on the marker.

## 8. Limitations and roadmap

- **Types.** v1 is `uint32_t`-only, inherited from the `sizeof(T)==4` static_assert in
  `kernel_args.h`. The shim mechanism is type-agnostic; widening is a `get_arg`/accessor
  change (multi-word reads), not a shim change. Tracked as a follow-up.
- **CRTA/CTA selection in the signature.** v1 keeps signatures as plain `uint32_t` and lets
  the host schema choose the dispatch kind (Section 2). If authors later want to *pin* a
  parameter's kind in the source, we can accept wrapper types
  (`Common<uint32_t>`, `Const<uint32_t>`) in the signature and have the shim/parser honor
  them; not in v1.
- **Parser surface.** Tokenizer rejects exotic signatures; libclang (option B) lifts that
  limit.
- **Varargs.** Out of scope; the existing `get_vararg()` helpers
  (`genfiles.cpp:272`) remain available inside the body.

## 9. Worked example (target end state)

Device — `reader.cpp`:

```cpp
#include "dataflow_api.h"   // pulls get_arg + the TT_KERNEL_MAIN macro

TT_KERNEL_MAIN
void reader(uint32_t src_addr, uint32_t num_tiles, uint32_t cb_id) {
    const InterleavedAddrGenFast<true> s{.bank_base_address = src_addr, /* … */};
    for (uint32_t i = 0; i < num_tiles; ++i) {
        cb_reserve_back(cb_id, 1);
        noc_async_read_tile(i, s, get_write_ptr(cb_id));
        noc_async_read_barrier();
        cb_push_back(cb_id, 1);
    }
}
```

Host:

```cpp
auto k = CreateKernel(program, "reader.cpp", core,
    DataMovementConfig{ .runtime_arg_names = {"src_addr", "num_tiles", "cb_id"} });

SetRuntimeArgs(program, k, core, {
    {"src_addr",  src_buffer.address()},
    {"num_tiles", 64},
    {"cb_id",     tt::CBIndex::c_0},
});
```

Generated (in the JIT build dir, never seen by the user):

```cpp
// kernel_args_generated.h
namespace args {
  constexpr experimental::RtaArg<uint32_t> src_addr{0};
  constexpr experimental::RtaArg<uint32_t> num_tiles{4};
  constexpr experimental::RtaArg<uint32_t> cb_id{8};
}
// kernel_main_shim.h
void kernel_main() {
    reader(get_arg(args::src_addr), get_arg(args::num_tiles), get_arg(args::cb_id));
}
```

## 10. Implementation checklist (for the eventual PR)

1. `TT_KERNEL_MAIN` macro + `[[tt::kernel_main]]` attribute tolerance in the kernel build
   flags.
2. `parse_kernel_main_signature()` (tokenizer, option A) in `jit_build`.
3. `write_kernel_main_shim()` in `genfiles.cpp`; wire its include into
   `jit_build_genfiles_kernel_include()` and `jit_build_genfiles_triscs_src()` after the
   user source.
4. `SetRuntimeArgs` / `SetCommonRuntimeArgs` name→value overloads in
   `host_api.hpp` + `tt_metal.cpp`, resolving to the existing positional path.
5. Host-side validation (Section 5.3).
6. Tests: a DM-kernel and a compute-kernel example, built and run on a Wormhole target;
   plus a kind-promotion test (RTA→CTA with no kernel edit).
7. Docs: promote this design to a user-facing how-to once landed.

## Appendix: source anchors (as of this investigation)

| Concept | File | Symbol |
| --- | --- | --- |
| Metal 2.0 accessors + `get_arg` | `tt_metal/hw/inc/experimental/kernel_args.h` | `RtaArg`/`CrtaArg`/`CtaVal`, `get_arg` |
| Named-arg header codegen | `tt_metal/jit_build/genfiles.cpp:200` | `write_kernel_args_generated_header` |
| Kernel-include assembly | `tt_metal/jit_build/genfiles.cpp:282` | `jit_build_genfiles_kernel_include` |
| TRISC wrapper assembly | `tt_metal/jit_build/genfiles.cpp:305` | `jit_build_genfiles_triscs_src` |
| Firmware entry (bare call) | `tt_metal/hw/firmware/src/tt-1xx/brisck.cc:80` | `_start` → `kernel_main()` |
| Device fetch primitives | `tt_metal/hw/inc/api/dataflow/dataflow_api.h` | `get_arg_val`/`get_arg_addr` |
| Per-RISC L1 base setup | `tt_metal/hw/inc/internal/firmware_common.h` | `rta_l1_base`/`crta_l1_base` |
| Host RTA API | `tt_metal/api/tt-metalium/host_api.hpp` | `SetRuntimeArgs`/`GetRuntimeArgs` |
| Host RTA storage | `tt_metal/impl/kernels/kernel.cpp` | `set_runtime_args` |
| L1 write path | `tt_metal/impl/host_api/tt_metal.cpp:1016` | `WriteRuntimeArgsToDevice` |
| RTA offset config | `tt_metal/impl/program/dispatch.cpp:142` | `configure_rta_offsets_for_kernel_groups` |
| Arg-kind schema fields | `tt_metal/api/tt-metalium/kernel_types.hpp` | `named_compile_args`, `runtime_arg_names` |
