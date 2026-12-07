---
title: "Repository architecture"
description: "Internal map of SGLang modules, responsibilities, and boundaries."
owner: "@merrymercy"
---

# Repository architecture

SGLang is a multi-language, multi-backend serving framework. The Python runtime
coordinates request scheduling, model execution, distributed communication, and
observability; native kernels and Rust components provide performance-critical
operations and gateway functionality.

```text
sglang/
├── python/              Python package, runtime, model code, and kernels
├── rust/                Native extensions shared by the runtime
├── sgl-model-gateway/   Model gateway, router, and bindings
├── test/                Registered and backend-specific tests
├── benchmark/           Reproducible serving workloads
├── docs/                Documentation site and cookbook
└── scripts/             CI, release, profiling, and maintenance tools
```

## Module responsibilities and boundaries

- `python/sglang/srt/` owns the serving runtime. Public request behavior belongs
  in its entrypoints; scheduling and worker coordination stay in managers.
- `python/sglang/kernels/` owns Python-visible kernel integration. Heavy AOT
  kernels follow the separate wheel and compatibility process in the
  contribution guide.
- `rust/` owns native extensions. Python callers must retain compatible
  fallbacks when a released extension does not yet expose a new operation.
- `sgl-model-gateway/` owns routing and gateway policy. It is versioned and
  released independently from the Python runtime where documented.
- `test/registered/` is the CI registry. A behavior change is incomplete until
  it has a focused test registered in the appropriate hardware stage.

Cross-module contract changes require compatible callers, focused tests, and a
clear release order. Hardware-specific behavior must not silently change other
backends.
