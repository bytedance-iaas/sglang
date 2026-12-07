---
id: sglang.development.testing
title: "Development and test environment"
summary: "Shared setup and test entry points for SGLang contributors."
type: guide
tags: [development, testing, environment]
related_repos: [bytedance-iaas/sglang]
owner: "@merrymercy"
status: active
updated: "2026-12-07"
environment_type: development
---

# Development and test environment

Use a platform environment that matches the code under test. The repository
supports CUDA, ROCm, NPU, XPU, MUSA, TPU, and CPU paths; accelerator drivers and
toolchains are intentionally supplied by their platform images or guides.

For the common editable Python development environment, run `make bootstrap`.
Run `make lint` for repository-wide static checks and `make test` for the
registered unit-test suite. Narrow tests from the contribution guide are
preferred while iterating. Hardware-specific changes must also run the matching
CI stage because a generic local environment does not validate device kernels.
