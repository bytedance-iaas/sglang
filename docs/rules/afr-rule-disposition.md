---
title: "AFR rule disposition"
description: "Evidence and rationale for repository-specific AFR skips."
related_repos: [bytedance-iaas/sglang]
owner: "@merrymercy"
---

# AFR rule disposition

The repository maturity profile uses inherited rules and only overrides the
criteria listed below.

- `L2-DESIGN-OWNER-001/C2`: SGLang uses expertise-based path CODEOWNERS and
  maintainer review. Assigning a synthetic catch-all owner to thousands of
  upstream files would weaken, not improve, review routing.
- `L2-DESIGN-API-001/C2,C3`: public HTTP compatibility is implemented and
  reviewed through OpenAI-compatible handlers, protobufs, tests, and user docs.
  OpenAPI is not the repository's contract source, so OpenAPI-specific CI and
  tooling criteria are not applicable; the API governance criterion remains.
- `L2-CODE-ENV-002/C2`: one command cannot initialize CUDA, ROCm, NPU, XPU,
  MUSA, TPU, and CPU environments. Platform guides define reproducible setup;
  the shared development and test entry points remain documented.
- `L2-CODE-STATIC-001/C2`: the detector switches to Go-only lint semantics
  because an auxiliary Go module exists. The repository-wide gate is
  pre-commit across Python, Rust, C/C++, docs, and auxiliary modules.
- `L2-TEST-EFFECT-003/C1`: a Go unit-test authoring rule is not applicable to
  the Python/Rust serving runtime. Existing CI and result criteria remain
  enabled.
- `L2-RELEASE-AUTO-002`: SGLang has component-specific release-note tooling but
  no single repository-wide generator. Release notes are curated with the
  upstream release process; pretending the gateway generator covers every
  artifact would be incorrect.
- `L2-OPS-OBS-001/C1`: log retention is configured by downstream deployment
  operators. This source repository cannot truthfully assert a production
  retention period; the repository logging and redaction rule remains enabled.
