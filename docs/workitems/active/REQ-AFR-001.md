---
id: REQ-AFR-001
title: "Make repository maturity evidence explicit"
owner: "@merrymercy"
status: active
tags: [requirement, repository-governance]
---

# Repository maturity evidence

## Product requirement

Contributors and coding agents need a short, repository-local route to the
existing setup, build, lint, test, review, release, and operational rules. The
repository must satisfy the applicable L2 maturity checks without claiming
support for governance mechanisms that do not fit this open-source,
multi-backend project.

## Acceptance criteria

- Required L2 checks pass under AFR 1.4.0.
- Every applicable L2 dimension reaches at least 80%.
- Any skipped criterion has a repository-specific rationale and is narrower
  than the parent rule whenever possible.
- The remediation does not change runtime behavior.

## Non-goals

- Replacing upstream contribution, CI, or release documentation.
- Introducing OpenAPI as a second contract system.
- Claiming production log-retention settings owned by downstream deployments.

## Technical design review

The reviewed decision and its rationale are recorded in
[`ADR-AFR-001`](../../architecture/ADR-AFR-001.md).
