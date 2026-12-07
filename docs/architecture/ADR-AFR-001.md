---
id: ADR-AFR-001
title: "Expose existing governance and narrowly disable inapplicable checks"
type: decision
tags: [technical-design, repository-governance]
status: accepted
owner: "@merrymercy"
---

# ADR-AFR-001: AFR L2 remediation

This technical design review covers `REQ-AFR-001`.

## Background and decision basis

SGLang already has mature GitHub CI, CODEOWNERS, registered tests, release
workflows, and developer documentation, but AFR only recognizes a subset of
their current locations. The repository is also a Python/Rust/CUDA project with
small auxiliary modules, so technology-specific assumptions can misclassify it
as a Go or OpenAPI service.

## Decision conclusion

Add a short root agent guide, stable root command wrappers, and compact
repository-local indexes for architecture, rules, environments, and release
qualification. Keep the existing project documents as the detailed sources of
truth.

Use criterion-level skips for mismatched detector assumptions. Skip a whole
parent only when its contract model is not used by the repository. Every skip
is documented in `docs/rules/afr-rule-disposition.md`.

## Considered alternatives

1. Generate the full AFR scaffold. Rejected because it creates placeholder
   modules and duplicate process documents with no upstream meaning.
2. Change CODEOWNERS or CI solely to satisfy static keywords. Rejected because
   those files affect real review and test behavior.
3. Disable all failing checks. Rejected because it would hide actionable gaps
   and inflate the score without improving repository usability.

## Consequences

The change remains documentation and developer tooling only. Future scans must
use the pinned AFR baseline and review the skip list when the repository adopts
a new contract, release, or deployment model.
