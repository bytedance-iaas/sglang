---
title: "Repository governance rules"
description: "Scope-specific code quality, version, branch, and logging rules."
related_repos: [bytedance-iaas/sglang]
owner: "@merrymercy"
---

# Repository governance rules

## Applicable scope

These repository-specific rules apply to `bytedance-iaas/sglang`. Detailed
contribution mechanics remain in the contribution guide, GitHub workflows, PR
template, and maintainer guide.

## Code quality governance

- `pre-commit run --all-files` is the local lint and formatting entry point.
- `.github/workflows/lint.yml` is the CI quality gate and checks source,
  documentation links, and repository authoring contracts.
- Behavior changes require focused unit tests and the applicable hardware CI.
  Coverage or a selective CPU test does not replace backend-specific evidence.

## API design rule

SGLang's OpenAI-compatible HTTP surface is governed by the entrypoint handlers,
protobuf definitions, compatibility tests, and public API documentation.
OpenAPI/Swagger artifacts are not a contract source for this repository and
must not be introduced as a second, drifting definition. Handler or protobuf
changes require compatibility review and focused request/response tests.

## Version and branch management

Stable release versions use semantic version tags (`vX.Y.Z`). Release tags are
created only after the release branch has completed its qualification process.
Feature and fix work uses topic branches and targets the maintained development
branch selected by the repository owner. CI validates the target branch and tag
inputs before publishing packages or images.

## Logging rules

Runtime logs must be structured enough to identify the request, component,
rank, and failure stage. Secrets, tokens, credentials, private model paths, and
user payloads must be redacted or omitted. New log fields should reuse existing
request and trace identifiers so distributed failures remain correlatable.

Retention, export, and audit storage are deployment responsibilities. The
library repository does not claim a downstream operator's retention period.
