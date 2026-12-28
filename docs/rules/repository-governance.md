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


## Issue triage and code review

An issue accepted for work should include a triage owner, a target date (DDL),
and an up-to-date state. The owner records the affected component, a runnable
reproduction or acceptance condition, and links the implementing PR. Update the
state as it moves through triage, implementation, and verification. Use the
existing GitHub issue templates for the initial report.

Use the [maintainer guide](../../.github/MAINTAINER.md) to route code review.
Block a PR on reproducible correctness issues, incompatible API or model
behavior, exposed credentials, and missing required validation for changed
backends. Cite the affected file or test, expected behavior, and a way to
verify the proposed fix. Mark style suggestions as non-blocking. Resolve
blocking findings with evidence before merge.

## Dependency admission

A new dependency or version bump needs a reason and an owner. Check its
license, supported Python and accelerator versions, compatibility with the
existing build matrix, and how it will be removed or rolled back. For a
runtime service dependency, document the timeout and failure behavior, then
test startup and request handling when the dependency is unavailable. Run the
applicable build and backend CI before merging.

## Release gate and open source packages

Before cutting a release tag, resolve release-blocking defects and record the
selected source revision, supported backends, relevant CI and smoke results,
and the last known good release. Keep unverified variants out of that release.
Use the relevant artifact workflow and check that version, architecture and
artifact provenance match the source revision.

The [upstream PyPI workflow](../../.github/workflows/release-pypi.yml) is gated
to the upstream repository. This fork publishes its applicable images through
the [fork image workflow](../../.github/workflows/bytedance-release-docker.yml)
subject to its repository and version conditions. Review release notes,
packages and images for credentials, local paths and private artifacts before
publishing. A maintainer with access to the applicable release workflow
records the publish decision and the rollback artifact.
