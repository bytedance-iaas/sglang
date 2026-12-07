# SGLang agent guide

This file is the short repository entry point for coding agents. It points to
the existing project sources of truth instead of duplicating detailed product
or platform documentation.

## Read before changing code

- Start with `README.md` and the contribution guide at
  `docs/docs/developer_guide/contribution_guide.mdx`.
- Use `.github/CODEOWNERS` to find reviewers for the paths you change.
- Treat `python/sglang/srt/entrypoints/` and protobuf definitions as public API
  contracts. Keep compatibility and add focused tests for behavior changes.
- Follow the repository architecture and module boundaries documented in
  `docs/architecture/repository.md`.

## Standard commands

The root `Makefile` provides discoverable wrappers around the commands already
documented by the project:

```bash
make bootstrap  # install the editable Python package and development extras
make build      # build the Python distribution
make lint       # run the configured pre-commit checks
make test       # run the registered unit-test suite
make verify     # run lint and unit tests
```

SGLang supports several accelerator backends. Select the documented backend
environment before running build or test commands; a single host is not
expected to validate every hardware-specific path.

## Change and verification boundaries

- Keep changes focused. Do not modify generated files or vendored code unless
  the owning workflow explicitly requires it.
- Run the narrowest relevant test while iterating, then the applicable CI
  suite. Hardware-specific changes require the corresponding backend job.
- Never claim a command passed unless it was actually executed. Report skipped
  checks and environment limitations in the PR.
- Do not commit credentials, tokens, model licenses, private model paths, or
  production endpoints. Use repository or CI secret stores.

## Review and delivery

PRs require green applicable CI and review from the relevant CODEOWNERS. The
merge process remains defined by `.github/pull_request_template.md` and
`.github/MAINTAINER.md`. Version and release rules are documented in
`docs/rules/repository-governance.md`.
