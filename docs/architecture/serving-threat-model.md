# Serving threat model

Protect request data, model artifacts, package and image integrity, and the
availability of gateway and worker processes.

| Boundary | Threat | Control and review evidence |
| --- | --- | --- |
| Client to gateway or worker | Unauthenticated calls and oversized or excessive requests can expose resources or exhaust serving capacity. | Restrict access at the deployment boundary, verify access and request limits where configured, and test capacity and rejection behavior. |
| Model and dependency loading | Unreviewed artifacts and executable model code can change the trusted runtime. | Pin reviewed revisions and avoid enabling trust for remote model code unless the source was reviewed. Check artifact provenance before deployment. |
| Gateway to distributed workers | An exposed worker endpoint can bypass gateway controls. | Keep worker interfaces on restricted networks. Verify that the expected client-facing path is the only route available to callers. |
| Logs and request tracing | Request data or credentials can leak through diagnostics. | Limit diagnostic access, redact sensitive fields, and use request IDs and resource timings for correlation. |

When reviewing a new entry point or dependency, document the affected boundary
and the test or deployment configuration that verifies the relevant control.
