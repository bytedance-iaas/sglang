# Serving incident response

## Triage

1. Confirm the affected deployment, request path, model, backend, and version.
   Compare the affected time window with the last rollout. Keep request bodies,
   authorization headers, and credentials out of the incident record.
2. Use [Production metrics](../docs/references/production_metrics.mdx) to
   compare the request queue, running requests, token throughput, time to first
   token, and time per output token with the previous healthy window. If
   tracing is already enabled, use [Production request tracing](../docs/references/production_request_trace.mdx)
   to correlate gateway, prefill, and decode activity.
3. For startup failures, use the first worker exception to distinguish model
   loading, memory limits, and distributed initialization failures. For rising
   latency, compare queue growth with active request count and token
   throughput before deciding where the bottleneck is.

## Mitigation and recovery

Pause the affected rollout. Use the deployment platform to drain unhealthy
replicas and restore the last known good image, model revision, and launch
configuration when the regression follows a release. Keep healthy replicas
serving and preserve redacted logs and traces before replacing workers.

After restoration, verify readiness and send a representative request through
the normal gateway. Confirm error rate, queue length and token latency return
to their healthy ranges under normal traffic. Record the restored revision,
mitigation time, follow-up owner, and any degraded backend or feature.
