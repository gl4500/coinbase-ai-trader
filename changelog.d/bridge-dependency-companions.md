- Raise the bridge project's Python floor to 3.11 and declare uv 0.11.33, matching
  the observed runtime/tool, under the operator-delegated joint dependency plan.
  Replace the stale aiohttp, OpenTelemetry API/SDK/semantic-conventions and certifi
  lock proposals with targeted updates from main, without the unrelated ONNX downgrade.
- Add isolated Python 3.11 frozen-lock CI with paths initialized on the runner, and bridge/dependency tests. Python 3.12/3.13
  remain declared but untested by this job. Operational coordination services, their
  installed environment, agent hooks and built-in observability stay unchanged.
