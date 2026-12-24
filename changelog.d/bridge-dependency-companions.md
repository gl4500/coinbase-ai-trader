- Raise the bridge project's Python floor to 3.11 and declare uv 0.11.33, matching
  the observed runtime/tool, under the operator-delegated joint dependency plan.
  Replace the stale aiohttp, OpenTelemetry API/SDK/semantic-conventions and certifi
  lock proposals with targeted updates from main, without the unrelated ONNX downgrade.
- Add isolated Windows Python 3.11 frozen-lock CI with paths initialized on the runner,
  and bridge/dependency tests. Linux and Python 3.12/3.13 are not end-to-end tested by
  this job. Operational coordination services, their
  installed environment, agent hooks and built-in observability stay unchanged.
