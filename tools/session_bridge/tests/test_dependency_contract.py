"""Pin the supported bridge runtime and isolated frozen-validation boundary."""

from __future__ import annotations

import importlib.metadata
import ssl
import tomllib
import unittest
from pathlib import Path

_BRIDGE = Path(__file__).resolve().parents[1]


class DependencyContractTests(unittest.TestCase):
    def test_supported_floor_and_generator_are_explicit(self) -> None:
        project = tomllib.loads((_BRIDGE / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(project["project"]["requires-python"], ">=3.11,<3.14")
        self.assertEqual(project["tool"]["uv"]["required-version"], "==0.11.33")
        self.assertEqual(project["project"]["dependencies"], ["crewai==1.15.22", "mcp==1.28.1"])

    def test_targeted_lock_versions_and_telemetry_cohort(self) -> None:
        lock = tomllib.loads((_BRIDGE / "uv.lock").read_text(encoding="utf-8"))
        expected = {
            "aiohttp": {"3.14.4"},
            "opentelemetry-api": {"1.45.2"},
            "opentelemetry-sdk": {"1.45.2"},
            "opentelemetry-semantic-conventions": {"0.66b2"},
            "certifi": {"2026.10.18"},
            "onnxruntime": {"1.30.0"},
        }
        for name, versions in expected.items():
            self.assertEqual(
                {p["version"] for p in lock["package"] if p["name"] == name}, versions, name
            )

    def test_ci_sync_is_frozen_and_isolated_from_operational_runtime(self) -> None:
        import yaml

        workflow = _BRIDGE.parents[1] / ".github/workflows/bridge-tests.yml"
        job = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["bridge-tests"]
        for value in job["env"].values():
            self.assertNotRegex(str(value), r"\$\{\{\s*runner\.")
        commands = "\n".join(step.get("run", "") for step in job["steps"])
        self.assertIn("UV_PROJECT_ENVIRONMENT=$RUNNER_TEMP/bridge-venv", commands)
        self.assertIn("UV_CACHE_DIR=$RUNNER_TEMP/bridge-uv-cache", commands)
        self.assertIn('>> "$GITHUB_ENV"', commands)
        self.assertIn("uv==0.11.33", commands)
        self.assertIn("uv lock --check --offline", commands)
        self.assertIn("uv sync --frozen --no-dev --no-install-project", commands)
        self.assertIn("uv run --frozen --no-sync", commands)
        self.assertIn("unittest discover -s tools/session_bridge/tests", commands)
        self.assertNotIn(".coordination-runtime", commands)
        self.assertNotIn("install_hooks", commands)

    def test_ci_discovery_can_import_source_and_bridge_scripts(self) -> None:
        import yaml

        workflow = _BRIDGE.parents[1] / ".github/workflows/bridge-tests.yml"
        job = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["bridge-tests"]
        self.assertEqual(
            set(job["env"]["PYTHONPATH"].split(";")),
            {
                "${{ github.workspace }}/tools/session_bridge/src",
                "${{ github.workspace }}/tools/session_bridge",
            },
        )

    def test_ci_target_matches_observed_windows_runtime(self) -> None:
        import yaml

        workflow = _BRIDGE.parents[1] / ".github/workflows/bridge-tests.yml"
        job = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["bridge-tests"]
        self.assertEqual(job["runs-on"], "windows-latest")
        self.assertEqual(job["defaults"]["run"]["shell"], "bash")
        self.assertIn('/Scripts/python.exe"', "\n".join(s.get("run", "") for s in job["steps"]))


class InstalledDependencyTests(unittest.TestCase):
    def test_installed_cohort_matches_frozen_targets(self) -> None:
        for name, version in {
            "aiohttp": "3.14.4",
            "opentelemetry-api": "1.45.2",
            "opentelemetry-sdk": "1.45.2",
            "opentelemetry-semantic-conventions": "0.66b2",
            "certifi": "2026.10.18",
        }.items():
            self.assertEqual(importlib.metadata.version(name), version, name)

    def test_sdk_exports_a_local_span_without_global_provider_change(self) -> None:
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        provider = TracerProvider()
        exporter = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        try:
            with provider.get_tracer("bridge-contract-test").start_as_current_span("local"):
                pass
            self.assertEqual([span.name for span in exporter.get_finished_spans()], ["local"])
        finally:
            provider.shutdown()

    def test_certifi_bundle_loads_with_certificate_verification(self) -> None:
        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)
        self.assertGreater(context.cert_store_stats()["x509_ca"], 0)


class AsyncDependencyTests(unittest.IsolatedAsyncioTestCase):
    async def test_aiohttp_session_lifecycle_without_network_request(self) -> None:
        import aiohttp

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1)) as session:
            self.assertFalse(session.closed)
        self.assertTrue(session.closed)


if __name__ == "__main__":
    unittest.main()
