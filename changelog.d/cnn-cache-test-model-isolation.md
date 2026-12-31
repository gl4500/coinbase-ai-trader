- `test_cache_skips_fetch` now pins the agent's cached-model digest to the current model
  identity. Before, an earlier test that loaded a real `backend/xgb_model.json` from disk left a
  model fingerprint set, so the agent cleared its cache and the test failed in checkouts that hold
  the model file (the main checkout's pre-commit hook), though not in CI. Test-only change.
