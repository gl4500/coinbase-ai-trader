- The market recorder now polls Coinbase's public per-product endpoint for the nano perpetuals
  BIP-20DEC30-CDE and ETP-20DEC30-CDE every 5 minutes (funding rate, funding time, index price,
  open interest, margin), as `poll/coinbase_perp_BIP` and `poll/coinbase_perp_ETP`.
- The recorder's default WebSocket products now include both perpetuals next to BTC-USD and
  ETH-USD, so their level2 book and market trades are captured; `--products` still overrides.
- Public, unauthenticated, read-only data only. A published funding rate is a snapshot, not
  proof of the funding actually paid.
