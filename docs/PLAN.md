# Upgrade log

- [x] Audit and restore. Flask, ta, 18 NSE symbols and 60×15 BiLSTM inputs are reusable. The loader always selected H5, seven overlapping predictions were treated as accuracy, the 52-week range used 52 sessions and the rule-based confidence score was uncalibrated. Legacy weights lack a reproducible training cutoff. Keep the originals for reference.
- [x] Isolate an upgrade branch and fast-forward to upstream e7db386. No tracked training notebooks, database, tests, scheduler or deployment manifest existed.
- [x] Validate a reproducible synthetic feed and private adjusted feed. Train offline and compare direct 1/5-session models on common chronological splits.
- [x] Persist immutable issues and resolve outcomes. Provide grounded research and accessible charts.
- [x] Verify 26 tests, Chrome desktop and mobile, resource use and Neon migrations. Render is live. The signed GitHub refresh ran successfully for 18 symbols. The initial ledger holds 144 pending forecasts. See the operations guide and methodology.
