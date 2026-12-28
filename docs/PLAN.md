# Upgrade log

- [x] Audit and restore. Flask, ta, 18 NSE symbols and 60×15 BiLSTM inputs are reusable. The loader always selected H5, seven overlapping predictions were treated as accuracy, the 52-week range used 52 sessions and the rule-based confidence score was uncalibrated. Legacy weights lack a reproducible training cutoff. Keep the originals for reference.
- [x] Isolate an upgrade branch and fast-forward to upstream e7db386. No tracked training notebooks, database, tests, scheduler or deployment manifest existed.
- [ ] Validate a reproducible synthetic feed and private adjusted feed. Train offline and compare direct 1/5-session models on common chronological splits.
- [ ] Persist immutable issues and resolve outcomes. Provide grounded research and accessible charts.
- [ ] Verify tests, browser flows, resource consumption, migrations and free deployment. Record results and operational limits.
