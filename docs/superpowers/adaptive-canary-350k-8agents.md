# Adaptive Fast: production baseline

Accepted and deployed <DATE_TIME_15> (Europe/Belgrade). One synchronous
rule-and-signature path in Direct and Router, one external MiniLM learner,
one shared authenticated-encrypted disk queue. No synchronous inference.

## Active configuration

| Component | State |
|---|---|
| Direct | `127.0.0.1:8401`, Fast |
| Router | `127.0.0.1:8402`, Fast |
| Learner | `privaite-learning-local`, network none |
| Signature DB | `/state/signatures.db`, read-only proxy connections |
| Backlog | `/state/signatures.db.learning-queue.sqlite3`, 1 GiB accounting |
| State volume | `privaite-learning-local-db` |
| Production image | `localhost/privaite:prod` (26649b8db572, source commit b985c86; rollback `:prev` is a002218a434e, commit 889b23f) |

For the optional one-time legacy signature cleanup, follow the stop, queue-drain,
backup and recovery procedure in [configuration](../configuration.md#one-time-legacy-signature-cleanup).
Never reset a live learner or active proxy producers.

The deployment repository's `pii-policy.yaml` is authoritative. Both proxies
use `pre_scan: false`, `foreground_profile: fast`, `external_learner: true`,
`database_read_only: true`, and `learning: true`. Contextual and dictionary
name recognition, structured credentials, configured structured recognizers,
custom rules and restoration remain enabled. Only the learner loads MiniLM.
The shared learner runs with the same Fast profile. Both paths exclude
`DATE_TIME`, and new signatures for `PERSON`, `ORGANIZATION` and
`DEMOGRAPHIC` require a score of at least 0.8 in the standalone learner.

## Reproduce the accepted baseline

`docker-compose.canary.yml` configures 8 simultaneous agents ? 350,000
MiniLM-tokenizer tokens, eight seeded signatures, three synthetic credentials
per leaf and two exact request waves. The loopback stub asserts that the
synthetic credentials/email are absent upstream and restores an echoed leaf.
No real user data, providers or external networking are used. Run using the
cached local base image and model volume:

```sh
podman build --format docker --pull=never --network none -f scripts/Containerfile.canary -t localhost/privaite:adaptive-canary-current .
podman run --rm --network none --env PRIVAITE_ADAPTIVE_PRE_SCAN=false --env PRIVAITE_ADAPTIVE_FOREGROUND_PROFILE=fast --env CANARY_SESSION_RESTORE=1 --env CANARY_AGENTS=8 --env CANARY_CONTEXT_TOKENS=350000 --env CANARY_SEED_SIGNATURES=1 --env CANARY_SECRET_FIXTURE=1 -v privaite-hf:/home/privaite/.cache/huggingface:ro --no-healthcheck localhost/privaite:adaptive-canary-current python /app/scripts/adaptive_canary_benchmark.py
```

Initial Fast acceptance measurements (coverage-aware shared queue):

| Wave | To upstream p50 | To upstream max | Round-trip max | Proxy/benchmark CPU |
|---|---:|---:|---:|---:|
| Cold | 12.909 s | **12.972 s** | 12.989 s | 13.755 s |
| Exact replay | 3.924 s | **3.969 s** | 3.985 s | 4.017 s |

All 280 unique learner jobs accepted, zero drops or errors; all 16 HTTP,
synthetic scrubbing and restoration assertions passed. The queue was not
fully drained during timing. CPU excludes the separate learner process.

## Deployment acceptance

- Both production `/ready` checks passed, and `/stats` confirmed Fast,
  no pre-scan, external learner and read-only signatures.
- Router preserved its 90 model aliases. Synthetic live chat and streaming
  returned HTTP 200 and restored all test values.
- Learner is healthy, original database and key retained, queue drained
  after the first production requests, no drops/errors observed at acceptance.
- `localhost/privaite:prev` and deployment `config/prev` retain rollback.
  The acceptance snapshot is `config/fast-rollback-20261211-002754`.

The measured fixture success is not universal PII or secret recall. Unknown
values may pass before learning and some may never be learned. Foreground
rule/lookup/anonymization errors still block forwarding. Queue ciphertext,
keys, production inputs and backups must not enter Git.

## Signature index benchmark

Only signature lookup changed: a complete budgeted HMAC index for small
stores, the existing SQLite/LRU for larger ones, and revision checks before
publishing a verdict. No change to detection grammar, learner or policies.

Synthetic paired lookup benchmark, 455 rows / 49 active shapes, alternating
the two implementations over identical texts in one isolated Linux process
(median of seven warm runs; CPU time, not end-to-end latency):

| Workload | SQLite/LRU CPU | Complete index CPU |
|---|---:|---:|
| Repetitive prose, 186,713 characters | 133.50 ms | 107.39 ms |
| Unique code-like text, 465,017 characters | 69.94 ms | 59.36 ms |
| Unique matching-length tokens, 360,094 characters | 108.21 ms | 83.98 ms |

Exact entity/span/type parity held in all repeats. Accounted persistent
signature cache fell from 11–18 MB to 243,880 bytes in these workloads.
An isolated full 8×350k canary using the same 455 synthetic rows passed all
16 HTTP, scrub and restore assertions and accepted all 280 queue jobs.
Maximum upstream time was 16.933 s cold and 3.215 s replay. A sequential
control with the old image measured 38.502/5.184 s; that control was slower
than the earlier 23.770/4.087 s research run, so host load varied and the
wall-time difference is not attributable solely to the index. The paired
CPU measurements above are the more reliable isolated comparison.
The oversized-store path was also checked after a bounded SQLite row-count
preflight replaced attempted partial index construction: 12,020 rows and
20 external commits, paired median scan CPU 7.884 ms without the preflight
and 8.053 ms with it (+0.169 ms), with exact parity and no partial index.

## Date policy rollout

The production rollout on 2026-12-11 kept the key, queue and seven-day
restoration database. A verified SQLite snapshot preceded removal of
70 learned date signatures. A follow-up check found zero date signatures
and all 604 other rows from the snapshot in the live store.
The corresponding 8×350k canary passed all 16 requests with zero queue
drops or errors. Maximum round-trip times were 13.102 s cold and 2.823 s
on exact replay.

## Learner precision experiment

An isolated 34-document synthetic corpus exercised permission labels,
technical terms, names and credentials. Each trial learned into a separate
empty signature database and checked repeat detections.

| Learner | False signature hits | Additional names | CPU on the same 20,138-character fixture |
|---|---:|---:|---:|
| MiniLM int8 | 22 | 9/19 | 2.44 s |
| MiniLM int8, 0.8 for the three contextual types | 6 | 9/19 | Same inference pass |
| MiniLM fp32 | 10 | 8/19 | 4.18 s |
| Privacy Filter Q4 | 8 | 19/19 | 57.34 s |

All four retained the two additional test credentials. In the dedicated
three-type run, 34 signatures were written and the repeat scan found six
false hits: three `PERSON` and one each of `DATE_TIME`, `ORGANIZATION` and
`RECORD_ID`. The count measures occurrences on the repeat scan. The broader
non-credential filter produced five false hits on the 34-document set and
lost one correct `RECORD_ID` match in an extended trial. These results
describe the synthetic corpus and one host.
