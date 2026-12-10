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
| Production image | `localhost/privaite:prod` (850712e5a2f0 at acceptance) |

The deployment repository's `pii-policy.yaml` is authoritative. Both proxies
use `pre_scan: false`, `foreground_profile: fast`, `external_learner: true`,
`database_read_only: true`, and `learning: true`. Contextual and dictionary
name recognition, structured credentials, configured structured recognizers,
custom rules and restoration remain enabled. Only the learner loads MiniLM.

## Reproduce the accepted baseline

`docker-compose.canary.yml` configures 8 simultaneous agents ? 350,000
MiniLM-tokenizer tokens, eight seeded signatures, three synthetic credentials
per leaf and two exact request waves. The loopback stub asserts that the
synthetic credentials/email are absent upstream and restores an echoed leaf.
No real user data, providers or external networking are used. Run using the
cached local base image and model volume:

```sh
podman build --format docker --pull=never --network none -f scripts/Containerfile.canary -t localhost/privaite:adaptive-canary-current .
podman run --rm --network none --env PRIVAITE_ADAPTIVE_PRE_SCAN=false --env PRIVAITE_ADAPTIVE_FOREGROUND_PROFILE=fast --env CANARY_AGENTS=8 --env CANARY_CONTEXT_TOKENS=350000 --env CANARY_SEED_SIGNATURES=1 --env CANARY_SECRET_FIXTURE=1 -v privaite-hf:/home/privaite/.cache/huggingface:ro --no-healthcheck localhost/privaite:adaptive-canary-current python /app/scripts/adaptive_canary_benchmark.py
```

Final candidate measurements (coverage-aware shared queue):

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
