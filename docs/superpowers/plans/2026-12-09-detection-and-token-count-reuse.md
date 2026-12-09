# Detection and Token Count Reuse Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans and test-driven-development. Steps use checkbox syntax.

**Goal:** Reduce duplicate local detector work and exact Anthropic count requests without storing prompt copies.

**Architecture:** Coalesce overlapping exact detection-cache misses in the same event loop; publish only immutable span metadata and reconstruct per caller. An opt-in, route-local TTL/LRU holds exact token counts after successful scrub and authenticated upstream success.

**Tech Stack:** Python asyncio, BLAKE2b, OrderedDict, HTTPX, FastAPI, pytest, Podman.

**Spec:** User-approved single-flight and exact count caching; AGENTS.md privacy invariants.

## Global Constraints
- No new dependencies or retained prompts, credentials, anonymized payloads or mappings.
- Detection policy, per-request block and restore semantics, distinct-text concurrency unchanged.
- Token count off by default; 4096 entries maximum by default, 60-second TTL; only authenticated text requests with a successful scrub and exact integer response qualify. Cache scope includes exact effective request and provider URL; no upstream authentication revalidation during the TTL.
- No publishing or deployment until isolated real-detector canary passes. Production deployment uses existing locking, backups and rollback.

## Review Focus
- Owner cancellation, waiter cancellation, failed computation, and requests on different loops: no stale entry or shared mutable result.
- Cache eviction or expiry while an overlapping waiter resumes: use the completed span metadata, not a second lookup.
- Credential, beta, model, query, upstream and request changes: independent counts.
- Unknown response shape, unsuccessful response, absent credentials, remote-media inputs and non-count routes: normal relay without cache reuse.
- Cache hit still scans and applies block gate; counts never store request text or provider headers.

### Task 1: Detection reuse

Files: `privaite/pii/engine.py`, `tests/test_pii/test_detection_concurrency.py`, detection cache documentation.
- [ ] RED: simultaneous identical requests (limit None or >1) call detector once; distinct requests overlap; test error and cancellation paths and independent results.
- [ ] GREEN: `_detect_all_detailed` lookup by existing key; use per-loop/key future carrying `CachedDetection` or safe completion status. Owner runs detection under existing concurrency limit; shield waiters, retry if owner cancelled, fail closed on detection error. Always remove flight. No background owner work.
- [ ] Verify detection cache, concurrency, allow list, integrations, and engine callers.

### Task 2: Exact count reuse

Files: `privaite/config/schema.py`, `privaite/gateway/routes.py`, `privaite/gateway/count_cache.py`, gateway tests and config docs.
- [ ] RED: repeated authenticated count request returns first count, changed key dimensions and unsuccessful responses always reach upstream, default off, short TTL and bounded eviction.
- [ ] GREEN: `gateway.count_tokens_cache` config (`enabled`, `max_entries`, `ttl_seconds`); route-local cache keyed by salted digest of effective request headers, URL and scrubbed body. Store only nonnegative integer from exact successful JSON shape. Preserve misses and error/restore handling; cache-hit response has no stale provider headers.
- [ ] Verify gateway/config tests, Ruff, mypy and generated docs.

### Task 3: Canary and promotion

- [ ] Independent review of both paths.
- [ ] Build layered candidate from current production image. Isolated loopback-only canary with real detectors, synthetic PII, exact counts and restored SSE; compare duplicate and distinct detection work and bounded memory.
- [ ] If canary passes, snapshot production image/config, take deployment lock, enable count caching, replace each role with readiness and smoke gates. Automatically restore previous image/config/container names if any gate fails. Confirm both ports and effective config; report measured results, no remote push.
