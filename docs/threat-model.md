---
description: >-
  What PrivAiTe protects against and what it does not: local pseudonymization,
  missed detections, unrecognized secret formats, the agent itself in gateway
  mode, and what the optional detection cache keeps in memory.
---

# Threat model

The [README](https://github.com/crp4222/PrivAiTe#threat-model) carries the short
version. This page is the full one.

PrivAiTe performs **local pseudonymization**, not guaranteed anonymization. Detection runs on your machine; the real ↔ placeholder mapping lives in memory only for the duration of a request and is dropped afterwards.

Identical ONNX windows can reuse detection predictions within that same scrub
operation. This bounded cache contains salted input hashes and detection labels/
scores only, uses the current text's offsets, and is cleared on completion or
cancellation. It does not retain input text, token IDs or mappings between requests.
See [request-local window reuse](configuration.md#repeated-onnx-windows-within-one-request).

**If you enable the shared MiniLM window cache**
(`pii.detectors.minilm.shared_window_cache_max_windows`, zero by default),
the same salted exact-input hashes and token labels/scores survive across
requests to that detector. The LRU is bounded by the configured window count;
entries expire after the configured TTL (default five minutes) from insertion.
An expired entry is never served and is swept at the next write (idle processes
can retain expired metadata until then or shutdown). Shutdown and model
reinitialization clear the cache; late writes to a closed cache are rejected.
No token IDs, text, offsets, raw logits, mappings or anonymized output are
retained in this cache, and nothing is written to disk. A process-memory
attacker gains evidence about candidate token sequences and their detected
labels. Requests from different users share the cache, so timing can reveal
whether a candidate window was recently processed. Leave it disabled if these
risks matter. Per-request mapping and policy enforcement are unchanged.

**What it protects against:** the LLM provider storing, training on, or logging your raw PII. The provider receives placeholders (`<PERSON_1>`, …) for everything the detector catches, across message content, tool-call arguments, and multimodal text.

**What it does NOT protect against:**

- **PII the detector misses.** Detection is statistical and never 100% (see the [benchmark](https://github.com/crp4222/PrivAiTe#benchmark)). A name it doesn't recognize reaches the provider. Treat the output as best-effort, not a guarantee.
- **Unrecognized secret formats.** Context changed the model's predictions in the historical log benchmark. 0.5.0 adds rules for common credential assignments, URI passwords and bearer headers, including that fixture's field names. Unknown names, encoded or split values, and bare values without their field context can still survive; since 0.7.1 a bare copy is covered when the same request showed the value in a recognized field first. This affects every surface that uses the engine. Supported formats and remaining boundary limits are in [detection](detection.md).
- **Re-identification from context.** Even with names replaced, the surrounding text can stay identifying ("the CEO of `<ORG_1>` who resigned in March").
- **A compromised local machine.** The mapping and raw text live in local memory; this is not a defense against a local attacker.
- **The provider correlating** requests within a session.
- **A model inventing replacement values.** Restoration requires the model to
  preserve the placeholder. The [English agent instructions](placeholder-instructions.txt)
  help a cooperative model copy placeholders, including in tool arguments; they
  cannot enforce its behavior or repair a missed detection.
- **The agent itself, in [gateway mode](gateway.md).** The CLI keeps the real values in its own context and local transcripts; only the traffic to the provider is scrubbed. And the agent's own prompt (the Anthropic `system` field, the Responses `instructions` field) is relayed unscanned, so PII in your `CLAUDE.md` or injected project context reaches the provider.

**If you enable the detection cache** (`pii.detection_cache`, off by default), one nuance is added to the promise above. The detection cache does not retain reversible mappings (the separate opt-in local restoration store has a different trust model). But the cache keeps PII-derived **metadata** in process memory for up to its TTL (default 30 minutes) after a request ends: salted BLAKE2b hashes of recently scanned text fragments, plus the positions, types, scores and detector sources of the PII spans found in them. An expired entry is never served again; it is removed from memory on the first cache write after its expiry, and the whole cache is cleared at shutdown, so only a process that goes completely idle keeps its last (expired, unusable) entries longer, until that next write or shutdown. No text, no PII values, no anonymized output, and nothing on disk. The honest delta: an attacker who can already read process memory (who today sees every in-flight request and its full mapping) additionally gains, for up to the TTL after traffic stops (longer only in the idle-process case above), (a) confirmation that a specific candidate text was recently processed, since the hash salt sits in the same memory, and (b) the positions and types of PII inside documents they obtained elsewhere. They gain no raw values and no ability to reverse placeholders. In multi-user deployments there is also a dedup timing side channel: the cache is shared across auth keys, and a cache hit is observably faster than a miss, so one user can in principle probe whether an exact text was recently sent by another. Leave the cache off if any of this matters for your deployment; enable it for [agent CLI sessions](gateway.md), where it removes the cost of re-scanning the entire resent conversation on every turn.

Overlapping detection-cache misses for the same text in one event loop also
share a detector run; the same cross-user timing caveat applies. Waiters receive
span metadata and reconstruct their own entities and mapping.

The optional [gateway token-count cache](gateway.md#optional-exact-token-count-reuse)
retains salted effective-request digests, integer counts and timestamps only.
It scopes reuse to the forwarded credentials and headers; it does not retain
credentials or prompt bytes. Hits bypass provider credential revalidation until
expiry, so leave it disabled when immediate revocation is required.

Optional [gateway stage logs](gateway.md#optional-stage-timing-logs) expose
per-request timing and counts of reversible aliases and visible numbered
placeholders. They can reveal that a request or its restoration history
contained mappings, but do not include aliases, hashes, values, or text.

## Local persistent restoration (opt-in)

`pii.session_restore` changes the retention guarantee: reversible original
values and their stable aliases are retained locally as authenticated AES-GCM
ciphertext, with independent HMAC-derived indexing/encryption keys. Decrypted
records are cached in bounded process memory. Seven days is the maximum TTL
since last issuance, not since any unrelated request. Expired records are
never loaded for restoration and are swept every minute while running, or at
startup after downtime. Secure-delete is not a promise of forensic erasure.
The database exposes counts, timestamps, encrypted lengths and keyed equality.
Do not synchronize or back up this database; a holder of the key and database
can recover historical originals, including any reversibly masked secrets.

This deliberately trusts every client of the loopback-only proxy as one
operator unless an optional private local session key is provided. Local
processes can recover known aliases from this shared history. Do not expose the
listener through tunnels, forwarding proxies, shared hosts or remote-access
services. It is not tenant isolation. The explicit header is a bearer capability,
not user authentication. Provider-retained context can now correlate stable
aliases across requests; aliases are scoped to the local history and anonymization
policy. Changing that policy creates a new history namespace. Only numbered reversible
placeholders are persisted, and values detected with irreversible methods in a
request are removed from that history. A current input literal is not restored
from history; signed assistant thinking and Responses reasoning summaries are opaque provider
context and are preserved unchanged. Unknown or modified aliases still cannot be recovered.
Default configurations retain request-only behavior. pytest inspection and
count-tokens calls do not write mappings.

## Adaptive Fast production profile

The production profile performs mandatory structured-secret and name rules,
configured structured recognizers, dictionaries, custom patterns and exact
signature lookup before forwarding. Detection, lookup and anonymization
errors block the request. MiniLM runs only in one local background learner.
**Unknown PII, including unrecognized credentials and names, may reach the
provider before learning.** Learning may lag, fail, produce false positives
or yield spans that cannot be represented as searchable signatures. It cannot
retroactively protect a forwarded request or guarantee subsequent masking.

The signature database retains keyed exact-value digests, entity types and
shape/length metadata across restarts, not source values or reversible maps.
The projects in a deployment share one namespace: learned detections and
false positives can affect every project. A key holder can test candidate
values offline; clients may infer membership from redactions or timing.
Keep the database, key and learner within the same trusted boundary, restrict
access, and separate unrelated users or organizations. External commits
invalidate reader verdict caches. Raw rule and secret span caches retain only
salted hashes and metadata; the signature scanner's bounded scan-local memo
uses source offsets and exact equality checks against live text.
Small signature stores may retain a complete in-memory index of the existing
database HMAC digests and entity types within the configured signature cache
budget. It contains no additional source values or candidate text, is cleared
on revision change and shutdown, and is never used when only partially loaded.

The shared queue stores AES-256-GCM authenticated ciphertext, not cleartext,
with domain-separated keys and random nonces. The key holder can decrypt
unfinished requests. Job lengths, counts, timing and keyed equality remain
observable; crashes leave pending jobs for the next run. The producer memo
holds only bounded keyed digests and span offsets. Keep state and key private;
exclude the queue from backups and synchronization. The learner deletes jobs
only after successful learning, using SQLite secure-delete, which does not
guarantee forensic erasure on SSDs or copy-on-write filesystems. The 1 GiB
accounting budget is not a physical filesystem quota; finite storage can
reject tasks, and this is observable in producer counters.

The proxies open signature connections read-only and the encrypted queue as
producers. The single learner holds the consumer lock and writes signatures.
These are application roles, not filesystem isolation against a compromised
proxy: the shared key and writable state volume are trusted. The key mount is
read-only in proxies. No provider verification or runtime catalog downloads
are used by the structured-secret rules.

For GDPR/HIPAA: treat this as pseudonymization + transfer minimization, not anonymization. If you need irreversible removal, use `method: "redact"`; the shipped configs already do that for `SECRET` and mask `CREDIT_CARD`, per-type, on top of reversible placeholders for everything else ([entity overrides](configuration.md#entity-overrides-per-type-methods)). Audit it on your own data: [docs/verify.md](verify.md).
