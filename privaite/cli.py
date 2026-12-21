from __future__ import annotations

import ipaddress
import os
import sqlite3
from pathlib import Path
from typing import BinaryIO

import click
import uvicorn

from privaite.config.loader import load_config

# The documented quickstart is `python -m privaite --config privaite.yaml`, so
# the group runs the server when no subcommand is given. Turning this into a
# plain group would have broken every README, Dockerfile and compose file in
# the wild.


@click.group(invoke_without_command=True)
@click.option("--config", "config_path", default=None, help="Path to config YAML file")
@click.option("--host", default=None, help="Override server host")
@click.option("--port", default=None, type=int, help="Override server port")
@click.option("--reload", is_flag=True, help="Auto-reload on file changes (dev mode)")
@click.pass_context
def main(
    ctx: click.Context,
    config_path: str | None,
    host: str | None,
    port: int | None,
    reload: bool,
) -> None:
    if ctx.invoked_subcommand is not None:
        return
    serve(config_path, host, port, reload)


def serve(config_path: str | None, host: str | None, port: int | None, reload: bool) -> None:
    # uvicorn re-imports create_app() in the worker process, so the path has to
    # travel through the environment to reach the factory's load_config().
    if config_path:
        os.environ["PRIVAITE_CONFIG_PATH"] = config_path
    config = load_config(config_path)

    run_host = host or config.server.host
    if config.pii.session_restore.enabled:
        try:
            local = ipaddress.ip_address(run_host).is_loopback
        except ValueError:
            local = False
        if not local:
            raise click.ClickException("Session restore requires a loopback host")
    run_port = port or config.server.port

    click.echo(f"Starting PrivAiTe on {run_host}:{run_port}")
    click.echo(f"PII processing: {'enabled' if config.pii.enabled else 'disabled'}")
    click.echo(f"Providers: {len(config.providers)} configured")
    if reload:
        click.echo("Auto-reload enabled (dev mode)")

    uvicorn.run(
        "privaite.app:create_app",
        host=run_host,
        port=run_port,
        workers=config.server.workers,
        log_level=config.server.log_level,
        factory=True,
        proxy_headers=not config.pii.session_restore.enabled,
        reload=reload,
        reload_dirs=["privaite", "config"] if reload else None,
    )


@main.command("verify")
@click.option(
    "--preset",
    default="onnx",
    help="Detection preset to exercise (default: onnx, the shipped default).",
)
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output.")
def verify_command(preset: str, as_json: bool) -> None:
    """Send an agent-shaped request and print what the provider actually received.

    Runs entirely on 127.0.0.1 against a throwaway provider: no credential is
    used and nothing leaves the machine. Exits non-zero if any planted value
    reached the wire, so it works as a gate.
    """
    from privaite.verify import format_report, verify

    downloads = {"onnx": "~900 MB", "minilm": "~490 MB", "ultrafast": "~250 MB"}
    if preset in downloads:
        click.echo(
            f"Using preset {preset}; the detection model downloads once ({downloads[preset]}).",
            err=True,
        )

    result = verify(preset=preset)

    if as_json:
        import dataclasses
        import json

        payload = dataclasses.asdict(result)
        payload["ok"] = result.ok
        click.echo(json.dumps(payload, indent=2))
    else:
        click.echo(format_report(result))

    raise SystemExit(0 if result.ok else 1)


@main.command("adaptive-import")
@click.option("--database", required=True, type=click.Path(path_type=Path))
@click.option("--key-file", required=True, type=click.Path(path_type=Path))
@click.option("--cutoff", required=True, type=int)
@click.argument("input_file", type=click.File("rb"), default="-")
@click.pass_context
def adaptive_import_command(
    ctx: click.Context,
    database: Path,
    key_file: Path,
    cutoff: int,
    input_file: BinaryIO,
) -> None:
    """Import earlier sessions into a NEW database; run without network access."""
    import asyncio
    import json

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from privaite.pii.adaptive_import import import_records

    try:
        assert ctx.parent is not None
        config = load_config(ctx.parent.params["config_path"])
        result = asyncio.run(
            import_records(
                config.pii,
                input_file,
                database=database,
                key_file=key_file,
                cutoff=cutoff,
            )
        )
    except Exception:
        raise click.ClickException("Adaptive import failed; do not promote its database") from None
    click.echo(json.dumps(result))


def _read_value_lines(stream: BinaryIO) -> list[str]:
    lines: list[str] = []
    for raw in stream:
        value = raw.decode("utf-8").rstrip("\r\n")
        if value and not value.startswith("#"):
            lines.append(value)
    return lines


@main.group("signatures")
def signatures_group() -> None:
    """Value-free inspection and cleanup of an Adaptive signature store."""


@signatures_group.command("stats")
@click.option("--database", required=True, type=click.Path(path_type=Path))
@click.option("--key-file", required=True, type=click.Path(path_type=Path))
def signatures_stats_command(database: Path, key_file: Path) -> None:
    """Report signature counts by entity type without exposing values."""
    import json

    from privaite.pii.signatures import _INDEX_MAX_ROWS, SignatureStore

    try:
        with SignatureStore(str(database), key_file.read_bytes(), read_only=True) as store:
            by_kind = store.counts_by_kind()
    except Exception:
        raise click.ClickException("Signature store stats failed") from None
    total = sum(by_kind.values())
    click.echo(
        json.dumps(
            {
                "total": total,
                "in_memory_index_eligible": total <= _INDEX_MAX_ROWS,
                "by_kind": by_kind,
            }
        )
    )


@signatures_group.command("check")
@click.option("--database", required=True, type=click.Path(path_type=Path))
@click.option("--key-file", required=True, type=click.Path(path_type=Path))
@click.argument("input_file", type=click.File("rb"), default="-")
def signatures_check_command(database: Path, key_file: Path, input_file: BinaryIO) -> None:
    """Count how many input lines match stored signatures, without echoing values."""
    import json
    from collections import Counter

    from privaite.pii.signatures import SignatureStore

    try:
        values = _read_value_lines(input_file)
        by_kind: Counter[str] = Counter()
        matched_lines = 0
        with SignatureStore(str(database), key_file.read_bytes(), read_only=True) as store:
            for value in values:
                hits = store.detect(value)
                if hits:
                    matched_lines += 1
                    for hit in hits:
                        by_kind[hit.entity_type] += 1
    except Exception:
        raise click.ClickException("Signature store check failed") from None
    click.echo(
        json.dumps(
            {
                "checked": len(values),
                "matched": matched_lines,
                "by_kind": dict(by_kind),
            }
        )
    )


@signatures_group.command("forget")
@click.option("--database", required=True, type=click.Path(path_type=Path))
@click.option("--key-file", required=True, type=click.Path(path_type=Path))
@click.option("--kind", "kinds", multiple=True, help="Restrict removal to specific entity types")
@click.argument("input_file", type=click.File("rb"), default="-")
def signatures_forget_command(
    database: Path,
    key_file: Path,
    kinds: tuple[str, ...],
    input_file: BinaryIO,
) -> None:
    """Remove exact values (one per line) from the signature store, value-free."""
    import json

    from privaite.pii.signatures import SignatureStore

    try:
        values = _read_value_lines(input_file)
        with SignatureStore(str(database), key_file.read_bytes()) as store:
            by_kind = store.forget(values, kinds=kinds or None)
    except Exception:
        raise click.ClickException("Signature store forget failed") from None
    click.echo(json.dumps({"removed": sum(by_kind.values()), "by_kind": by_kind}))


@signatures_group.command("reset-legacy")
@click.option("--database", required=True, type=click.Path(path_type=Path))
@click.option("--key-file", required=True, type=click.Path(path_type=Path))
@click.option("--backup", type=click.Path(path_type=Path), help="New backup path; enables reset")
@click.option("--stopped", is_flag=True, help="Confirm all proxies and the learner are stopped")
def signatures_reset_legacy_command(
    database: Path, key_file: Path, backup: Path | None, stopped: bool
) -> None:
    """Preview or perform the one-time legacy signature cleanup."""
    import json

    from privaite.pii.signature_reset import reset_legacy_signatures

    # These failures carry structural messages only (static ValueError texts,
    # sqlite/os errors with paths, never entity values), so name the cause:
    # "queue not empty" and "backup exists" need different operator actions.
    try:
        preview = reset_legacy_signatures(database, key_file)
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise click.ClickException(f"Signature preview failed: {exc}") from None
    click.echo(json.dumps(preview))
    if backup is None or preview["already_done"]:
        return
    if not stopped:
        raise click.ClickException("Stop all proxies and the learner and pass --stopped")
    click.confirm("Delete all learned signatures after creating a backup?", abort=True)
    try:
        result = reset_legacy_signatures(database, key_file, backup)
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise click.ClickException(
            f"Signature reset failed: {exc}. A failed apply may leave a backup; "
            "verify it and choose a new --backup path for a retry"
        ) from None
    click.echo(json.dumps(result))


@signatures_group.command("prune")
@click.option("--database", required=True, type=click.Path(path_type=Path))
@click.option("--key-file", required=True, type=click.Path(path_type=Path))
@click.option("--keep-kind", "keep_kinds", multiple=True, help="Entity types to retain")
@click.option("--min-person-words", default=2, show_default=True, type=int)
@click.option("--min-secret-length", default=8, show_default=True, type=int)
def signatures_prune_command(
    database: Path,
    key_file: Path,
    keep_kinds: tuple[str, ...],
    min_person_words: int,
    min_secret_length: int,
) -> None:
    """Prune disallowed types and invalid signature shapes from the store."""
    import json

    from privaite.pii.signatures import SignatureStore

    try:
        with SignatureStore(str(database), key_file.read_bytes()) as store:
            by_kind = store.prune_policy(
                keep_kinds=keep_kinds if keep_kinds else None,
                min_person_words=min_person_words,
                min_secret_length=min_secret_length,
            )
            remaining = sum(store.counts_by_kind().values())
    except Exception:
        raise click.ClickException("Signature store prune failed") from None
    click.echo(
        json.dumps(
            {
                "removed": sum(by_kind.values()),
                "by_kind": by_kind,
                "remaining": remaining,
            }
        )
    )


if __name__ == "__main__":
    main()
