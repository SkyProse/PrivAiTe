import asyncio
import re
import threading
import time

import pytest

from privaite.config.schema import DeanonymizationConfig
from privaite.pii import cooperate as cooperate_module
from privaite.pii.cooperate import cooperate
from privaite.pii.deanonymizer import DeAnonymizer
from privaite.pii.mapping import PLACEHOLDER_LITERAL, PIIMapping, is_placeholder


def _reference(text: str, mapping: PIIMapping) -> str:
    fakes = {fake: original for fake, original in mapping.get_all_fakes().items() if fake}
    if not fakes:
        return text
    if all(map(is_placeholder, fakes)):
        return PLACEHOLDER_LITERAL.sub(lambda m: fakes.get(m.group(0), m.group(0)), text)
    pattern = re.compile("|".join(re.escape(f) for f in sorted(fakes, key=len, reverse=True)))
    return pattern.sub(lambda m: fakes[m.group(0)], text)


def _deanonymizer() -> DeAnonymizer:
    return DeAnonymizer(DeanonymizationConfig(enabled=True, fuzzy_matching=False))


def test_all_placeholders_tracks_the_shape_of_every_issued_fake():
    mapping = PIIMapping()
    assert mapping.all_placeholders
    mapping.add("Marie", "<PERSON_1>", "PERSON")
    mapping.add("a@b.c", "<EMAIL_ADDRESS_2>", "EMAIL_ADDRESS")
    assert mapping.all_placeholders
    mapping.add("Jean", "Michel", "PERSON")
    assert not mapping.all_placeholders


def test_a_replaced_fake_is_counted_once():
    mapping = PIIMapping()
    mapping.add("Jean", "Michel", "PERSON")
    mapping.add("Jean", "Michel", "PERSON")
    mapping.add("Paul", "Michel", "PERSON")
    assert not mapping.all_placeholders
    other = PIIMapping()
    other.add("x", "<PERSON_1>", "PERSON")
    other.add("y", "<PERSON_1>", "PERSON")
    assert other.all_placeholders


def test_a_placeholder_literal_from_the_input_is_still_a_placeholder():
    mapping = PIIMapping()
    mapping.add_literal("<PERSON_1>", "<PERSON_7>")
    assert mapping.all_placeholders
    mapping.add_literal("plain", "fake text")
    assert not mapping.all_placeholders


def test_an_empty_fake_never_turns_the_fast_path_off():
    mapping = PIIMapping()
    mapping.add("x", "", "PERSON")
    assert mapping.all_placeholders


def test_fakes_view_is_not_a_copy_and_cannot_be_written():
    mapping = PIIMapping()
    mapping.add("Marie", "<PERSON_1>", "PERSON")
    view = mapping.fakes_view()
    assert view["<PERSON_1>"] == "Marie"
    with pytest.raises(TypeError):
        view["<PERSON_2>"] = "x"  # type: ignore[index]
    mapping.add("Paul", "<PERSON_2>", "PERSON")
    assert view["<PERSON_2>"] == "Paul"


@pytest.mark.parametrize(
    "pairs",
    [
        [],
        [("Marie", "<PERSON_1>"), ("Paul", "<PERSON_2>"), ("a@b.c", "<EMAIL_ADDRESS_1>")],
        [("Marie", "<PERSON_1>"), ("Jean", "Michel")],
        [("Jean", "Michel"), ("Jeanne", "Michelle")],
        [("x", ""), ("Marie", "<PERSON_1>")],
        [("<PERSON_1>", "<PERSON_9>"), ("Marie", "<PERSON_1>")],
    ],
)
@pytest.mark.parametrize(
    "text",
    [
        "",
        "plain text",
        "<PERSON_1> met <PERSON_2> at <EMAIL_ADDRESS_1>, not <PERSON_3>",
        "Michel and Michelle and <PERSON_1> and <PERSON_9>",
        "<PERSON_1><PERSON_1> <person_1> <PERSON_01>",
    ],
)
def test_the_fast_path_restores_exactly_what_the_reference_restores(pairs, text):
    mapping = PIIMapping()
    for original, fake in pairs:
        mapping.add(original, fake, "PERSON")
    assert _deanonymizer().deanonymize(text, mapping) == _reference(text, mapping)


def test_the_placeholder_path_does_not_copy_or_scan_the_mapping(monkeypatch):
    mapping = PIIMapping()
    for index in range(1, 501):
        mapping.add(f"value-{index}", f"<PERSON_{index}>", "PERSON")

    def fail(*args, **kwargs):
        raise AssertionError("the placeholder fast path must not copy the mapping")

    monkeypatch.setattr(PIIMapping, "get_all_fakes", fail)
    result = _deanonymizer().deanonymize("hi <PERSON_3> and <PERSON_500>", mapping)
    assert result == "hi value-3 and value-500"


async def test_cooperate_hands_the_loop_back_once_the_interval_has_passed(monkeypatch):
    monkeypatch.setattr(cooperate_module, "YIELD_INTERVAL", 0.0)
    ran = []

    async def other():
        ran.append(1)

    task = asyncio.create_task(other())
    await cooperate()
    assert ran == [1]
    await task


async def test_cooperate_does_not_yield_inside_the_interval(monkeypatch):
    monkeypatch.setattr(cooperate_module, "YIELD_INTERVAL", 3600.0)
    cooperate_module._state.mark = cooperate_module.perf_counter()
    ran = []

    async def other():
        ran.append(1)

    task = asyncio.create_task(other())
    await cooperate()
    assert ran == []
    await task


async def test_activity_on_another_loop_cannot_postpone_a_yield(monkeypatch):
    monkeypatch.setattr(cooperate_module, "YIELD_INTERVAL", 0.05)
    stop = threading.Event()
    started = threading.Event()

    async def busy():
        started.set()
        while not stop.is_set():
            await cooperate()
            await asyncio.sleep(0.001)

    worker = threading.Thread(target=lambda: asyncio.run(busy()), daemon=True)
    worker.start()
    assert started.wait(5)
    await cooperate()
    time.sleep(0.12)
    ran = []

    async def other():
        ran.append(1)

    task = asyncio.create_task(other())
    await cooperate()
    stop.set()
    worker.join(5)
    assert ran == [1]
    await task


class _Quiet:
    @property
    def name(self) -> str:
        return "quiet"

    async def initialize(self) -> None:
        pass

    async def shutdown(self) -> None:
        pass

    async def detect(self, text: str, language: str = "en") -> list:
        return []


def _engine():
    from privaite.config.schema import (
        DetectionCacheConfig,
        DetectorsConfig,
        PIIConfig,
        PresidioDetectorConfig,
    )
    from privaite.pii.engine import PIIEngine

    engine = PIIEngine(
        PIIConfig(
            preset=None,
            detectors=DetectorsConfig(presidio=PresidioDetectorConfig(enabled=False)),
            detection_cache=DetectionCacheConfig(enabled=True),
        )
    )
    engine.detectors = [_Quiet()]
    return engine


async def test_scrubbing_a_cached_document_lets_other_tasks_run(monkeypatch):
    monkeypatch.setattr(cooperate_module, "YIELD_INTERVAL", 0.0)
    engine = _engine()
    document = {"messages": [{"role": "user", "content": [f"text {i}" for i in range(40)]}]}
    await engine.scrub_document(document)

    ticks = 0
    done = False

    async def heartbeat():
        nonlocal ticks
        while not done:
            ticks += 1
            await asyncio.sleep(0)

    task = asyncio.create_task(heartbeat())
    await asyncio.sleep(0)
    before = ticks
    scrubbed, _ = await engine.scrub_document(document)
    done = True
    await task

    assert scrubbed == document
    assert ticks - before >= 40


async def test_scrubbing_without_the_interval_elapsing_keeps_its_result(monkeypatch):
    monkeypatch.setattr(cooperate_module, "YIELD_INTERVAL", 3600.0)
    cooperate_module._state.mark = cooperate_module.perf_counter()
    engine = _engine()
    document = {"a": ["x", "y"], "b": {"c": "z"}}
    scrubbed, mapping = await engine.scrub_document(document)
    assert scrubbed == document
    assert mapping.is_empty
