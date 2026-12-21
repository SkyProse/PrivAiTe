import pytest

from privaite.pii.adaptive import AdaptiveLearner
from privaite.pii.entity import PIIEntity
from privaite.pii.signatures import SignatureStore


async def test_exempt_flag_callable_follows_config_mutation(tmp_path):
    text = "actions/example@" + "a1" * 20
    value = text[8:]
    flag = {"exempt": False}

    class Model:
        async def detect(self, text, language):
            return [PIIEntity("LOCATION", value, 8, len(text), 0.99, "minilm")]

        async def shutdown(self):
            pass

    with SignatureStore(str(tmp_path / "db"), b"x" * 32) as store:
        learner = AdaptiveLearner(
            store,
            Model(),
            (),
            frozenset(),
            exempt_content_addresses=lambda: flag["exempt"],
        )
        try:
            flag["exempt"] = True
            assert learner.submit(text, "en", [])
            await learner.drain()
            assert store.counts_by_kind() == {}
        finally:
            await learner.close()


@pytest.mark.parametrize(
    ("enabled", "kind", "source", "blocked", "expected"),
    [
        (True, "LOCATION", "minilm", frozenset(), 0),
        (False, "LOCATION", "minilm", frozenset(), 1),
        (True, "LOCATION", "minilm", frozenset({"LOCATION"}), 1),
        (True, "SECRET", "presidio", frozenset(), 1),
    ],
)
async def test_content_address_learning_policy(tmp_path, enabled, kind, source, blocked, expected):
    text = "actions/example@" + "a1" * 20
    value = text[8:]

    class Model:
        async def detect(self, text, language):
            return [PIIEntity(kind, value, 8, len(text), 0.99, source)]

        async def shutdown(self):
            pass

    with SignatureStore(str(tmp_path / "db"), b"x" * 32) as store:
        learner = AdaptiveLearner(
            store, Model(), (), frozenset(), exempt_content_addresses=enabled, blocked=blocked
        )
        try:
            assert learner.submit(text, "en", [])
            await learner.drain()
            assert sum(store.counts_by_kind().values()) == expected
        finally:
            await learner.close()
