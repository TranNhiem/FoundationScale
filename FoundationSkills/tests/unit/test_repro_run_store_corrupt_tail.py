import pytest

from foundationskills.runtime.run_store import RunStore, RunStoreCorrupt


def test_repro_complete_corrupt_tail(tmp_path):
    store = RunStore(tmp_path)
    key = "launch"
    store.record_intent(key, {"spec": {}})
    with (tmp_path / f"{key}.jsonl").open("ab") as journal:
        journal.write(b"not-json\n")

    with pytest.raises(RunStoreCorrupt):
        store.history(key)
