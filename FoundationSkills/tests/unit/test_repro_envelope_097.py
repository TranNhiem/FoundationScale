import threading
from concurrent.futures import ThreadPoolExecutor

from foundationskills.core.envelope import RunEventLog


def test_repro_concurrent_append_sequences(tmp_path, monkeypatch):
    log = RunEventLog(tmp_path / "events.jsonl")
    read_events = log.events
    rendezvous = threading.Barrier(2)

    def read_then_rendezvous():
        snapshot = read_events()
        try:
            rendezvous.wait(timeout=2)
        except threading.BrokenBarrierError:
            # A serialized implementation lets the second reader arrive late.
            pass
        return snapshot

    monkeypatch.setattr(log, "events", read_then_rendezvous)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(log.append, "note", {"writer": writer}) for writer in range(2)]
        returned = sorted(future.result(timeout=5) for future in futures)

    monkeypatch.setattr(log, "events", read_events)
    events = read_events()
    assert returned == [1, 2]
    assert sorted(event["seq"] for event in events) == [1, 2]
    visible_writers = {event["data"]["writer"] for seq in returned for event in log.chain(seq)}
    assert visible_writers == {0, 1}
