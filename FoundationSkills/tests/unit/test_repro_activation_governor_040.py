import datetime as dt
import threading

from foundationskills.core import activation_governor as ag


def test_repro_threaded_cap_dedup(tmp_path, monkeypatch):
    rec = ag.TriggerRecord(
        "t",
        "skill",
        "owner",
        "scope",
        "condition",
        "2030-01-02T00:00:00Z",
        10,
        1,
        "proposing",
        "spec-only",
        "test",
        None,
    )
    governor = ag.Governor([rec], tmp_path, global_daily_cap=1)
    monkeypatch.setattr(ag.ledger, "append", lambda *_args: True)
    now = dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc)

    class CapGate(dict):
        def __init__(self):
            super().__init__({now.date().isoformat(): 0})
            self.rendezvous = threading.Barrier(2)
            self.local = threading.local()

        def __getitem__(self, key):
            if not getattr(self.local, "checked", False):
                self.local.checked = True
                try:
                    self.rendezvous.wait(timeout=2)
                except threading.BrokenBarrierError:
                    pass  # Permit a fixed implementation that serializes callers.
            return super().__getitem__(key)

    # Both buggy callers must complete the global-cap read before either mutates.
    governor._global = CapGate()
    start = threading.Barrier(3)
    results = [None, None]

    def worker(index):
        start.wait()
        results[index] = governor.on_event(
            "t", "source", {"unused": "payload"}, now, condition_holds=True
        )

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    start.wait()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()

    assert sorted(result["decision"] for result in results) == ["duplicate", "propose"]
