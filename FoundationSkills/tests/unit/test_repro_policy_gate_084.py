import threading

from foundationskills.runtime.policy_gate import BudgetController


def test_repro_concurrent_reserve_lost_update(tmp_path, monkeypatch):
    first = BudgetController(tmp_path)
    second = BudgetController(tmp_path)
    assert first.set_limit(10)

    original_read = BudgetController._read_state
    both_have_read = threading.Barrier(2)

    def synchronized_read(self):
        state = original_read(self)
        try:
            # Current code releases both threads with the same stale state. A
            # serialized implementation instead times out here, then re-reads.
            both_have_read.wait(timeout=1)
        except threading.BrokenBarrierError:
            pass
        return state

    monkeypatch.setattr(BudgetController, "_read_state", synchronized_read)
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(controller.reserve(8)))
        for controller in (first, second)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()

    monkeypatch.setattr(BudgetController, "_read_state", original_read)
    assert sorted(results) == [False, True]
    assert first.remaining() == 2.0
