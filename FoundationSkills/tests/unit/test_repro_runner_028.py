import sys
import tracemalloc
from types import SimpleNamespace

from foundationskills.verification import runner


def test_repro_unbounded_child_output(tmp_path, monkeypatch):
    output_size = 8 * 1024 * 1024
    noisy_child = tmp_path / "noisy_child.py"
    noisy_child.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stdout.write('x' * {output_size})\n",
        encoding="utf-8",
    )
    noisy_child.chmod(0o755)
    monkeypatch.setattr(
        runner,
        "load_acceptance",
        lambda _: SimpleNamespace(skill="demo", sha256="acceptance-hash"),
    )

    tracemalloc.start()
    try:
        result = runner.verify_run(
            "demo",
            {},
            tmp_path / "acceptance.json",
            python=str(noisy_child),
            timeout_s=10,
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert result.verdict == "ERROR"
    assert not result.reasons[0].startswith(("child launch failed", "child timed out"))
    assert peak < output_size // 2, (
        f"parent retained buffered child output: peak={peak} bytes, "
        f"child output={output_size} bytes"
    )
