from pathlib import Path

from foundationskills.agent.export_skills import _walk_files


def test_repro_symlink_escape(tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "id_rsa"
    secret.write_bytes(b"PRIVATE KEY")

    bundle = tmp_path / "references"
    bundle.mkdir()
    (bundle / "local.txt").write_bytes(b"local")
    (bundle / "escape").symlink_to(outside, target_is_directory=True)
    (bundle / "secret-link").symlink_to(secret)

    exported = dict(_walk_files(bundle))

    assert exported == {"local.txt": b"local"}
