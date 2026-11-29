import shlex

from foundationskills.interfaces.fs.sbatch import render_sbatch


def test_repro_log_dir_option_injection():
    log_dir = "/tmp/fs --nodes=99 --comment=x"
    try:
        script = render_sbatch(
            ["python", "train.py"],
            env={},
            hardware_id="cpu",
            nodes=1,
            gpus_per_node=1,
            job_name="repro",
            log_dir=log_dir,
            launcher="python",
        )
    except ValueError:
        # Rejecting whitespace in a directive value is also safe.
        return

    output_line = next(line for line in script.splitlines() if line.startswith("#SBATCH --output="))
    options = shlex.split(output_line)[1:]
    assert options == [f"--output={log_dir}/%x-%j.out"]
