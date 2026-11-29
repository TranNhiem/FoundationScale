from foundationskills.agent.frozen_surface import assert_editable


def test_repro_blank_line_block_scalar():
    old = "---\nallowed-tools: >\n  alpha\n\n  beta\n---"
    new = "---\nallowed-tools: >\n  alpha\n\n  gamma\n---"

    assert assert_editable(old, new) == ["frozen frontmatter key changed: allowed-tools"]
