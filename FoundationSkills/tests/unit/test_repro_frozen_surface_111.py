from foundationskills.agent import frozen_surface


def test_repro_unterminated_fence_is_frozen():
    old = "```\nkeep\n"
    new = "```\nreplace\n"

    assert frozen_surface.assert_editable(old, new) == ["code block 1 changed"]
