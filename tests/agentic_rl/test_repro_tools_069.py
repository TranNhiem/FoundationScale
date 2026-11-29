from foundationscale.agentic_rl import markup, tools


def test_repro_hermes_duplicate_json_arguments():
    body = '{"name":"submit","arguments":{"answer":"first","answer":"second"}}'
    text = markup.TOOL_CALL_OPEN + body + markup.TOOL_CALL_CLOSE

    calls, cleaned = tools.HermesJsonToolCallParser().parse(text)

    assert cleaned == ""
    assert len(calls) == 1
    call = calls[0]
    assert call.error is not None, (
        "duplicate JSON argument keys must be refused, not silently resolved last-wins"
    )
    assert tools.validate_call(call, tools.default_tools()) is not None
