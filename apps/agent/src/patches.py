"""
Patches for ag_ui_langgraph bugs. Remove once upstream fixes land.

1. prepare_stream: falsely triggers regenerate path when tool messages inflate
   checkpoint count. Falls through to normal streaming path instead.

ag-ui-langgraph 0.0.48 fixed the old get_checkpoint_before_message and
set_message_in_progress bugs upstream, and changed both signatures, so those
patches are gone. tests/test_agui_stream.py covers both paths.
"""

from ag_ui_langgraph.agent import LangGraphAgent

_original_prepare_stream = LangGraphAgent.prepare_stream


async def _patched_prepare_stream(self, input, agent_state, config):
    result = await _original_prepare_stream(self, input=input, agent_state=agent_state, config=config)
    if result is not None:
        return result
    agent_state = agent_state._replace(values={**agent_state.values, "messages": []})
    return await _original_prepare_stream(self, input=input, agent_state=agent_state, config=config)


def apply():
    """Apply all patches."""
    LangGraphAgent.prepare_stream = _patched_prepare_stream
