"""
The messages a skill-bearing prompt is sent as.

The skill text (:func:`aure.skills.load_skill_context`) is most of every large
prompt: some 17-20k tokens. Providers cache a prompt's *prefix* (an
OpenAI-compatible endpoint from 1024 identical leading tokens; Claude Code its
system prompt), so the skill text goes first, alone, as a system message that
renders the same bytes for every call made with the same skills. The request
itself (the sample, the data, the fit) follows as the human message, and the
call after the first in a run reads the skill text from the cache.

Each prompt template keeps its ``## Domain Knowledge`` heading and says there
that the knowledge is in the system message (``nodes.prompts``); a template
must not carry the skill text itself, or the prefix would differ per call.
"""

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

#: Heading of the system message. Fixed text: anything per call or per run
#: placed here would end the cacheable prefix at that point.
DOMAIN_HEADING = "## Domain Knowledge"


def domain_block(skill_context: str) -> str:
    """The system-message text for *skill_context*.

    Args:
        skill_context: Concatenated skill bodies, as ``load_skill_context``
            returns them.

    Returns:
        The heading and the skill text, and nothing else.
    """
    return f"{DOMAIN_HEADING}\n\n{skill_context}"


def prompt_messages(prompt: str, skill_context: str = "") -> list[BaseMessage]:
    """The messages to send *prompt* as.

    Args:
        prompt: The request, as a ``format_*_prompt`` function renders it.
        skill_context: Concatenated skill bodies; empty when no skill is
            active.

    Returns:
        ``[SystemMessage(domain_block(skill_context)), HumanMessage(prompt)]``,
        or only the human message when *skill_context* is empty.
    """
    if not skill_context:
        return [HumanMessage(content=prompt)]
    return [
        SystemMessage(content=domain_block(skill_context)),
        HumanMessage(content=prompt),
    ]
