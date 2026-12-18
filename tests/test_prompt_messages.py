"""The skill text travels as the system message, the request as the human one.

Providers cache a prompt's prefix, so the skill text, most of every large
prompt, goes first and alone, the same bytes for every call made with the same
skills (:mod:`aure.llm.messages`). These tests drive each call site that sends
skill text with a recorder in place of the model, and check what it sent.
"""

import json
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from aure.llm import domain_block, prompt_messages
from aure.llm.messages import DOMAIN_HEADING
from aure.nodes import evaluation, intake, modeling
from aure.nodes.prompts import DOMAIN_KNOWLEDGE_IN_SYSTEM, NO_DOMAIN_KNOWLEDGE
from tests.test_modeling_states import _multi_state_current_model, _refine_state

SKILLS = "### Skill: test-skill\n\nSKILL-BODY-MARKER: apply these rules."

_PARSED = {
    "substrate": {"name": "Si", "sld": 2.07, "roughness": 3},
    "layers": [{"name": "Cu", "sld": 6.5, "thickness": 500, "roughness": 5}],
    "ambient": {"name": "D2O", "sld": 6.3},
    "back_reflection": True,
}


def _recorder(monkeypatch, module, reply: str) -> list:
    """Replace *module*'s model with one that records each message list sent."""
    sent: list = []

    def fake_invoke(llm, messages):
        sent.append(messages)
        return MagicMock(content=reply)

    monkeypatch.setattr(module, "invoke_with_timeout", fake_invoke)
    monkeypatch.setattr(module, "get_llm", lambda *a, **k: object())
    monkeypatch.setattr(module, "llm_available", lambda: True)
    return sent


def _parse(monkeypatch, skills: str) -> list:
    sent = _recorder(monkeypatch, intake, json.dumps(_PARSED))
    intake.parse_sample_with_llm("Si / Cu in D2O", skill_context=skills)
    return sent


def _structural(monkeypatch, skills: str) -> list:
    sent = _recorder(monkeypatch, intake, "[]")
    intake.generate_structural_hypotheses_with_llm(
        sample_description="Si / Cu in D2O",
        parsed_sample=_PARSED,
        skill_context=skills,
    )
    return sent


def _revision(monkeypatch, skills: str) -> list:
    sent = _recorder(monkeypatch, evaluation, "{}")
    evaluation.propose_hypothesis_revision_with_llm(
        state={"sample_description": "Si / Cu in D2O", "current_model": {}},
        latest_fit={"chi_squared": 9.0},
        hypotheses=[],
        bic=None,
        boundary_hits=None,
        analysis={},
        fit_history=None,
        skill_context=skills,
    )
    return sent


def _evaluation(monkeypatch, skills: str) -> list:
    sent = _recorder(monkeypatch, evaluation, json.dumps({"acceptable": False}))
    evaluation.analyze_fit_quality_with_llm(
        fit_result={"chi_squared": 9.0, "method": "lm", "parameters": {}},
        sample_description="Si / Cu in D2O",
        hypothesis=None,
        features={},
        chi2_min=0.5,
        skill_context=skills,
    )
    return sent


def _refinement(monkeypatch, skills: str) -> list:
    current = _multi_state_current_model()
    sent = _recorder(monkeypatch, modeling, json.dumps(current))
    monkeypatch.setattr(modeling, "load_skill_context", lambda names, registry: skills)
    out = modeling._refine_model(_refine_state(current))
    assert "error" not in out, out.get("error")
    return sent


CALL_SITES = {
    "intake-parse": _parse,
    "intake-structural-hypotheses": _structural,
    "evaluation-hypothesis-revision": _revision,
    "evaluation-fit-quality": _evaluation,
    "modeling-refinement": _refinement,
}


@pytest.mark.parametrize("site", CALL_SITES)
def test_call_site_with_skills_sends_them_as_the_system_message(monkeypatch, site):
    (messages,) = CALL_SITES[site](monkeypatch, SKILLS)

    assert len(messages) == 2
    system, human = messages
    assert isinstance(system, SystemMessage)
    assert system.content == domain_block(SKILLS)
    assert isinstance(human, HumanMessage)
    assert "SKILL-BODY-MARKER" not in human.content
    assert DOMAIN_KNOWLEDGE_IN_SYSTEM in human.content


@pytest.mark.parametrize("site", CALL_SITES)
def test_call_site_without_skills_sends_the_request_alone(monkeypatch, site):
    (messages,) = CALL_SITES[site](monkeypatch, "")

    assert len(messages) == 1
    assert isinstance(messages[0], HumanMessage)
    assert NO_DOMAIN_KNOWLEDGE in messages[0].content
    assert DOMAIN_KNOWLEDGE_IN_SYSTEM not in messages[0].content


def test_call_sites_with_the_same_skills_send_identical_system_messages(monkeypatch):
    """Identical bytes are what a provider's prefix cache matches on."""
    systems = {
        site: drive(monkeypatch, SKILLS)[0][0].content
        for site, drive in CALL_SITES.items()
    }

    assert len(set(systems.values())) == 1, systems


def test_prompt_messages_with_skills_puts_them_first():
    messages = prompt_messages("the request", SKILLS)

    assert [type(m) for m in messages] == [SystemMessage, HumanMessage]
    assert messages[0].content == domain_block(SKILLS)
    assert messages[1].content == "the request"


def test_prompt_messages_without_skills_sends_only_the_request():
    messages = prompt_messages("the request", "")

    assert [type(m) for m in messages] == [HumanMessage]
    assert messages[0].content == "the request"


def test_domain_block_is_the_heading_and_the_skills_only():
    assert domain_block(SKILLS) == f"{DOMAIN_HEADING}\n\n{SKILLS}"
