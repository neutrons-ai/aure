"""
LLM configuration and provider dispatch.

Submodules
----------
config      – environment-variable-driven configuration
timeout     – signal-based call timeout wrapper
messages    – the system/human pair a skill-bearing prompt is sent as
providers/  – one module per LLM backend (openai, gemini, local, …)

Public API (re-exported here for convenience)
---------------------------------------------
get_llm_config, get_llm_timeout, llm_available, get_llm_info,
get_llm, invoke_with_timeout, LLMTimeoutError, prompt_messages, domain_block
"""

from .config import get_llm_config, get_llm_timeout, llm_available, get_llm_info
from .timeout import LLMTimeoutError, invoke_with_timeout
from .providers import get_llm
from .messages import domain_block, prompt_messages

__all__ = [
    "get_llm_config",
    "get_llm_timeout",
    "llm_available",
    "get_llm_info",
    "get_llm",
    "invoke_with_timeout",
    "LLMTimeoutError",
    "prompt_messages",
    "domain_block",
]
