"""The default model the agent uses — change it here.

Used whenever a request doesn't pick a model (the chat UI's picker can override it per turn).
"""

from databricks_agentkit.runtime.tool_manifest import resolve_model_service

# A Unity Catalog AI Gateway model service, served from the `system.ai` schema and queried through
# the gateway (see `use_ai_gateway=True` in `_chat_model` in agent.py). Swap for any `system.ai.*` model service your
# workspace exposes — the demo chat app's picker lists what's available.
# `agentbricks experimental models bind` swaps this for a model service you own (wired in by `agentbricks deploy`
# as AGENT_MODEL_SERVICE_AGENT), so `agentbricks experimental models upgrade` can change the model without a code
# change.
# MODEL = resolve_model_service() or "system.ai.claude-sonnet-4-5"

MODEL = resolve_model_service() or "system.ai.claude-sonnet-5"
