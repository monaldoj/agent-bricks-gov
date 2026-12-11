# import os
# from pathlib import Path
# from typing import Any

# import uvicorn
# from agent.agent import invoke
# from dotenv import load_dotenv
# from runtime.adapter import invoke, recover
# from runtime.ui import install_ui
# # from fastapi import FastAPI
# # from pydantic import BaseModel, ConfigDict, Field


import os
from pathlib import Path

import uvicorn
from agent.agent import configure
from dotenv import load_dotenv
from runtime.adapter import invoke, recover
from runtime.ui import install_ui

from databricks_agentkit import DurableAgentServer
from databricks_agentkit.runtime.auth import InvocationAuthPolicy


# override=False so injected DATABRICKS_* (from `agentbricks dev -p` or the deploy platform) win over a
# checked-in .env.
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=False)

configure()

# Force request-user auth in code. The server reads X-Forwarded-Access-Token and builds the user-scoped
# clients (MCP and Genie) from it, whether or not agent.toml sets [auth.user] required. The manifest
# setting is ignored when this policy is passed explicitly, so this works under server=custom.
app = DurableAgentServer(auth_policy=InvocationAuthPolicy(user_required=True))
app.invoke(invoke)
app.recover(recover)
install_ui(app)

# class InvocationRequest(BaseModel):
#     model_config = ConfigDict(extra="forbid")

#     input: list[dict[str, Any]] = Field(default_factory=list)


# app = FastAPI(title="Custom LangGraph Agent")


# @app.post("/invocations")
# async def invocations(body: InvocationRequest) -> dict[str, Any]:
#     return await invoke(body.input)


def main() -> None:
    uvicorn.run("runtime.main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))


