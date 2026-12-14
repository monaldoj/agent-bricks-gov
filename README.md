# Custom LangGraph server

This template shows how to serve a LangGraph agent with an ordinary FastAPI application. It does
not use the managed `DurableAgentServer` HTTP server or durable runtime.

This template does not load managed tool bindings from `agent.toml`, so `agentbricks tools add` is not
supported. Wire framework-native Python tools and MCP servers directly in `agent/agent.py`.

```bash
agentbricks dev
```

Call its single foreground endpoint:

```bash
curl -sS http://localhost:8000/invocations \
  -H 'Content-Type: application/json' \
  -d '{"input":[{"role":"user","content":"Hello"}]}'
```

Edit `runtime/main.py` to define your own HTTP contract. Edit `agent/agent.py` to change the model
or agent behavior. Deploy with `agentbricks --profile <profile> deploy custom-agent-langgraph`.

## User authorization scopes (required)

The app calls Databricks APIs on behalf of the signed-in user (OBO auth), so you must **manually add
these user authorization scopes to the App** after deploying:

- `ai-gateway`
- `genie`
- `vector-search`

**Via the UI:** open the app in the workspace, go to **Settings**, find the **User authorization**
section, add the three scopes, and save. Then redeploy or restart the app.

**Via the Databricks CLI:**

```bash
databricks apps create-update agent-bricks-gov --profile <profile> \
  --json '{
    "update_mask": "user_api_scopes",
    "app": {"user_api_scopes": ["ai-gateway", "genie", "vector-search"]}
  }'
```

Check the result with `databricks apps get agent-bricks-gov --profile <profile>`. A workspace admin
may need to allow these scopes first (the `allowedAppsUserApiScopes` workspace setting).
