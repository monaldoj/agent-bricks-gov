# Agent Bricks Gov

A LangGraph agent with a chat UI, served on Databricks Apps. It answers data questions through Genie and
other MCP servers, acting as the signed-in user (OBO auth). It also supports long-term memory, uploaded
documents and charts.

## Adapt and deploy

### 1. Clone the repo

```bash
git clone https://github.com/monaldoj/agent-bricks-gov.git
cd agent-bricks-gov
```

### 2. Install the Agent Bricks CLI

```bash
uv tool install databricks-agentbricks
agentbricks login --profile <profile>   # sign in once and save it as the default
```

`<profile>` is a Databricks CLI profile for the workspace you deploy to (`databricks auth profiles` lists them).

### 3. Set the deployment and experiment names in `agent.toml`

```toml
[agent]
deployment_name = "my-agent"        # the Databricks App name; lowercase letters, digits and hyphens

[tracing]
experiment_name = "/Workspace/Users/<you>@<company>/my-agent-exp"
```

`app.yaml` also sets `MLFLOW_EXPERIMENT_ID` to the original experiment's ID. Change it to your
experiment's ID, or delete that entry, so traces go to the experiment you set above.

### 4. Add your MCP connections in `agent/mcps.py`

Edit the `MCP_SERVERS` list. Each entry is one server, and the agent connects to it as the signed-in user:

```python
MCP_SERVERS = [
    {"type": "genie-agent", "name": "sales-genie", "id": "<genie-space-id>"},
    {"type": "ai-search",   "name": "docs-search", "id": "catalog.schema.index_name"},
    {"type": "genie-one",   "name": "genie-one"},     # id defaults to system.ai.genie_one_mcp
    {"type": "web-search",  "name": "web-search"},    # id defaults to system.ai.web_search
]
```

`name` must be unique. Comment out an entry to remove it. The UI's **Tools** tab lists these servers.

### 5. Set the default model in `agent/default_model.py`

```python
MODEL = resolve_model_service() or "system.ai.<model-name>"
```

Use any `system.ai.*` model your workspace's AI Gateway offers. The model picker in the chat UI can still
change the model for a single conversation.

### 6. Write your system prompt in `agent/system_prompt.py`

Replace `SYSTEM_PROMPT` with instructions for your use case. Text from uploaded documents is appended to
it at runtime.

### 7. Point document parsing at your `ai_parse_document` endpoint in `agent/documents.py`

```python
PARSE_ENDPOINT = "ai-parse-document-fmapi"   # a model serving endpoint name in your workspace
# PARSE_ENDPOINT = "ai_parse_document"       # or the managed ai_parse_document AI Functions service
```

Set `PARSE_ENDPOINT` to `"ai_parse_document"` to send uploads to the managed `ai_parse_document`
AI Functions service. Any other value is used as the name of a model serving endpoint, which must be in the
same workspace as the app.

### Run locally and deploy

```bash
agentbricks dev                         # optional: try it locally with the chat UI
agentbricks --profile <profile> deploy  # deploys using deployment_name from agent.toml
```

`deploy` prints the app's URL. Then add the user authorization scopes below. The app can't call Genie,
Vector Search or the AI Gateway as the user until they are added.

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
databricks apps create-update <app-name> --profile <profile> \
  --json '{
    "update_mask": "user_api_scopes",
    "app": {"user_api_scopes": ["ai-gateway", "genie", "vector-search"]}
  }'
```

Check the result with `databricks apps get <app-name> --profile <profile>`. A workspace admin
may need to allow these scopes first (the `allowedAppsUserApiScopes` workspace setting).
