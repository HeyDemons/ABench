import yaml
from .base import Agent, Launch, pinned

# Model configuration protocols -> pi-ai wire protocols of DSH's multi-provider route
PI_AI = {"anthropic": "anthropic-messages", "openai-chat": "openai-completions",
         "openai-responses": "openai-responses", "gemini": "google-generative-ai"}
# models.yaml compat switches -> pi-ai model compat fields; the protocols that take them on the pi-ai route
PI_AI_COMPAT = {"supports_developer_role": "supportsDeveloperRole"}
DEVELOPER_ROLE_APIS = ("openai-chat", "openai-responses")
# Base-URL fragments of the hosts whose Chat Completions endpoints pi-ai's own detection (detectCompat, pi-ai 1.1-1.7)
# never sends the developer role to; it sends it to other hosts for a reasoning model (pi-ai 1.6+ only to
# api.openai.com). OpenRouter takes it for anthropic/ and openai/ models only. Used only to probe the same role.
PI_AI_SYSTEM_ROLE_HOSTS = ("integrate.api.nvidia.com", "cerebras.ai", "api.x.ai", "api.together.ai", "api.together.xyz",
                           "chutes.ai", "deepseek.com", "api.z.ai", "open.bigmodel.cn", "api.moonshot.", "opencode.ai",
                           "api.cloudflare.com", "gateway.ai.cloudflare.com", "api.ant-ling.com")


class Dsh(Agent):
    """DeepSeek Harness (`dsh --profile headless --json`). A DeepSeek model on a Messages endpoint uses DSH's own
    `deepseek-official` route, as the shipped harness does; any other endpoint becomes a pi-ai route. Both read the
    key from the endpoint's environment variable. Telemetry is disabled; the container replaces DSH's sandbox."""
    name = "dsh"
    version = pinned("dsh")["version"]
    protocols = tuple(PI_AI)
    default_model = "deepseek-flash"
    needs_network = True
    parameters = ("effort",)
    compat = tuple(PI_AI_COMPAT)
    disabled_tools = ("web_search",)        # searches through the DeepSeek API; web_fetch is a local HTTP fetch
    efforts = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
    session_logs = (".dsh/sessions",)

    def effort_values(self, endpoint):
        if self._native(endpoint):
            return ("off", "low", "high", "max")      # DSH's DeepSeek route
        return self.efforts                           # pi-ai passes the value to the provider

    @staticmethod
    def _native(endpoint):
        return endpoint.get("api") == "anthropic" and str(endpoint.get("model", "")).startswith("deepseek")
    cli_version_argv = ("dsh", "--version")

    def compat_options(self, endpoint):
        compat = super().compat_options(endpoint)
        if compat and (self._native(endpoint) or endpoint.get("api") not in DEVELOPER_ROLE_APIS):
            # DSH refuses the switch on another pi-ai protocol, and its DeepSeek route has no such setting
            raise ValueError(f"dsh applies compat supports_developer_role only on {' or '.join(DEVELOPER_ROLE_APIS)} "
                             f"endpoints, not on {endpoint.get('api')} model {endpoint.get('model')}")
        return compat

    def instruction_role(self, endpoint):
        """The role DSH's pi-ai route gives the system prompt on an OpenAI protocol (None on other routes): developer
        for a reasoning model (an effort is set, see launch) unless compat or pi-ai's own detection keeps system."""
        api = endpoint.get("api")
        if self._native(endpoint) or api not in DEVELOPER_ROLE_APIS:
            return None
        if not self.options(endpoint).get("effort"):
            return "system"
        declared = self.compat_options(endpoint).get("supports_developer_role")
        if declared is not None:
            return "developer" if declared else "system"
        base, model = str(endpoint.get("base_url", "")).lower(), str(endpoint.get("model", ""))
        if api == "openai-chat" and (any(host in base for host in PI_AI_SYSTEM_ROLE_HOSTS)
                                     or "openrouter.ai" in base and not model.startswith(("anthropic/", "openai/"))):
            return "system"
        return "developer"

    def preflight(self, endpoint):
        if not endpoint:
            return None
        from .preflight import protocol_preflight
        return protocol_preflight(endpoint, self.instruction_role(endpoint))

    def version_probe(self, args):
        return Launch(list(self.cli_version_argv), {"DSH_TELEMETRY_MODE": "DISABLED"})

    def launch(self, args, paths, prompt, endpoint=None):
        options = self.options(endpoint)
        effort = options.get("effort")
        selection = {"model": endpoint["model"], **({"reasoningEffort": effort} if effort else {})}
        if self._native(endpoint):
            route = {"baseURL": endpoint["base_url"], "apiKeyEnv": endpoint["key_env"],
                     **({"reasoningEffort": effort} if effort else {})}
            patch = [{"id": "llm-deepseek", "config": route},
                     {"id": "agent-default-model", "config": {"provider": "deepseek-official", **selection}}]
        else:
            model = {"id": endpoint["model"], **({"reasoning": True, "reasoningEfforts": {effort: effort}} if effort else {})}
            compat = self.compat_options(endpoint)
            if compat:                                # only an endpoint that sets compat; others get pi-ai's detection
                model["compat"] = {PI_AI_COMPAT[key]: value for key, value in compat.items()}
            route = {"displayName": "ABench model endpoint", "apiKeyEnv": endpoint["key_env"], "api": PI_AI[endpoint["api"]],
                     "baseURL": endpoint["base_url"], "models": [model]}
            patch = [{"id": "llm-pi-ai", "config": {"providers": {"abench": route}}},
                     {"id": "agent-default-model", "config": {"provider": "abench", **selection}}]
        # web_search (DSH's default: on) only when the run turns provider-side tools on
        patch.append({"id": "tool-web", "config": {"search": self.provider_tools_on(args), "fetch": True}})
        argv = ["dsh", "--profile", "headless", "--patch", str(paths["home"] / ".dsh-abench/patch.yml"), "--json", "-"]
        env = {"DSH_TELEMETRY_MODE": "DISABLED", "DSH_PERMISSION_MODE": "danger-full-access"}
        return Launch(argv, env, prompt.encode(), {".dsh-abench/patch.yml": yaml.safe_dump(patch, sort_keys=False)})

    def summarize(self, raw, stderr=b""):
        from .trajectory import summarize_dsh
        return summarize_dsh(raw, stderr)

    def native_summary(self, directory):
        from .trajectory import summarize_dsh_sessions
        return summarize_dsh_sessions(directory)
