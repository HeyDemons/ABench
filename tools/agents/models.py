"""Resolve endpoints independently of harness; returned records contain names, never keys."""
import ipaddress
import os
import re
import socket
from pathlib import Path
from urllib.parse import urlsplit
import yaml

ROOT = Path(__file__).resolve().parents[2]

CUSTOM = "+custom"
PROVIDER_TOOLS = "+provider-tools"
# Optional per-endpoint wire-compatibility switches (models.yaml `compat`), each a boolean a harness applies or refuses
# (Agent.compat_options); an endpoint without them is sent exactly what the harness sends by default.
# supports_developer_role: false keeps the system prompt in the `system` role for an endpoint that rejects `developer`.
COMPAT = ("supports_developer_role",)


def label(name, base_url=None, model=None, path=None, provider_tools=False):
    """The model part of a run's directory, of run_config.model and of job report groups: the configuration's name,
    or <name>+custom when --base-url or --claude-model gives it another endpoint or model id, so that such a run is
    never taken for the configuration; then +provider-tools when the run turns the harness's provider-side tools on
    (ABENCH_ALLOW_PROVIDER_TOOLS=1), so that it is never compared with the default runs. Reads spec/models.yaml only
    (no DNS, no credential)."""
    suffix = PROVIDER_TOOLS if provider_tools and name is not None else ""
    if name is None or not (base_url or model):
        return name if name is None else name + suffix
    cfg = yaml.safe_load(Path(path or ROOT / "spec/models.yaml").read_text())["models"].get(name) or {}
    changed = (base_url and base_url.rstrip("/") != str(cfg.get("base_url", "")).rstrip("/")
               or model and model != cfg.get("model"))
    return (name + CUSTOM if changed else name) + suffix


def resolve(agent, name=None, base_url=None, allow_private=False, oj=None, path=None):
    name = name or agent.default_model
    if name is None:
        if base_url:
            raise ValueError("this agent has no model protocol")
        return None
    entries = yaml.safe_load(Path(path or ROOT / "spec/models.yaml").read_text())["models"]
    if name not in entries:
        raise ValueError(f"unknown model configuration {name!r}")
    cfg = dict(entries[name])
    if cfg.get("api") not in agent.protocols:
        raise ValueError(f"{agent.name} does not support {cfg.get('api')}")
    if set(cfg) - {"api", "base_url", "model", "key_env", "parameters", "auxiliary_models", "auth", "compat"}:
        raise ValueError("unknown model configuration fields")
    if "compat" in cfg and (not isinstance(cfg["compat"], dict) or set(cfg["compat"]) - set(COMPAT)
                            or not all(isinstance(v, bool) for v in cfg["compat"].values())):
        raise ValueError(f"model configuration {name!r}: compat takes only {', '.join(COMPAT)}, each true or false")
    if cfg.get('auth') not in (None, 'chatgpt', 'antigravity'):
        raise ValueError('unknown model authentication mode')
    if cfg.get('auth') == 'chatgpt' and (agent.name != 'codex' or base_url
            or cfg['base_url'] != 'https://chatgpt.com/backend-api/codex'
            or cfg.get('key_env') != 'ABENCH_CODEX_AUTH_JSON'):
        raise ValueError('ChatGPT subscription auth requires Codex and its official endpoint; no base-url override')
    if (cfg.get('auth') == 'antigravity') != (cfg.get('api') == 'antigravity'):
        raise ValueError('the antigravity protocol and auth: antigravity go together')
    if cfg.get('auth') == 'antigravity':
        # agy reaches its subscription hosts by itself; base_url names the model host the egress policy lists for it
        import egress_proxy
        from .credentials import SUBSCRIPTIONS
        login = SUBSCRIPTIONS['antigravity']
        hosts = (egress_proxy.load_policy().get('harness_allow') or {}).get(login['harness']) or []
        if (agent.name != login['harness'] or base_url or cfg.get('key_env') != login['key_env']
                or urlsplit(str(cfg.get('base_url', ''))).hostname not in hosts):
            raise ValueError('Antigravity subscription auth requires agy and a model host of its egress policy '
                             '(spec/egress_policy.yaml harness_allow.agy); no base-url override')
    source = "models.yaml"
    environment = os.environ.get("ANTHROPIC_BASE_URL") if cfg["api"] == "anthropic" else None
    if base_url:
        cfg["base_url"], source = base_url, "command_line"
    elif environment and environment.rstrip("/") != cfg["base_url"].rstrip("/"):
        # Records and reports name the configuration; silently sending it elsewhere would mislabel results, with or
        # without --model. --base-url sends it elsewhere visibly: the run is labelled <name>+custom.
        raise ValueError(f"ANTHROPIC_BASE_URL is set to another endpoint than model configuration {name!r}; "
                         "unset it, or pass --base-url to use that endpoint")
    u = urlsplit(cfg["base_url"])
    if u.scheme != "https" or not u.hostname or u.username or u.password or u.fragment or u.query:
        raise ValueError("model endpoint must be an HTTPS URL without credentials, query or fragment")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", cfg.get("key_env", "")):
        raise ValueError("invalid model key_env")
    host, port = u.hostname.lower().rstrip("."), u.port or 443
    private = host == "localhost" or host.endswith(".localhost")
    try:
        private |= not ipaddress.ip_address(host).is_global
    except ValueError:
        try:
            private |= any(not ipaddress.ip_address(x[4][0]).is_global
                           and ipaddress.ip_address(x[4][0]) not in ipaddress.ip_network("198.18.0.0/15")
                           for x in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM))
        except OSError:
            pass  # proxy resolves names when host DNS is unavailable
    if private and not allow_private:
        raise ValueError("private model endpoint requires --allow-private-model-endpoint")
    import egress_proxy as e
    pol = e.policy_for_case(oj or {}, agent.name)
    for pattern in pol["deny"] + pol["case_deny"]:
        if e._match(host, pattern):
            raise ValueError(f"model endpoint is blocked by case/global policy: {host}")
    cfg.update(name=name, host=host, port=port, source=source, allow_private=bool(allow_private), actual_models=[])
    return cfg
