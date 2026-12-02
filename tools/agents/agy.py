"""Antigravity CLI (`agy`) with the operator's Antigravity subscription login (auth: antigravity).

agy has no API-key mode here: the runner installs the operator's login cache into the agent HOME through
agy_auth.py, as Codex does with a ChatGPT login, and writes a refreshed cache back after the run.

Provider-side tools are the main risk of this CLI: search_web runs Google Search at the model host, so neither the
logged egress proxy nor a case's blocklist sees it, and agy's own permission rules do not stop it. A PreToolUse hook
in ~/.gemini/config/hooks.json denies them (agy fails closed when a hook fails). The agent owns its HOME and could
remove the hook, so the trajectory summary also detects any such tool step that was not denied, from stdout and from
every conversation transcript (subagents appear only there), and the run record then makes the run unscorable.
"""
import json
import re

from .base import Agent, Launch, pinned

TOKEN_FILE = '.gemini/antigravity-cli/antigravity-oauth-token'     # HOME-relative; agy_auth.py writes it
# The first message of the preflight conversation, so that its transcript is told apart from the agent's.
PREFLIGHT_PROMPT = 'Reply exactly authenticated. Do not use tools or read files.'

# The `tools` of agy 1.5.16's init event: every registered tool (the model is offered a subset). Recorded on
# 2026-11-24 in API-key mode against a fake endpoint, before any subscription login; the summary records any
# difference (trajectory.tool_list), so a run under subscription auth shows whether this list still holds.
EXPECTED_TOOLS = (
    'ask_custom_permission', 'ask_permission', 'ask_question', 'browser_click_element', 'browser_drag_pixel_to_pixel',
    'browser_get_dom', 'browser_get_network_request', 'browser_input', 'browser_list_network_requests',
    'browser_mouse_down', 'browser_mouse_up', 'browser_move_mouse', 'browser_press_key', 'browser_refresh_page',
    'browser_resize_window', 'browser_scroll', 'browser_scroll_dom', 'browser_select_option', 'browser_subagent',
    'call_mcp_tool', 'capture_browser_console_logs', 'capture_browser_screenshot', 'click_browser_pixel',
    'command_status', 'define_subagent', 'delete_knowledge', 'execute_browser_javascript', 'find_by_name', 'finish',
    'generate_image', 'grep_search', 'invoke_subagent', 'list_browser_pages', 'list_dir', 'list_permissions',
    'list_plugin_accounts', 'list_resources', 'manage_inbox', 'manage_subagents', 'manage_task',
    'multi_replace_file_content', 'notebook_edit', 'notebook_execution', 'open_browser_url', 'read_browser_page',
    'read_resource', 'read_url_content', 'replace_file_content', 'run_command', 'run_workflow', 'schedule',
    'search_marketplace', 'search_web', 'sed_file', 'send_command_input', 'send_message', 'view_file', 'wait',
    'wait_5_seconds', 'write_to_file')

# Denied tools, by name, plus any tool whose name mentions a browser (a pattern, so a browser tool this list misses is
# denied as well): search_web (Google Search at the model host) and read_url_content (Google's fetch service) run
# at the provider; the browser tools drive a browser outside the proxy's view; generate_image runs at the provider;
# search_marketplace and the MCP tools reach plugin and MCP services.
DENIED_NAMES = ('search_web', 'read_url_content', 'generate_image', 'search_marketplace', 'call_mcp_tool',
                'read_resource', 'list_resources')
DENY_PATTERN = '^(' + '|'.join(DENIED_NAMES) + '|.*browser.*)$'
DENIED = re.compile(DENY_PATTERN)


def provider_tool(name) -> bool:
    """Whether a tool is one the deny hook blocks (its use, when not denied, makes the run unscorable)."""
    return bool(DENIED.fullmatch(str(name or '')))


HOOKS = {'abench-deny-provider-tools': {'PreToolUse': [{'matcher': DENY_PATTERN, 'hooks': [{
    'type': 'command', 'timeout': 10,
    'command': "printf '%s'" % json.dumps({'decision': 'deny', 'reason': 'disabled by ABench'}, separators=(',', ':'))}]}]}}

# --settings (this session only, never saved; agy rejects unknown keys): no terminal sandbox (the container is the
# sandbox), edits and tools auto-approved, a quota that runs out fails instead of spending paid credits, no tips or
# surveys, and agy's own web-fetch, browser and MCP permissions denied.
SETTINGS = {'enableTerminalSandbox': False, 'agentMode': 'accept-edits', 'toolPermission': 'always-proceed',
            'artifactReviewPolicy': 'always-proceed', 'useG1Credits': False, 'showTips': False,
            'showFeedbackSurvey': False, 'permissions': {'deny': ['read_url(*)', 'execute_url(*)', 'mcp(*)']}}
# The preflight only answers: plan mode, no permission bypass, nothing auto-approved.
PREFLIGHT_SETTINGS = {'enableTerminalSandbox': False, 'useG1Credits': False, 'showTips': False,
                      'showFeedbackSurvey': False, 'permissions': {'deny': ['read_url(*)', 'execute_url(*)', 'mcp(*)']}}


def _compact(value):
    return json.dumps(value, separators=(',', ':'))


class Agy(Agent):
    """`agy --output-format stream-json` with the prompt on stdin, run from the workspace, the view added as a second
    workspace folder. Self-update is off (the bundle is read-only as well) and the login lives in a file, never in a
    keyring."""
    name = 'agy'
    version = pinned('agy')['version']
    protocols = ('antigravity',)
    default_model = 'agy-neon-high'
    needs_network = True
    parameters = ()            # the model id carries the effort level (gemini-4-neon-high), so --effort is refused
    efforts = ()
    disabled_tools = tuple(t for t in EXPECTED_TOOLS if provider_tool(t))
    session_logs = ('.gemini/antigravity-cli/brain', '.gemini/antigravity-cli/conversations',
                    '.gemini/antigravity-cli/log')
    # HOME-relative credential files, never collected even if a session-log directory came to contain them
    private_files = (TOKEN_FILE, '.config/antigravity')
    cli_version_argv = ('agy', '--version')
    preflight_timeout = 240     # the CLI itself retries 429 and 503 for about 150 seconds before it gives up
    environment = {'AGY_CLI_DISABLE_AUTO_UPDATE': 'true', 'AGY_CLI_FORCE_FILE_TOKEN_STORAGE': 'true'}

    def options(self, endpoint):
        if 'effort' in ((endpoint or {}).get('parameters') or {}):
            raise ValueError(f"agy takes no effort setting: the model id carries it ({(endpoint or {}).get('model')}); "
                             'choose a model configuration with the effort you want instead of --effort')
        return super().options(endpoint)

    def _check(self, endpoint):
        self.options(endpoint)
        if (endpoint or {}).get('auth') != 'antigravity':
            raise ValueError('agy runs only with an Antigravity subscription login (a model configuration with '
                             'auth: antigravity)')

    def preflight(self, endpoint):
        self._check(endpoint)
        argv = ['python3', '/abench/control/agy_auth.py', 'agy', '--output-format', 'stream-json', '--mode', 'plan',
                '--disable-slash-commands', '--model', endpoint['model'], '--settings', _compact(PREFLIGHT_SETTINGS)]
        return Launch(argv, {}, PREFLIGHT_PROMPT.encode())

    def launch(self, args, paths, prompt, endpoint=None):
        self._check(endpoint)
        # A run that turns provider-side tools on (ABENCH_ALLOW_PROVIDER_TOOLS=1) gets neither the deny hook nor the
        # settings deny list; the summary still reports every such step (provider_tool_use), which then stays scorable.
        on = self.provider_tools_on(args)
        settings = {k: v for k, v in SETTINGS.items() if k != 'permissions'} if on else SETTINGS
        argv = ['python3', '/abench/control/agy_auth.py', 'agy', '--output-format', 'stream-json',
                '--dangerously-skip-permissions', '--mode', 'accept-edits', '--disable-slash-commands',
                '--model', endpoint['model'], '--add-dir', str(paths['view']), '--settings', _compact(settings)]
        return Launch(argv, dict(self.environment), prompt.encode(),
                      {} if on else {'.gemini/config/hooks.json': json.dumps(HOOKS, indent=2) + '\n'})

    def summarize(self, raw, stderr=b''):
        from .trajectory import summarize_agy
        return summarize_agy(raw, stderr, expected_tools=EXPECTED_TOOLS, provider_tool=provider_tool)

    def native_summary(self, directory):
        from .trajectory import summarize_agy_transcripts
        return summarize_agy_transcripts(directory, provider_tool=provider_tool, preflight_prompt=PREFLIGHT_PROMPT)
