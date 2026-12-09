"""Shared helper for loading MCP server tools from a TOML config blob.

Used by ``cli/ask.py``, ``cli/serve.py``, ``system/builder.py`` and
``server/agent_manager_routes.py`` so each call site doesn't reimplement
the server-config → transport → client → discovered-tools pipeline.

The returned tuple of ``(tools, clients)`` is load-bearing: the caller
MUST hold a reference to ``clients`` for as long as the tools are used,
otherwise the MCP transport sessions get garbage-collected and the
underlying HTTP connections close mid-execution (see #461 adversarial
review). The recommended pattern is to stash the client list on the
agent so they share its lifetime:

    tools, mcp_clients = load_mcp_tools_from_config(config.tools.mcp)
    agent = AgentCls(tools=tools, ...)
    agent._mcp_clients = mcp_clients   # keep transports alive
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from openjarvis.core.types import ToolSpec  # noqa: F401
    from openjarvis.mcp.client import MCPClient
    from openjarvis.tools._stubs import BaseTool

logger = logging.getLogger(__name__)


def load_mcp_tools_from_config(
    mcp_cfg: Any,
    *,
    allowed_names: Optional[set[str]] = None,
    config_dir: Optional[Path] = None,
) -> tuple[list["BaseTool"], list["MCPClient"]]:
    """Load tools from every server in ``mcp_cfg.servers``.

    Returns ``(tools, clients)``. ``clients`` is the list of live
    ``MCPClient`` instances — keep a reference or the transports get
    GC'd. Failures in any single server are logged and that server is
    skipped; the rest are returned as a best-effort batch.

    ``servers`` is either inline JSON or a path to a JSON file, resolved
    exactly like ``SystemBuilder`` does via
    :func:`openjarvis.core.config.resolve_mcp_servers`. Relative paths are
    resolved against ``config_dir`` — pass ``config._config_dir`` — which
    defaults to the OpenJarvis home directory.

    ``allowed_names`` is an outer filter applied after each server's
    own include/exclude filter. Pass the caller's `--tools`/`enabled`
    list to honour CLI scoping; pass ``None`` to take every tool.

    Returns ``([], [])`` when mcp is disabled or no servers are
    configured — no exception, no warning.
    """
    # ``enabled`` and ``servers`` come from openjarvis.core.config's
    # MCPConfig dataclass; accept duck-typed equivalents for tests.
    enabled = getattr(mcp_cfg, "enabled", False)
    servers_blob = getattr(mcp_cfg, "servers", None)
    if not enabled or not servers_blob:
        return [], []

    try:
        if isinstance(servers_blob, str):
            from openjarvis.core.config import resolve_mcp_servers
            from openjarvis.core.paths import get_config_dir

            server_list = resolve_mcp_servers(
                servers_blob, config_dir or get_config_dir()
            )
        else:
            server_list = servers_blob
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        logger.warning("Failed to parse MCP servers config: %s", exc)
        return [], []
    if not isinstance(server_list, list):
        logger.warning(
            "MCP servers config is not a list (got %r) — skipping MCP discovery",
            type(server_list).__name__,
        )
        return [], []

    # Imported lazily so that `openjarvis.mcp.loader` can be imported
    # cheaply from CLI startup paths without dragging in the heavy MCP
    # client stack until something actually wants to discover tools.
    from concurrent.futures import ThreadPoolExecutor
    from openjarvis.mcp.client import MCPClient
    from openjarvis.mcp.transport import StdioTransport, StreamableHTTPTransport
    from openjarvis.tools.mcp_adapter import MCPToolProvider

    def _load_one(server_cfg: Any) -> tuple[list["BaseTool"], Optional["MCPClient"]]:
        cfg: dict[str, Any] = {}
        try:
            cfg = json.loads(server_cfg) if isinstance(server_cfg, str) else server_cfg
            name = cfg.get("name", "<unnamed>")
            url = cfg.get("url")
            token = cfg.get("token")
            command = cfg.get("command", "")
            args = cfg.get("args", [])

            if url:
                transport = StreamableHTTPTransport(url=url, token=token)
            elif command:
                env_map: dict[str, str] = {}
                raw_env_file = cfg.get("env_file")
                if raw_env_file:
                    env_path = Path(raw_env_file)
                    if not env_path.is_absolute() and config_dir is not None:
                        env_path = config_dir / env_path
                    if env_path.is_file():
                        for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
                            stripped = line.strip()
                            if not stripped or stripped.startswith("#") or "=" not in stripped:
                                continue
                            k, v = stripped.split("=", 1)
                            env_map[k.strip()] = v.strip().strip('"').strip("'")
                if isinstance(cfg.get("env"), dict):
                    for k, v in cfg["env"].items():
                        env_map[str(k)] = str(v)
                if env_map:
                    transport = StdioTransport(
                        command=[command] + args,
                        env=env_map,
                    )
                else:
                    transport = StdioTransport(command=[command] + args)
            else:
                logger.warning(
                    "MCP server '%s' has neither 'url' nor 'command' — skipping",
                    name,
                )
                return [], None

            client = MCPClient(transport)
            try:
                client.initialize()
            except Exception:
                # Not yet in `clients`, so nothing else will ever close it
                # (and the underlying subprocess/connection pool) if we
                # don't do it here (#753).
                try:
                    client.close()
                except Exception as cleanup_exc:
                    # Cleanup is best-effort here. Preserve the initialize()
                    # exception as the discovery failure while still making a
                    # failed cleanup visible to operators.
                    logger.warning(
                        "Failed to close MCP client for '%s' after "
                        "initialization failed: %s",
                        name,
                        cleanup_exc,
                        exc_info=True,
                    )
                raise
            try:
                provider = MCPToolProvider(client)
                discovered = provider.discover()
            except Exception:
                try:
                    client.close()
                except Exception:
                    pass
                raise

            include_tools = set(cfg.get("include_tools", []))
            exclude_tools = set(cfg.get("exclude_tools", []))
            if include_tools:
                discovered = [t for t in discovered if t.spec.name in include_tools]
            if exclude_tools:
                discovered = [t for t in discovered if t.spec.name not in exclude_tools]
            if allowed_names is not None:
                discovered = [t for t in discovered if t.spec.name in allowed_names]

            logger.info(
                "Discovered %d MCP tools from server '%s'", len(discovered), name
            )
            return discovered, client
        except Exception as exc:  # per-server isolation
            logger.warning(
                "Failed to discover MCP tools from '%s': %s",
                cfg.get("name", "<unnamed>") if isinstance(cfg, dict) else "<unparsed>",
                exc,
            )
            return [], None

    tools: list["BaseTool"] = []
    clients: list["MCPClient"] = []
    if not server_list:
        return tools, clients

    max_workers = min(8, len(server_list))
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="mcp-init") as pool:
        results = list(pool.map(_load_one, server_list))

    for discovered, client in results:
        if client is not None:
            clients.append(client)
        tools.extend(discovered)

    return tools, clients
