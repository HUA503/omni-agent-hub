"""Transport adapters for Omni Agent Hub."""

from .acp_adapter import ACPAdapter
from .antigravity_adapter import AntigravityHTTPAdapter
from .base import AdapterError, AdapterExecutor, BaseAdapter
from .cli_adapter import CLIAdapter
from .desktop_uia_adapter import DesktopUIAAdapter
from .openai_adapter import OpenAIAPIAdapter

__all__ = [
    "ACPAdapter",
    "AdapterError",
    "AdapterExecutor",
    "AntigravityHTTPAdapter",
    "BaseAdapter",
    "CLIAdapter",
    "DesktopUIAAdapter",
    "OpenAIAPIAdapter",
]
