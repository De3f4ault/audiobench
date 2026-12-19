import re
from pathlib import Path

path = Path("src/audiobench/cli/repl/backslash_commands.py")
content = path.read_text()

# Remove Note / Capture section
content = re.sub(r'# ── Notes & Capture ──.*?# ── Help ──', '# ── Help ──', content, flags=re.DOTALL)

# Remove @register_backslash("chat"), ask, summarize
content = re.sub(r'@register_backslash\("chat"\).*?@register_backslash\("ask"\)', '@register_backslash("ask")', content, flags=re.DOTALL)
content = re.sub(r'@register_backslash\("ask"\).*?@register_backslash\("summarize"\)', '@register_backslash("summarize")', content, flags=re.DOTALL)
content = re.sub(r'@register_backslash\("summarize"\).*?@register_backslash\("import"\)', '@register_backslash("import")', content, flags=re.DOTALL)

# Remove intelligence workflows
content = re.sub(r'@register_backslash\("related"\).*?@register_backslash\("name"\)', '@register_backslash("name")', content, flags=re.DOTALL)
content = re.sub(r'@register_backslash\("suggest"\).*?def _suggest_next\(.*?\n\n', '', content, flags=re.DOTALL)
content = re.sub(r'def _suggest_next.*?return\n', '', content, flags=re.DOTALL)

# Remove occurrences of \chat, \ask, \summarize, \note in \help
content = re.sub(r'\\chat\[/\]  \\ask\[/\]  \\summarize\[/\]', '', content)

# Check and remove `from audiobench.storage.command_graph_repository import get_command_graph_repo` if needed? It's fine to leave.

path.write_text(content)

