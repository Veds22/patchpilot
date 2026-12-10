"""End-to-end check of the MCP server + guardrails, no LLM. Server must be running."""
import asyncio
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient

from app.config import settings
from app.workspace import prepare_workspace

RUN_ID = "smoke_001"
FIX = """--- a/windows.py
+++ b/windows.py
@@ -1,3 +1,3 @@
 def moving_sum(nums, k):
     \"\"\"Return the sum of every window of k consecutive items.\"\"\"
-    return [sum(nums[i:i + k]) for i in range(len(nums) - k)]
+    return [sum(nums[i:i + k]) for i in range(len(nums) - k + 1)]
"""
BAD = "--- a/test_windows.py\n+++ b/test_windows.py\n@@ -1,1 +1,1 @@\n-x\n+y\n"


def text(res) -> str:  # adapter version differences: str or list of content blocks
    if isinstance(res, str):
        return res
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in res)


async def main() -> None:
    prepare_workspace(RUN_ID, settings.allowed_repos_list[0], "bug_01_off_by_one")
    client = MultiServerMCPClient(
        {"repo-tools": {"url": settings.mcp_url, "transport": "streamable_http"}})
    tools = {t.name: t for t in await client.get_tools()}
    print("tools:", sorted(tools))

    async def call(name: str, **args) -> str:
        return text(await tools[name].ainvoke({"run_id": RUN_ID, **args}))

    print("\n-- list_files\n", await call("list_files"))
    print("\n-- run_tests (expect failures)\n", (await call("run_tests"))[:300])
    print("\n-- apply_patch on a test file (expect rejection)\n", await call("apply_patch", diff=BAD))
    print("\n-- apply_patch real fix\n", await call("apply_patch", diff=FIX))
    print("\n-- run_tests (expect pass)\n", (await call("run_tests"))[:300])


if __name__ == "__main__":
    asyncio.run(main())
    sys.exit(0)