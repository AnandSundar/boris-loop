"""Runnable demo for the Boris Loop starter kit.

Usage:
    python demo.py                       # default: read fixtures/intro.html
    python demo.py https://example.com   # override: fetch a real URL

The demo wires up boris_loop, runs a single task, and prints a one-line
summary to stderr. It exits 0 on success, 1 on a missing API key, and 1
if the loop returns the `boris_loop: max_iters ...` error string.

The script chdirs to its own directory so the report file lands next
to this script regardless of where the user invokes it from.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Make `import boris` and `import tools` work even when this script is
# invoked via an absolute path. The directory itself is fixed at import time.
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))


DEFAULT_TASK = (
    "Read the local file fixtures/intro.html, extract the 5 most important "
    "points, and write them as a markdown report to ./report.md. "
    'Call finish("done") when report.md is written.'
)


def build_task(url: str | None) -> str:
    """Build the task string for the model.

    With no URL, the model uses read_file on a local fixture (the default,
    works offline, no API key for the docs site needed). With a URL, the
    model uses web_fetch instead.
    """
    if url is None:
        return DEFAULT_TASK
    return (
        f"Fetch {url}, extract the 5 most important points, and write them "
        "as a markdown report to ./report.md. "
        'Call finish("done") when report.md is written.'
    )


def main() -> int:
    # Run from this script's directory so write_file("report.md") lands next
    # to demo.py, not in whatever cwd the user invoked from. Doing it here
    # (not at module import) means tests that chdir before calling main()
    # still observe the script-dir change.
    os.chdir(_HERE)

    # Fail fast on the most common user mistake: no API key.
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "error: ANTHROPIC_API_KEY is not set. Export it in your environment "
            "before running demo.py.",
            file=sys.stderr,
        )
        return 1

    url = sys.argv[1] if len(sys.argv) > 1 else None
    task = build_task(url)

    # Import after the API-key check so the error message wins on the
    # missing-key path without paying the SDK import cost.
    from boris import boris_loop  # noqa: E402 — late import by design

    result = boris_loop(task, verbose=True)
    print(f"loop finished: {result}", file=sys.stderr)

    if result.startswith("boris_loop: "):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
