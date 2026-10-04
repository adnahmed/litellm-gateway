#!/usr/bin/env python3
"""Retired: do not seed free models from a historical required-name list."""


def main() -> int:
    print(
        "This legacy patcher is retired; no files were changed. "
        "Run update_opencode_zen_free_models.py to rebuild from provider sources."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
