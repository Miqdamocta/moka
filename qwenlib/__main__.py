"""Run the old ``python -m qwenlib`` entry point through ``moka``."""

from moka.__main__ import main

raise SystemExit(main())
