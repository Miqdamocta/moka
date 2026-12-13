"""Compatibility shim: this package was renamed to ``moka``.

Importing ``qwenlib`` still works; new code should use ``moka``.
"""

from moka import *  # noqa: F401,F403
from moka import MokaError as QwenError  # noqa: F401
from moka import __version__  # noqa: F401
