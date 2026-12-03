"""A browser-based GUI layer for TitoOS.

Dependency-free like the rest of the package: :class:`KernelGUI` serves a
dashboard and a small JSON API from the standard library's HTTP server, with
optional bearer-token sign-in (:class:`ApiToken`, :class:`Role`) and HTTPS.
``python -m titoos.gui`` starts it on a demo kernel.
"""

from .auth import ApiToken, Role, generate_token
from .server import GUIError, KernelGUI

__all__ = ["ApiToken", "GUIError", "KernelGUI", "Role", "generate_token"]
