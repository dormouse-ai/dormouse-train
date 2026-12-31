"""kernels/: the single home of kernel implementations (pilot skeleton).

One implementation per op. Nothing in ``src/`` imports this package yet;
promotion replaces the production path, never coexists with it. See README.md.
"""

from .rmsnorm import rmsnorm

__all__ = ["rmsnorm"]
