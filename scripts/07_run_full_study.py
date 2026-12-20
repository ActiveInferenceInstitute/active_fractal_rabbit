"""Run or preview a synthetic FractalRabbit study."""

try:
    from . import _bootstrap  # noqa: F401
except ImportError:  # pragma: no cover - standalone script
    import _bootstrap  # noqa: F401

from active_fractal_rabbit.study import main

if __name__ == "__main__":
    raise SystemExit(main())
