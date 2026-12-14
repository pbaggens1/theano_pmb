# PMB / PMB-review: pkg_resources is deprecated; read the installed version
# with importlib.metadata and fall back to the patched release number.
try:
    from importlib.metadata import version as _version, PackageNotFoundError
    __version__ = _version('scikit-cuda')
except Exception:
    __version__ = "0.5.3"
