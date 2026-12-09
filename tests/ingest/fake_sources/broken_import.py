"""Fail at import, the way a made-up source that needs a missing package would."""
import importlib

importlib.import_module("no_such_package_for_the_tests")
