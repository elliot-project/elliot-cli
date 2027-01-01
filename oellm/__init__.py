"""The old name of ``elliot_eval``: ``oellm.x`` is the ``elliot_eval.x`` module itself."""

import importlib
import importlib.abc
import importlib.util
import os
import sys
import warnings

from elliot_eval import __version__

# Silent when the command of an old editable install completes a word on TAB.
if "_OELLM_EVAL_COMPLETE" not in os.environ:
    warnings.warn(
        "the oellm package is now called elliot_eval; the old name will be removed "
        "in a later release",
        FutureWarning,  # Python hides a DeprecationWarning raised for a plugin
        stacklevel=2,
    )


class _OldName(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Answers imports of ``oellm.x`` with the module ``elliot_eval.x``."""

    @staticmethod
    def _new_name(name: str) -> str:
        return "elliot_eval" + name.removeprefix(__name__)

    def find_spec(self, name, path=None, target=None):
        if not name.startswith(f"{__name__}."):
            return None
        new = importlib.util.find_spec(self._new_name(name))
        if new is None:
            return None
        return importlib.util.spec_from_loader(
            name,
            self,
            origin=new.origin,
            is_package=new.submodule_search_locations is not None,
        )

    def exec_module(self, module):
        # The import system hands out whatever sys.modules holds after this call.
        new = importlib.import_module(self._new_name(module.__name__))
        sys.modules[module.__name__] = new

    def get_code(self, name):
        """The code to run for ``python -m oellm.x``."""
        new = self._new_name(name)
        return importlib.util.find_spec(new).loader.get_code(new)


# First in line, so files left over from an old install are not picked up instead.
sys.meta_path.insert(0, _OldName())
