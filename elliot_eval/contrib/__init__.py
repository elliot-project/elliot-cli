# Contrib plugin packages live here.
# Each sub-package must contain a suite.py exposing the plugin protocol.
# See elliot_eval/registry.py for the full protocol documentation.

import logging
from pathlib import Path

# A plugin that was added to a checkout without being committed stays behind in
# oellm/contrib, this folder's name before the rename. Find it there too.
_here = Path(__file__).parent
_old = _here.parents[1] / "oellm" / "contrib"
_left_behind = sorted(
    suite.parent.name
    for suite in _old.glob("*/suite.py")
    if not (_here / suite.parent.name).is_dir()
)
if _left_behind:
    __path__.append(str(_old))
    logging.getLogger(__name__).warning(
        "oellm/contrib is now elliot_eval/contrib; move your plugin there: %s",
        ", ".join(_left_behind),
    )
