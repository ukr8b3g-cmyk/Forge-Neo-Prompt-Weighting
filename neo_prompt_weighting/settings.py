import json
import logging
import os
import tempfile
from pathlib import Path
from threading import Lock

_LOG = logging.getLogger("neo_prompt_weighting")
_LOCK = Lock()


class StartupSetting:
    def __init__(self, path):
        self.path = Path(path)
        self.active = self.read()

    def read(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return isinstance(data, dict) and data.get("enabled") is True
        except FileNotFoundError:
            return False
        except (ValueError, OSError):
            _LOG.warning("Could not read startup setting; using OFF.", exc_info=True)
            return False

    def save(self, enabled):
        with _LOCK:
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                                 prefix=".neo-prompt-weight-", delete=False) as fh:
                    tmp = Path(fh.name)
                    json.dump({"enabled": bool(enabled)}, fh)
                os.replace(tmp, self.path)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
