"""Follow the fit subprocess's progress file and render it in this terminal."""
import json

from ..progress_display import ProgressDisplay


class ProgressFollower:
    """Read whole JSON lines appended to ``path`` since the last poll."""

    def __init__(self, path, *, show=True, recorder=None, **display_options):
        self.path, self.offset, self.partial = path, 0, ''
        self.display = ProgressDisplay(**display_options) if show else None
        # A fit-path recorder sees every record and forwards it to the display.
        self.recorder = recorder
        self.update = recorder.update if recorder else (self.display.update if show else lambda r: None)
        if recorder and show:
            recorder.forward = self.display.update

    def poll(self):
        try:
            with open(self.path) as stream:
                stream.seek(self.offset)
                text = stream.read()
                self.offset = stream.tell()
        except FileNotFoundError:
            return
        lines = (self.partial+text).split('\n')
        self.partial = lines.pop()
        for line in lines:
            if line:
                self.update(json.loads(line))

    def close(self):
        self.poll()
        if self.display:
            self.display.close()
