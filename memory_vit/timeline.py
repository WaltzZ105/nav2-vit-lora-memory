"""Shared causal retention policy for training and online navigation."""
from collections import deque

from common import FAR_SLOTS, RECENT_SLOTS, WRITE_INTERVAL


class Timeline:
    def __init__(self):
        self.recent = deque()
        self.far = []

    def append(self, tick, value):
        if tick < 0 or tick % WRITE_INTERVAL or (self.recent and tick <= self.recent[-1][0]):
            raise ValueError('Keyframes must be written once at increasing even ticks')
        self.recent.append((tick, value))
        if len(self.recent) > RECENT_SLOTS:
            self.far.append(self.recent.popleft())
        if len(self.far) > FAR_SLOTS:
            remove = min(range(1, len(self.far) - 1),
                         key=lambda i: self.far[i + 1][0] - self.far[i - 1][0])
            self.far.pop(remove)

    def entries(self):
        return [*self.far, *self.recent]
