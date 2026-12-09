"""Session-based conversation memory (in-process, bounded LRU)."""
from collections import OrderedDict, deque
from threading import Lock


class SessionMemory:
    def __init__(self, max_turns: int = 6, max_sessions: int = 500):
        self.max_turns, self.max_sessions = max_turns, max_sessions
        self._sessions: OrderedDict[str, deque] = OrderedDict()
        self._lock = Lock()

    def history(self, session_id: str) -> list[tuple[str, str]]:
        with self._lock:
            return list(self._sessions.get(session_id, []))

    def add_turn(self, session_id: str, question: str, answer: str) -> None:
        with self._lock:
            turns = self._sessions.setdefault(session_id, deque(maxlen=self.max_turns))
            turns.append((question, answer))
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
