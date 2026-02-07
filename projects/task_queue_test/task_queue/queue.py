import heapq
from typing import List, Dict

class Task:
    def __init__(self, id: int, name: str, priority: int):
        self.id = id
        self.name = name
        self.priority = priority

    def __lt__(self, other):
        return self.priority < other.priority


class TaskQueue:
    def __init__(self):
        self.queue = []
        self.lock = threading.Lock()

    def add_task(self, task: Task):
        with self.lock:
            heapq.heappush(self.queue, task)

    def get_next_task(self) -> Task:
        with self.lock:
            return heapq.heappop(self.queue)