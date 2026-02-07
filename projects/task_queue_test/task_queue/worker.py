import time
from typing import Callable, Any

class Worker:
    def __init__(self, task_queue: TaskQueue, max_concurrency: int = 10):
        self.task_queue = task_queue
        self.max_concurrency = max_concurrency
        self.concurrency_count = 0
        self.backoff_factor = 2
        self.backoff_max = 60

    def work(self):
        while True:
            with self.task_queue.lock:
                if self.concurrency_count < self.max_concurrency and self.task_queue.queue:
                    task = self.task_queue.get_next_task()
                    self.concurrency_count += 1
                    try:
                        self._execute_task(task)
                    except Exception as e:
                        print(f"Task {task.name} failed: {e}")
                        time.sleep(self.backoff_factor * (2 ** (self.backoff_factor - 1)))
                    finally:
                        self.concurrency_count -= 1

    def _execute_task(self, task: Task):
        # Placeholder for actual task execution
        print(f"Executing task: {task.name}")