import unittest
from task_queue.queue import Task, TaskQueue

class TestTaskQueue(unittest.TestCase):
    def test_add_task(self):
        queue = TaskQueue()
        task1 = Task(1, "task1", 1)
        task2 = Task(2, "task2", 2)

        queue.add_task(task1)
        queue.add_task(task2)

        self.assertEqual(len(queue.queue), 2)
        self.assertEqual(queue.get_next_task().name, "task2")

    def test_get_next_task(self):
        queue = TaskQueue()
        task1 = Task(1, "task1", 1)
        task2 = Task(2, "task2", 2)

        queue.add_task(task1)
        queue.add_task(task2)

        self.assertEqual(queue.get_next_task().name, "task2")
        self.assertEqual(queue.get_next_task().name, "task1")

if __name__ == "__main__":
    unittest.main()