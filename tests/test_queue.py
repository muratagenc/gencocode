import unittest
from task_queue.queue import TaskQueue, Task

class TestTaskQueue(unittest.TestCase):
    def test_enqueue_dequeue(self):
        queue = TaskQueue()
        task1 = Task(1, 'task1', 5)
        task2 = Task(2, 'task2', 3)

        queue.enqueue(task1)
        queue.enqueue(task2)

        self.assertEqual(queue.dequeue().name, 'task1')
        self.assertEqual(queue.dequeue().name, 'task2')

    def test_peek(self):
        queue = TaskQueue()
        task1 = Task(1, 'task1', 5)
        task2 = Task(2, 'task2', 3)

        queue.enqueue(task1)
        queue.enqueue(task2)

        self.assertEqual(queue.peek().name, 'task1')

    def test_cancel(self):
        queue = TaskQueue()
        task1 = Task(1, 'task1', 5)
        task2 = Task(2, 'task2', 3)

        queue.enqueue(task1)
        queue.enqueue(task2)

        self.assertTrue(queue.cancel(1))
        self.assertFalse(queue.cancel(1))

    def test_list_tasks(self):
        queue = TaskQueue()
        task1 = Task(1, 'task1', 5)
        task2 = Task(2, 'task2', 3)

        queue.enqueue(task1)
        queue.enqueue(task2)

        tasks = queue.list_tasks()
        self.assertEqual(len(tasks), 2)

    def test_status(self):
        queue = TaskQueue()
        task1 = Task(1, 'task1', 5)
        task2 = Task(2, 'task2', 3)

        queue.enqueue(task1)
        queue.enqueue(task2)

        self.assertEqual(queue.get_status(1), "pending")
        self.assertEqual(queue.get_status(2), "pending")

    def test_priority(self):
        queue = TaskQueue()
        task1 = Task(1, 'task1', 5)
        task2 = Task(2, 'task2', 3)

        queue.enqueue(task1)
        queue.enqueue(task2)

        self.assertEqual(queue.peek().name, 'task1')

    def test_exponential_backoff(self):
        worker = Worker(TaskQueue())
        task = Task(1, 'test_task', 5)
        worker.process_task()
        self.assertEqual(task.retry_count, 0)

    # Add more tests as needed

if __name__ == "__main__":
    unittest.main()
