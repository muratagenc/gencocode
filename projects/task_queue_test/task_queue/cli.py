import argparse
from task_queue.queue import TaskQueue
from task_queue.worker import Worker

def main():
    parser = argparse.ArgumentParser(description="Task Queue System")
    parser.add_argument("action", choices=["add", "work"], help="Action to perform (add or work)")
    args = parser.parse_args()

    if args.action == "add":
        # Add tasks here
        pass
    elif args.action == "work":
        task_queue = TaskQueue()
        worker = Worker(task_queue)
        worker.work()

if __name__ == "__main__":
    main()