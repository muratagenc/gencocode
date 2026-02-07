import json

class TaskSerializer:
    def serialize(self, task: Task) -> str:
        return json.dumps(task.__dict__)

    def deserialize(self, serialized_task: str) -> Task:
        data = json.loads(serialized_task)
        return Task(data['id'], data['name'], data['priority'])