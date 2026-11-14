This directory holds task specifications consumed by `tools/codex_task.py`, the Codex worker.
`task_id` uniquely identifies the task, while `objective` states the result the worker must achieve.
`constraints` defines the worker's limits, and `acceptance_criteria` lists the checks required for success.
`files_allowed` restricts which files may change; `base` selects the starting revision; and `timeout_s` sets the execution timeout in seconds.
The orchestrator verifies each result before making any commit.
