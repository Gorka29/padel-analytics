"""`gpuq`: cola de trabajos de GPU local, un trabajo a la vez (ADR-016). Sólo stdlib."""

from .config import BudgetNotConfigured, QueueConfig
from .queue import Queue
from .spec import JobError
from .worker import Worker

__all__ = ["BudgetNotConfigured", "JobError", "Queue", "QueueConfig", "Worker"]
