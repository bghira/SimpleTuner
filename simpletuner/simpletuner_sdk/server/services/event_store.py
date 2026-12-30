"""
Event store service for managing training events and callbacks.
Provides shared storage for events in unified mode.
"""

import logging
import threading
import time
from collections import OrderedDict, deque
from typing import Any, Dict, List, Optional

from .callback_events import CallbackEvent

logger = logging.getLogger("EventStore")

DEFAULT_VALIDATION_HISTORY_STEPS = 32
# Bound even a single step with many separately delivered prompts to the size of the event dock.
MAX_VALIDATION_EVENTS = 500


class EventStore:
    """Keep callbacks in arrival order with separate limits for progress and completed samples."""

    def __init__(self, max_events: int = 1000, validation_history_steps: int = DEFAULT_VALIDATION_HISTORY_STEPS):
        self.max_events = max_events
        self._events: dict[int, dict] = {}
        self._ordinary: deque[int] = deque()
        self._validation_steps: OrderedDict[tuple, deque[int]] = OrderedDict()
        self.validation_history_steps = validation_history_steps
        self.validation_revision = 0
        self.lock = threading.Lock()
        self.event_counter = 0

    def add_event(self, event: Dict[str, Any]) -> int:
        """Add a raw event from a direct dispatcher."""
        index, _ = self.record(event, CallbackEvent.from_message(event.get("raw", event)))
        return index

    def record(self, event: dict, callback: CallbackEvent) -> tuple[int, list[int]]:
        """Return the assigned index and any evictions so the typed cache follows the same policy."""
        with self.lock:
            event.setdefault("timestamp", time.time())
            index = self.event_counter
            self.event_counter += 1
            event["_index"] = index
            self._events[index] = event
            if callback.has_validation_media:
                step = callback.data.get("global_step")
                if type(step) is int and step >= 0:
                    key = (callback.job_id, str(callback.data.get("worker_id") or ""), step)
                else:
                    # Samples without a training step each occupy one slot.
                    key = (index,)
                self._validation_steps.setdefault(key, deque()).append(index)
                self._validation_steps.move_to_end(key)
                return index, self._prune_validations()

            self._ordinary.append(index)
            if len(self._ordinary) > self.max_events:
                oldest = self._ordinary.popleft()
                del self._events[oldest]
                return index, [oldest]
            return index, []

    def set_validation_history_steps(self, steps: int) -> list[int]:
        """Apply a new retention limit immediately, including when training is idle."""
        with self.lock:
            self.validation_history_steps = steps
            return self._prune_validations()

    def _prune_validations(self) -> list[int]:
        count = len(self._events) - len(self._ordinary)
        expired = []
        while len(self._validation_steps) > 1 and (
            len(self._validation_steps) > self.validation_history_steps or count > MAX_VALIDATION_EVENTS
        ):
            _, indices = self._validation_steps.popitem(last=False)
            expired.extend(indices)
            count -= len(indices)
        if count > MAX_VALIDATION_EVENTS:
            # One exceptionally large step can fill the entire dock by itself.
            remaining = next(iter(self._validation_steps.values()))
            expired.extend(remaining.popleft() for _ in range(count - MAX_VALIDATION_EVENTS))
        if expired:
            for index in expired:
                del self._events[index]
            self.validation_revision += 1
        return expired

    def get_events_since(self, since_index: int) -> List[Dict[str, Any]]:
        """Get all events after a given index."""
        with self.lock:
            return [event for index, event in self._events.items() if index > since_index]

    def get_all_events(self) -> List[Dict[str, Any]]:
        """Get all stored events."""
        with self.lock:
            return list(self._events.values())

    def clear(self):
        """Clear both histories without reusing indices in previously issued media URLs."""
        with self.lock:
            self._events.clear()
            self._ordinary.clear()
            self._validation_steps.clear()
            self.validation_revision += 1

    def get_latest_event(self) -> Optional[Dict[str, Any]]:
        """Get the most recent event."""
        with self.lock:
            return next(reversed(self._events.values()), None)

    def get_event_count(self) -> int:
        """Get the number of stored events."""
        with self.lock:
            return len(self._events)


# Global default store for standalone mode
_default_store: Optional[EventStore] = None
_store_lock = threading.Lock()


def get_default_store() -> EventStore:
    """Get or create the default event store."""
    import os

    global _default_store
    with _store_lock:
        if _default_store is None:
            max_events = int(os.environ.get("SIMPLETUNER_EVENT_BUFFER_SIZE", "1000"))
            from .webui_state import WebUIStateStore

            defaults = WebUIStateStore().load_defaults()
            _default_store = EventStore(max_events=max_events, validation_history_steps=defaults.validation_history_steps)
        return _default_store


class UnifiedEventDispatcher:
    """
    Event dispatcher for unified mode that can bypass HTTP for local events.
    """

    def __init__(self, event_store: EventStore):
        self.event_store = event_store
        self.webhook_url = None
        self.is_local = False

    def configure(self, webhook_url: str):
        """Configure the dispatcher with webhook URL."""
        self.webhook_url = webhook_url

        # Check if webhook is local
        if webhook_url:
            local_patterns = ["localhost:", "127.0.0.1:", "0.0.0.0:"]
            self.is_local = any(pattern in webhook_url for pattern in local_patterns)

    def dispatch_event(self, event: Dict[str, Any]) -> bool:
        """
        Dispatch an event, using direct store if local, HTTP otherwise.

        Args:
            event: Event to dispatch

        Returns:
            Success status
        """
        try:
            if self.is_local:
                # Direct dispatch to event store
                self.event_store.add_event(event)
                logger.debug(f"Direct dispatch of {event.get('message_type', 'unknown')} event")
                return True
            else:
                # Use HTTP webhook
                return self._send_webhook(event)
        except Exception as e:
            logger.error(f"Failed to dispatch event: {e}")
            return False

    def _send_webhook(self, event: Dict[str, Any]) -> bool:
        """Send event via HTTP webhook."""
        if not self.webhook_url:
            return False

        try:
            import requests

            response = requests.post(self.webhook_url, json=event, timeout=5)
            return response.status_code < 400
        except Exception as e:
            logger.error(f"Webhook send failed: {e}")
            return False
