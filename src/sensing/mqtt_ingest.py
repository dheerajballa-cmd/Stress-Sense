"""
MQTT ingestion adapter

Provides MQTTSubscriber which connects to an MQTT broker, subscribes to a topic,
and buffers JSON messages. The subscriber exposes `batch_generator(batch_size)`
which yields lists of parsed messages (dict) for downstream feature extraction
and model training.

This module uses paho-mqtt. If not installed, import error will explain how to add it.
"""

import json
import queue
import threading
import time
from typing import Iterator, List, Dict, Optional

try:
    import paho.mqtt.client as mqtt
except Exception as e:
    mqtt = None


class MQTTSubscriber:
    def __init__(self, broker_host: str = "localhost", broker_port: int = 1883, topic: str = "sensors/#", keepalive: int = 60):
        if mqtt is None:
            raise ImportError("paho-mqtt is required for MQTT ingestion. Install with `pip install paho-mqtt`.")

        self.broker_host = broker_host
        self.broker_port = broker_port
        self.topic = topic
        self.keepalive = keepalive

        # Thread-safe queue for incoming messages
        self._queue: queue.Queue = queue.Queue()
        self._client = mqtt.Client()
        self._client.on_connect = self._on_connect
        self._client.on_message = self._on_message
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def _on_connect(self, client, userdata, flags, rc):
        # Subscribe to topic(s)
        client.subscribe(self.topic)

    def _on_message(self, client, userdata, msg):
        try:
            payload = msg.payload.decode('utf-8')
            data = json.loads(payload)
        except Exception:
            # Ignore malformed messages
            return
        self._queue.put(data)

    def start(self):
        if self._running:
            return
        self._running = True
        self._client.connect(self.broker_host, self.broker_port, keepalive=self.keepalive)
        # Run network loop in background thread
        self._thread = threading.Thread(target=self._client.loop_forever, daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0):
        if not self._running:
            return
        self._running = False
        try:
            self._client.disconnect()
        except Exception:
            pass
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def get_nowait(self) -> Optional[Dict]:
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def batch_generator(self, batch_size: int = 32, timeout: float = 1.0) -> Iterator[List[Dict]]:
        """Yield batches of messages as lists of dicts.

        batch_size: target number of messages per batch
        timeout: how long (seconds) to wait for messages to form a batch before yielding
        """
        buffer: List[Dict] = []
        while True:
            try:
                item = self._queue.get(timeout=timeout)
                buffer.append(item)
            except queue.Empty:
                # If buffer is non-empty, yield whatever we have
                if buffer:
                    yield buffer
                    buffer = []
                continue

            if len(buffer) >= batch_size:
                yield buffer
                buffer = []

    def drain(self) -> List[Dict]:
        items = []
        while True:
            try:
                items.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return items


if __name__ == "__main__":
    # Simple demo when run directly
    sub = MQTTSubscriber(broker_host="test.mosquitto.org", topic="test/stress_sense/#")
    sub.start()
    try:
        for batch in sub.batch_generator(batch_size=10, timeout=2.0):
            print(f"Received batch of {len(batch)} messages")
    except KeyboardInterrupt:
        sub.stop()
