"""
Lightweight Pluggable Streaming Transport Layer for the 10Hz Pipeline.

Default backend:
- `InMemoryQueueTransport`: Zero-dependency bounded `queue.Queue` with `block` and
  `drop-oldest` backpressure policies (requires NO external broker/server for tests
  or `--synthetic-demo`).

Optional distributed adapters (lazy-imported only when explicitly requested):
- `ZmqTransport`: ZeroMQ PUSH/PULL socket transport (`pip install pyzmq`).
- `RedisStreamsTransport`: Redis Streams XADD/XREAD transport (`pip install redis`).
"""

from __future__ import annotations

import pickle
import queue
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Protocol, Tuple, runtime_checkable

from src.schemas.sensor_packet import SynchronizedSensorPacket


@runtime_checkable
class PacketTransport(Protocol):
    """Protocol for 10Hz SynchronizedSensorPacket streaming transports."""

    def publish(self, packet: Optional[SynchronizedSensorPacket]) -> bool:
        """Publish a packet (or `None` sentinel for end-of-stream). Returns True if enqueued."""
        ...

    def consume(self, timeout_sec: float = 0.1) -> Tuple[bool, Optional[SynchronizedSensorPacket]]:
        """
        Receive next packet within `timeout_sec`.
        Returns `(received, packet)` where `(True, None)` indicates end-of-stream sentinel
        and `(False, None)` indicates timeout.
        """
        ...

    def stats(self) -> Dict[str, Any]:
        ...

    def close(self) -> None:
        ...


class InMemoryQueueTransport:
    """
    Zero-dependency bounded in-memory transport supporting `block` and `drop-oldest`
    backpressure policies (adapted from colleague's `streaming.py` broker semantics).
    """

    def __init__(self, capacity: int = 64, policy: str = "block") -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        if policy not in ("block", "drop-oldest"):
            raise ValueError(f"policy must be 'block' or 'drop-oldest', got '{policy}'")
        self.capacity = int(capacity)
        self.policy = policy
        self._queue: queue.Queue = queue.Queue(maxsize=self.capacity)
        self._lock = threading.Lock()
        self._published = 0
        self._consumed = 0
        self._dropped = 0
        self._max_depth = 0
        self._closed = False

    def publish(self, packet: Optional[SynchronizedSensorPacket]) -> bool:
        if self._closed:
            return False

        # End-of-stream sentinel always waits briefly to ensure clean consumer termination
        if packet is None:
            while not self._closed:
                try:
                    self._queue.put(None, timeout=0.05)
                    return True
                except queue.Full:
                    if self.policy == "drop-oldest":
                        try:
                            self._queue.get_nowait()
                            with self._lock:
                                self._dropped += 1
                        except queue.Empty:
                            pass
            return False

        while not self._closed:
            try:
                self._queue.put(packet, timeout=0.0 if self.policy == "drop-oldest" else 0.05)
                with self._lock:
                    self._published += 1
                    self._max_depth = max(self._max_depth, self._queue.qsize())
                return True
            except queue.Full:
                if self.policy == "drop-oldest":
                    try:
                        self._queue.get_nowait()
                        with self._lock:
                            self._dropped += 1
                    except queue.Empty:
                        pass
        return False

    def consume(self, timeout_sec: float = 0.1) -> Tuple[bool, Optional[SynchronizedSensorPacket]]:
        try:
            item = self._queue.get(timeout=timeout_sec)
        except queue.Empty:
            return False, None
        if item is not None:
            with self._lock:
                self._consumed += 1
        return True, item

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "backend": "in_memory",
                "capacity": self.capacity,
                "policy": self.policy,
                "published": self._published,
                "consumed": self._consumed,
                "dropped": self._dropped,
                "max_queue_depth": self._max_depth,
            }

    def close(self) -> None:
        self._closed = True


class ZmqTransport:
    """
    Optional ZeroMQ PUSH/PULL transport for cross-process 10Hz streaming.
    Requires `pyzmq` only when instantiated.
    """

    def __init__(self, endpoint: str = "tcp://127.0.0.1:5557", role: str = "both", hwm: int = 64) -> None:
        try:
            import zmq  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "ZmqTransport requires pyzmq. Install with `pip install pyzmq` or use backend='in_memory'."
            ) from exc

        self._zmq = zmq
        self.endpoint = endpoint
        self.role = role
        self._ctx = zmq.Context.instance()
        self._pub_sock = None
        self._sub_sock = None
        self._published = 0
        self._consumed = 0

        if role in ("producer", "both"):
            self._pub_sock = self._ctx.socket(zmq.PUSH)
            self._pub_sock.setsockopt(zmq.SNDHWM, hwm)
            self._pub_sock.bind(endpoint)
        if role in ("consumer", "both"):
            self._sub_sock = self._ctx.socket(zmq.PULL)
            self._sub_sock.setsockopt(zmq.RCVHWM, hwm)
            self._sub_sock.connect(endpoint)

    def publish(self, packet: Optional[SynchronizedSensorPacket]) -> bool:
        if self._pub_sock is None:
            raise RuntimeError("ZmqTransport not initialized with producer role.")
        self._pub_sock.send(pickle.dumps(packet))
        if packet is not None:
            self._published += 1
        return True

    def consume(self, timeout_sec: float = 0.1) -> Tuple[bool, Optional[SynchronizedSensorPacket]]:
        if self._sub_sock is None:
            raise RuntimeError("ZmqTransport not initialized with consumer role.")
        if self._sub_sock.poll(timeout=int(timeout_sec * 1000)) == 0:
            return False, None
        raw = self._sub_sock.recv()
        packet = pickle.loads(raw)
        if packet is not None:
            self._consumed += 1
        return True, packet

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "zmq",
            "endpoint": self.endpoint,
            "published": self._published,
            "consumed": self._consumed,
        }

    def close(self) -> None:
        if self._pub_sock is not None:
            self._pub_sock.close(linger=0)
        if self._sub_sock is not None:
            self._sub_sock.close(linger=0)


class RedisStreamsTransport:
    """
    Optional Redis Streams (`XADD`/`XREAD`) transport for distributed 10Hz ingestion.
    Requires `redis` package and a running Redis server only when instantiated.
    """

    def __init__(
        self,
        stream_key: str = "mmaud:packets:10hz",
        host: str = "127.0.0.1",
        port: int = 6379,
        maxlen: int = 256,
    ) -> None:
        try:
            import redis  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "RedisStreamsTransport requires redis-py. Install with `pip install redis` "
                "or use backend='in_memory'."
            ) from exc

        self.stream_key = stream_key
        self.maxlen = int(maxlen)
        self._client = redis.Redis(host=host, port=port)
        self._last_id = "0-0"
        self._published = 0
        self._consumed = 0

    def publish(self, packet: Optional[SynchronizedSensorPacket]) -> bool:
        payload = pickle.dumps(packet)
        self._client.xadd(self.stream_key, {"data": payload}, maxlen=self.maxlen, approximate=True)
        if packet is not None:
            self._published += 1
        return True

    def consume(self, timeout_sec: float = 0.1) -> Tuple[bool, Optional[SynchronizedSensorPacket]]:
        block_ms = max(1, int(timeout_sec * 1000))
        res = self._client.xread({self.stream_key: self._last_id}, count=1, block=block_ms)
        if not res:
            return False, None
        _, entries = res[0]
        entry_id, fields = entries[0]
        self._last_id = entry_id.decode() if isinstance(entry_id, bytes) else str(entry_id)
        packet = pickle.loads(fields[b"data"])
        if packet is not None:
            self._consumed += 1
        return True, packet

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "redis",
            "stream_key": self.stream_key,
            "published": self._published,
            "consumed": self._consumed,
        }

    def close(self) -> None:
        self._client.close()


def create_transport(backend: str = "in_memory", **kwargs: Any) -> PacketTransport:
    """Factory creating a PacketTransport backend ('in_memory', 'zmq', or 'redis')."""
    name = backend.strip().lower()
    if name == "in_memory":
        return InMemoryQueueTransport(**kwargs)
    if name == "zmq":
        return ZmqTransport(**kwargs)
    if name == "redis":
        return RedisStreamsTransport(**kwargs)
    raise ValueError(f"Unsupported transport backend '{backend}'. Expected in_memory | zmq | redis.")


def stream_packets_through_transport(
    packets: Iterable[SynchronizedSensorPacket],
    consumer_fn: Any,
    transport: Optional[PacketTransport] = None,
    paced: bool = False,
    speed: float = 1.0,
) -> Tuple[List[Any], Dict[str, Any]]:
    """
    Replay 10Hz packets through a producer/consumer transport pipeline.
    Returns `(consumer_outputs, stream_stats)`.
    """
    bus = transport or InMemoryQueueTransport(capacity=64, policy="block")
    outputs: List[Any] = []
    errors: List[BaseException] = []
    stop = threading.Event()
    t_wall_start = time.monotonic()

    def _produce() -> None:
        origin_ts: Optional[float] = None
        try:
            for pkt in packets:
                if stop.is_set():
                    break
                if origin_ts is None:
                    origin_ts = pkt.master_timestamp
                if paced and speed > 0:
                    deadline = t_wall_start + (pkt.master_timestamp - origin_ts) / speed
                    wait_s = deadline - time.monotonic()
                    if wait_s > 0:
                        stop.wait(wait_s)
                bus.publish(pkt)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
            stop.set()
        finally:
            bus.publish(None)

    def _consume() -> None:
        try:
            while not stop.is_set():
                ok, pkt = bus.consume(timeout_sec=0.05)
                if not ok:
                    continue
                if pkt is None:
                    break
                outputs.append(consumer_fn(pkt))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
            stop.set()

    prod_thread = threading.Thread(target=_produce, name="mmaud-producer", daemon=True)
    cons_thread = threading.Thread(target=_consume, name="mmaud-consumer", daemon=True)
    cons_thread.start()
    prod_thread.start()
    prod_thread.join()
    cons_thread.join()

    if errors:
        raise RuntimeError(f"Streaming pipeline error: {errors[0]!r}") from errors[0]

    stats = bus.stats()
    stats["wall_seconds"] = round(time.monotonic() - t_wall_start, 4)
    stats["paced"] = paced
    return outputs, stats
