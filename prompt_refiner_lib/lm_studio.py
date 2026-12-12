"""Connect to LM Studio's native API over IPv4 loopback."""

import http.client
import json
import socket
import threading
from contextlib import closing, contextmanager, suppress


DEFAULT_PORT = 1234


class LMStudioError(Exception):
    """Report a local API connection, request, or response error."""


def _error_message(data, fallback):
    """Extract a short, single-line error message from an API response."""
    error = data.get("error") if isinstance(data, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    return " ".join(message.split())[:300] if isinstance(message, str) and message.strip() else fallback


class LMStudioRequest:
    """Own a single HTTP request and allow another thread to interrupt it."""

    def __init__(self, port, token):
        """Validate the loopback port and prepare a per-request cancellation flag."""
        if not isinstance(port, (int, float)) or not 1 <= port <= 65535 or port != int(port):
            raise LMStudioError("Enter a valid LM Studio server port (1–65535).")
        self.port = int(port)
        self.token = (token or "").strip()
        self._socket = None
        self._cancelled = threading.Event()

    def cancel(self):
        """Interrupt a pending response, including a stalled model load or prefill."""
        self._cancelled.set()
        sock = self._socket
        if sock is not None:
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

    @contextmanager
    def _open(self, path, payload=None, *, streaming=False, timeout=10):
        """Open an API response with bounded network waits and close it on exit."""
        headers = {"Accept": "text/event-stream" if streaming else "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode("utf-8")
        try:
            with closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)) as connection:
                connection.connect()
                self._socket = connection.sock
                if self._cancelled.is_set():
                    raise LMStudioError("LM Studio request cancelled.")
                self._socket.settimeout(timeout)
                connection.request("POST" if payload is not None else "GET", path, body=body, headers=headers)
                with connection.getresponse() as response:
                    if response.status in (401, 403):
                        raise LMStudioError("LM Studio denied access. Check the API token and its permissions.")
                    if response.status != 200:
                        fallback = f"HTTP {response.status}."
                        try:
                            message = _error_message(json.loads(response.read(8192)), fallback)
                        except ValueError:
                            message = fallback
                        raise LMStudioError(f"LM Studio: {message}")
                    yield response
        except ConnectionRefusedError as exc:
            raise LMStudioError(
                f"Cannot connect to LM Studio on 127.0.0.1:{self.port}. Start the server in LM Studio's Developer tab."
            ) from exc
        except TimeoutError as exc:
            raise LMStudioError("LM Studio did not respond in time. Check its server status.") from exc
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise LMStudioError("Could not read the LM Studio API response. Check the server and port.") from exc
        finally:
            self._socket = None

    def _chat_models(self):
        """Read the library entries and their currently loaded chat instances."""
        with self._open("/api/v1/models") as response:
            data = json.load(response)
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, list):
            raise LMStudioError("Unexpected model list. Check that the server is LM Studio 0.4.0 or later.")
        return [model for model in models if isinstance(model, dict) and model.get("type") == "llm"]

    def list_models(self):
        """List library keys that can be used again after an instance is unloaded."""
        return list(dict.fromkeys(
            model["key"] for model in self._chat_models()
            if isinstance(model.get("key"), str) and model["key"]
        ))

    def find_loaded_instance(self, selected):
        """Resolve a selected library key or an exact loaded instance identifier."""
        matching_instance = None
        for model in self._chat_models():
            instances = model.get("loaded_instances")
            if not isinstance(instances, list):
                continue
            for instance in instances:
                identifier = instance.get("id") if isinstance(instance, dict) else None
                if not isinstance(identifier, str) or not identifier:
                    continue
                if identifier == selected:
                    return identifier
                if model.get("key") == selected and matching_instance is None:
                    matching_instance = identifier
        return matching_instance

    def load_model(self, selected):
        """Load a chat model explicitly and return the identifier for later cleanup."""
        with self._open("/api/v1/models/load", {"model": selected}, timeout=120) as response:
            data = json.load(response)
        instance = data.get("instance_id") if isinstance(data, dict) else None
        if not isinstance(instance, str) or not instance:
            raise LMStudioError("LM Studio did not return the loaded model identifier.")
        return instance

    def unload_model(self, instance):
        """Ask LM Studio to release one exact model instance and await confirmation."""
        with self._open("/api/v1/models/unload", {"instance_id": instance}, timeout=30) as response:
            data = json.load(response)
        if not isinstance(data, dict) or data.get("instance_id") != instance:
            raise LMStudioError("LM Studio did not confirm that the model was unloaded.")

    def stream_chat(self, payload):
        """Yield native chat events and require an explicit end of the stream."""
        with self._open("/api/v1/chat", payload, streaming=True, timeout=120) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise LMStudioError("LM Studio did not return a chat stream. Check the server version and port.")
            data = []
            for line in response:
                line = line.rstrip(b"\r\n")
                if line.startswith(b"data:"):
                    data.append(line[5:].removeprefix(b" "))
                elif not line and data:
                    event = json.loads(b"\n".join(data))
                    data.clear()
                    if not isinstance(event, dict) or not isinstance(event.get("type"), str):
                        raise LMStudioError("LM Studio sent an invalid chat event.")
                    if event.get("type") == "error":
                        raise LMStudioError(_error_message(event, "LM Studio could not generate a response."))
                    yield event
                    if event.get("type") == "chat.end":
                        return
        raise LMStudioError("LM Studio closed the connection before finishing the response.")
