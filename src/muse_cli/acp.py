"""ACP stdio adapter for Rakazo (`muse-cli acp`).

Newline-delimited JSON-RPC 2.0 on stdin/stdout. Rakazo uses this to verify a
Muse login and to run a chat turn. Stdout is only protocol messages: an update
notice, a log line, or a token would break the client or leak the login.

The Muse VM has its own tools. This adapter never emits `tool_call` and never
calls the `mcpServers` URL Rakazo may attach.
"""
import json
import queue
import sys
import threading
import time

from .cli import connect as default_connect, load_config as default_load_config, session_op
from .gateway import AuthError, GatewayError, fetch_access_token, fetch_session_info, load_cookies, wake_vm

PROTOCOL_VERSION = 1
MODEL_ID = "muse-default"
MODEL_NAME = "Muse Personal Agent"
PROMPT_WAIT = 120
NOT_SIGNED_IN = "Muse is not signed in."
VM_UNAVAILABLE = "Muse VM is unavailable."
GATEWAY_FAILED = "Muse gateway request failed."
TIMED_OUT = "Muse did not answer in time."
REQUEST_FAILED = "Muse request failed."


class RpcError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def model_config(current=MODEL_ID):
    return [{
        "id": "model",
        "name": "Model",
        "category": "model",
        "type": "select",
        "currentValue": current,
        "options": [{"value": MODEL_ID, "name": MODEL_NAME}],
    }]


def _usage():
    return {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0}


def _unavailable(err):
    """True when the VM is asleep or restarting, which is not a logged-out login."""
    status = getattr(err, "status", None)
    if status in (502, 503, 504):
        return True
    if status == -1:
        text = str(getattr(err, "payload", "")).lower()
        return "unavailable" in text or "retryable" in text
    return False


def _prompt_text(prompt):
    """Join text blocks the way Rakazo builds them. Image blocks are dropped."""
    if not isinstance(prompt, list):
        return ""
    parts = []
    for block in prompt:
        if not isinstance(block, dict) or block.get("type") != "text":
            continue
        text = block.get("text")
        if isinstance(text, str) and text:
            parts.append(text)
    return "\n\n".join(parts)


def _event_text(ev):
    payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
    text = payload.get("display_text") or payload.get("content") or ""
    return text if isinstance(text, str) else ""


def _is_self_push(ev):
    payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
    target = ev.get("reply_to_message_id") or payload.get("reply_to_message_id")
    mid = payload.get("message_id") or ev.get("message_id")
    return bool(target) and target == mid


def default_wake(cfg):
    """Ask muse.ai to wake a sleeping VM. Raises GatewayError with no token text."""
    cookies = load_cookies(cfg["cookies_file"])
    access = fetch_access_token(cookies)
    vm_id = cfg.get("vm_id")
    if not vm_id:
        vm_id = fetch_session_info(cookies).get("vm_id")
    if not vm_id:
        raise GatewayError(-1, "unavailable")
    status, _body = wake_vm(cookies, access, vm_id)
    if status >= 400:
        raise GatewayError(status, "wake failed")


class AcpServer:
    def __init__(self, connect=None, wake=None, load_config=None, stdin=None, stdout=None,
                 sleep=None, wait=PROMPT_WAIT, poll=1):
        self.connect = connect or default_connect
        self.wake = wake or default_wake
        self.load_config = load_config or default_load_config
        self.stdin = stdin if stdin is not None else sys.stdin
        self.stdout = stdout if stdout is not None else sys.stdout
        self.sleep = sleep or time.sleep
        self.wait = wait
        self.poll = poll
        self.gw = None
        self.cfg = None
        self.sessions = {}
        self._cancelled = set()
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()

    def serve(self):
        # Cancel can arrive while a prompt is polling history, so stdin is read
        # on another thread. Only that notification is handled off the queue.
        incoming = queue.Queue()

        def reader():
            try:
                for line in self.stdin:
                    text = line.strip()
                    if not text:
                        continue
                    try:
                        msg = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(msg, dict):
                        continue
                    if msg.get("id") is None and msg.get("method") == "session/cancel":
                        self._note_cancel(msg.get("params"))
                        continue
                    incoming.put(msg)
            finally:
                incoming.put(None)

        threading.Thread(target=reader, daemon=True).start()
        while True:
            msg = incoming.get()
            if msg is None:
                break
            self._dispatch(msg)

    def _note_cancel(self, params):
        if not isinstance(params, dict):
            params = {}
        sid = params.get("sessionId")
        with self._lock:
            # A missing id cancels whatever prompt is in flight.
            self._cancelled.add(sid if isinstance(sid, str) else "*")

    def _is_cancelled(self, sid):
        with self._lock:
            return sid in self._cancelled or "*" in self._cancelled

    def _dispatch(self, msg):
        method = msg.get("method")
        params = msg.get("params")
        if not isinstance(params, dict):
            params = {}
        msg_id = msg.get("id")
        if msg_id is None:
            return
        try:
            result = self._call(method, params)
        except RpcError as err:
            self._send({"jsonrpc": "2.0", "id": msg_id,
                        "error": {"code": err.code, "message": err.message}})
            return
        except AuthError:
            self._send({"jsonrpc": "2.0", "id": msg_id,
                        "error": {"code": -32000, "message": NOT_SIGNED_IN}})
            return
        except Exception:
            # The exception text can carry a hatch token or a cookie. Never echo it.
            self._send({"jsonrpc": "2.0", "id": msg_id,
                        "error": {"code": -32603, "message": REQUEST_FAILED}})
            return
        self._send({"jsonrpc": "2.0", "id": msg_id, "result": result})

    def _call(self, method, params):
        if method == "initialize":
            return self._initialize()
        if method == "session/new":
            return self._session_new()
        if method in ("session/resume", "session/load"):
            return self._session_resume(params)
        if method == "session/set_config_option":
            return self._set_config(params)
        if method == "session/prompt":
            return self._prompt(params)
        if method in ("session/delete", "session/close"):
            return self._session_end(params, delete=method == "session/delete")
        raise RpcError(-32601, "Method not found")

    def _initialize(self):
        # resume (not loadSession): Rakazo keeps streaming session/update.
        # delete: the Settings probe asks us to drop the throwaway session.
        return {
            "protocolVersion": PROTOCOL_VERSION,
            "agentCapabilities": {
                "promptCapabilities": {"image": False},
                "sessionCapabilities": {"resume": {}, "delete": {}},
            },
        }

    def _session_new(self):
        # mcpServers is intentionally unread. Rakazo's loopback tools stay unused.
        self._ensure_gateway()
        res = self.gw.call_json(
            "session.start",
            body={"method": "/api/session/start",
                  "params": {"origin": "fresh", "lifecycle": "persistent"}})
        sid = res.get("session_id") or res.get("id") if isinstance(res, dict) else None
        if not isinstance(sid, str) or not sid.strip():
            raise RpcError(-32603, "Muse did not open a chat.")
        try:
            self.gw.call_json("session.rename", body={"session_id": sid, "title": "Rakazo"})
        except (GatewayError, TimeoutError):
            pass
        self.sessions[sid] = True
        return {"sessionId": sid, "configOptions": model_config()}

    def _session_resume(self, params):
        sid = params.get("sessionId")
        if not isinstance(sid, str) or not sid.strip():
            raise RpcError(-32602, "unknown session")
        if sid not in self.sessions:
            self._ensure_gateway()
            try:
                listed = self.gw.call_json("sessions.list")
            except AuthError:
                raise RpcError(-32000, NOT_SIGNED_IN)
            except GatewayError as err:
                raise RpcError(-32603, VM_UNAVAILABLE if _unavailable(err) else GATEWAY_FAILED)
            except TimeoutError:
                raise RpcError(-32603, TIMED_OUT)
            rows = listed.get("sessions") if isinstance(listed, dict) else None
            found = any(isinstance(row, dict) and row.get("session_id") == sid for row in rows or [])
            if not found:
                raise RpcError(-32602, "unknown session")
            self.sessions[sid] = True
        return {"configOptions": model_config()}

    def _set_config(self, params):
        sid = params.get("sessionId")
        if not isinstance(sid, str) or sid not in self.sessions:
            raise RpcError(-32602, "unknown session")
        if params.get("configId") != "model" or params.get("value") != MODEL_ID:
            raise RpcError(-32602, "unknown config value")
        return {"configOptions": model_config(MODEL_ID)}

    def _prompt(self, params):
        sid = params.get("sessionId")
        if not isinstance(sid, str) or not sid.strip():
            raise RpcError(-32602, "unknown session")
        if sid not in self.sessions:
            self._session_resume({"sessionId": sid})
        if self._is_cancelled(sid):
            return {"stopReason": "cancelled", "usage": _usage()}
        text = _prompt_text(params.get("prompt"))
        if text:
            self._stream_reply(sid, text)
        if self._is_cancelled(sid):
            return {"stopReason": "cancelled", "usage": _usage()}
        return {"stopReason": "end_turn", "usage": _usage()}

    def _stream_reply(self, sid, text):
        """Send one chat turn and emit assistant text as it shows up in history.

        History is the source of truth (same as `send`): the live stream does
        not carry threaded replies. Tool events in that history are not forwarded.
        """
        self._ensure_gateway()
        node = (self.cfg or {}).get("node_id") or "acp"
        scope = {"session_id": sid}
        try:
            opened = self.gw.call_json("chat.history", body={"limit": 1, **scope})
        except AuthError:
            raise RpcError(-32000, NOT_SIGNED_IN)
        except GatewayError as err:
            raise RpcError(-32603, VM_UNAVAILABLE if _unavailable(err) else GATEWAY_FAILED)
        except TimeoutError:
            raise RpcError(-32603, TIMED_OUT)
        events = opened.get("chat_events") if isinstance(opened, dict) else None
        baseline = max((ev.get("seq") or 0 for ev in events or []), default=0)
        body = {"items": [{"type": "text", "text": text}], "node_id": node, "capabilities": {},
                "session_id": sid}
        try:
            self.gw._open("chat.stream", body=body)
        except AuthError:
            raise RpcError(-32000, NOT_SIGNED_IN)
        except GatewayError as err:
            raise RpcError(-32603, VM_UNAVAILABLE if _unavailable(err) else GATEWAY_FAILED)
        except TimeoutError:
            raise RpcError(-32603, TIMED_OUT)
        emitted = ""
        deadline = time.time() + self.wait
        while time.time() < deadline:
            if self._is_cancelled(sid):
                return
            try:
                page = self.gw.call_json("chat.history", body={"limit": 20, **scope})
            except AuthError:
                raise RpcError(-32000, NOT_SIGNED_IN)
            except (GatewayError, TimeoutError):
                self._keepalive(sid)
                self.sleep(self.poll)
                continue
            partial, done = "", None
            for ev in sorted(page.get("chat_events") or [], key=lambda ev: ev.get("seq") or 0):
                if not isinstance(ev, dict) or ev.get("event_name") != "message.assistant":
                    continue
                if (ev.get("seq") or 0) <= baseline or _is_self_push(ev):
                    continue
                shown = _event_text(ev)
                if not shown:
                    continue
                payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
                if payload.get("status"):
                    done = shown
                else:
                    partial = shown
            current = done if done is not None else partial
            if current and current != emitted:
                delta = current[len(emitted):] if current.startswith(emitted) else current
                if delta:
                    self._chunk(sid, delta)
                emitted = current
            if done is not None:
                return
            # A parsed message resets Rakazo's idle timer while the VM is still writing.
            self._keepalive(sid)
            self.sleep(self.poll)

    def _session_end(self, params, delete):
        sid = params.get("sessionId") if isinstance(params, dict) else None
        if isinstance(sid, str):
            self.sessions.pop(sid, None)
        if delete and self.gw is not None and isinstance(sid, str) and sid:
            try:
                session_op(self.gw, "delete", sid)
            except Exception:
                pass
        return {}

    def _ensure_gateway(self):
        if self.gw is not None:
            return
        cfg = self.load_config()
        self.cfg = cfg
        try:
            self.gw = self.connect(cfg)
            return
        except AuthError:
            raise RpcError(-32000, NOT_SIGNED_IN)
        except GatewayError as err:
            if not _unavailable(err):
                raise RpcError(-32603, GATEWAY_FAILED)
        except TimeoutError:
            raise RpcError(-32603, TIMED_OUT)
        try:
            self.wake(cfg)
        except AuthError:
            raise RpcError(-32000, NOT_SIGNED_IN)
        except Exception:
            raise RpcError(-32603, VM_UNAVAILABLE)
        try:
            self.gw = self.connect(cfg)
        except AuthError:
            raise RpcError(-32000, NOT_SIGNED_IN)
        except Exception:
            raise RpcError(-32603, VM_UNAVAILABLE)

    def _chunk(self, sid, text):
        self._send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": sid,
            "update": {"sessionUpdate": "agent_message_chunk",
                       "content": {"type": "text", "text": text}},
        }})

    def _keepalive(self, sid):
        # Not agent_message_chunk, so it does not change the saved reply.
        self._send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": sid,
            "update": {"sessionUpdate": "session_info_update"},
        }})

    def _send(self, obj):
        line = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        with self._write_lock:
            self.stdout.write(line + "\n")
            self.stdout.flush()


def serve():
    AcpServer().serve()
