"""Offline tests for `muse-cli acp` and `auth logout`. No network."""
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from muse_cli import acp, cli
from muse_cli.gateway import AuthError, GatewayError

SECRET = "super-secret-bearer"
TOKEN = "hatch-token-value"
COOKIE = "hatch_sess=secret-cookie"


def cfg():
    return {"cookies_file": "cookies.txt", "node_id": "node-1", "vm_id": "vm-1"}


def req(method, msg_id, params=None):
    msg = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params is not None:
        msg["params"] = params
    return msg


def note(method, params):
    return {"jsonrpc": "2.0", "method": method, "params": params}


class Gateway:
    def __init__(self):
        self.history_n = 0
        self.opened = []
        self.deleted = []
        self.live = {"ses-1", "ses-keep"}

    def call_json(self, method, path_params=None, body=None, query=None, timeout=None):
        if method == "session.start":
            return {"session_id": "ses-1"}
        if method == "session.rename":
            return {}
        if method == "sessions.list":
            return {"sessions": [{"session_id": sid} for sid in sorted(self.live)]}
        if method == "chat.history":
            self.history_n += 1
            base = {"seq": 1, "event_name": "message.user",
                    "payload": {"display_text": "old", "status": "completed", "role": "user"}}
            partial = {"seq": 2, "event_name": "message.assistant",
                       "payload": {"display_text": "Hel", "message_id": "m2", "role": "assistant"}}
            # A VM tool event must not become an ACP tool_call.
            tool = {"seq": 3, "event_name": "tool.bash",
                    "payload": {"display_text": "ran bash", "status": "completed", "name": "bash"}}
            full = {"seq": 2, "event_name": "message.assistant",
                    "payload": {"display_text": "Hello", "message_id": "m2",
                                "role": "assistant", "status": "completed"}}
            if self.history_n == 1:
                return {"chat_events": [base]}
            if self.history_n == 2:
                return {"chat_events": [base, partial, tool]}
            return {"chat_events": [base, full, tool]}
        if method == "session.delete":
            self.deleted.append(body)
            if isinstance(body, dict):
                self.live.discard(body.get("session_id"))
            return {"ok": True}
        return {}

    def _open(self, method, path_params=None, body=None, query=None, route=None):
        self.opened.append((method, body))
        return 1


class AcpTest(unittest.TestCase):
    def run_acp(self, messages, connect=None, wake=None, gateway=None):
        gw = gateway or Gateway()
        stdin = io.StringIO("".join(json.dumps(msg) + "\n" for msg in messages) + "\n")
        stdout = io.StringIO()
        stderr = io.StringIO()
        server = acp.AcpServer(
            connect=connect or (lambda _cfg: gw),
            wake=wake or (lambda _cfg: None),
            load_config=cfg,
            stdin=stdin,
            stdout=stdout,
            sleep=lambda _seconds: None,
            wait=2,
            poll=0,
        )
        with patch("sys.stderr", stderr):
            server.serve()
        raw = stdout.getvalue()
        lines = [json.loads(line) for line in raw.splitlines() if line.strip()]
        return lines, raw, stderr.getvalue(), gw

    def assert_clean(self, text):
        for banned in (COOKIE, TOKEN, SECRET, "wss://", "auth_token", "cookies.txt",
                       "tokens.json", "A new release", "hatch_sess"):
            self.assertNotIn(banned, text)

    def test_initialize(self):
        lines, raw, err, _gw = self.run_acp([req("initialize", 1, {
            "protocolVersion": 1,
            "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False},
                                   "terminal": False},
        })])
        self.assertEqual(err, "")
        self.assertEqual(len(lines), 1)
        result = lines[0]["result"]
        self.assertEqual(lines[0]["id"], 1)
        self.assertIs(result["protocolVersion"], 1)
        self.assertNotIsInstance(result["protocolVersion"], str)
        caps = result["agentCapabilities"]
        self.assertFalse(caps["promptCapabilities"]["image"])
        self.assertIn("resume", caps["sessionCapabilities"])
        self.assertIn("delete", caps["sessionCapabilities"])
        self.assertNotIn("loadSession", caps)
        self.assert_clean(raw)

    def test_session_new_returns_the_muse_model(self):
        mcp = [{"type": "http", "name": "rakazo", "url": "http://127.0.0.1:9/mcp",
                "headers": [{"name": "Authorization", "value": "Bearer " + SECRET}]}]
        lines, raw, err, gw = self.run_acp([
            req("initialize", 1, {"protocolVersion": 1}),
            req("session/new", 2, {"cwd": "/tmp/probe", "mcpServers": mcp}),
        ])
        self.assertEqual(err, "")
        created = lines[1]["result"]
        self.assertEqual(created["sessionId"], "ses-1")
        option = created["configOptions"][0]
        self.assertEqual(option["id"], "model")
        self.assertEqual(option["currentValue"], "muse-default")
        self.assertEqual(option["options"], [{"value": "muse-default", "name": "Muse Personal Agent"}])
        self.assertNotIn("models", created)
        self.assert_clean(raw)
        self.assertEqual(gw.opened, [])

    def test_session_new_auth_error_is_32000_and_does_not_leak(self):
        wakes = []

        def connect(_cfg):
            raise AuthError("expired " + COOKIE + " " + TOKEN + " wss://hatch.example/v1/noise?auth_token=" + TOKEN)

        lines, raw, err, _gw = self.run_acp(
            [req("session/new", 7, {"mcpServers": []})],
            connect=connect,
            wake=lambda _cfg: wakes.append(True),
        )
        self.assertEqual(lines[0]["error"]["code"], -32000)
        self.assertEqual(lines[0]["error"]["message"], acp.NOT_SIGNED_IN)
        self.assertEqual(wakes, [])
        self.assert_clean(raw)
        self.assert_clean(err)

    def test_sleeping_vm_is_woken_then_session_starts(self):
        gw = Gateway()
        calls = {"n": 0}
        wakes = []

        def connect(_cfg):
            calls["n"] += 1
            if calls["n"] == 1:
                raise GatewayError(-1, {"status": "unavailable",
                                        "vm_resolution_issue": {"kind": "retryable"}})
            return gw

        lines, raw, err, _gw = self.run_acp(
            [req("session/new", 2, {"cwd": "/tmp", "mcpServers": []})],
            connect=connect,
            wake=lambda _cfg: wakes.append(True),
            gateway=gw,
        )
        self.assertEqual(wakes, [True])
        self.assertEqual(calls["n"], 2)
        self.assertEqual(lines[0]["result"]["sessionId"], "ses-1")
        self.assert_clean(raw + err)

    def test_vm_still_down_after_wake_is_not_an_auth_error(self):
        def connect(_cfg):
            raise GatewayError(502, "asleep " + TOKEN)

        lines, raw, err, _gw = self.run_acp(
            [req("session/new", 3, {})],
            connect=connect,
            wake=lambda _cfg: None,
        )
        self.assertEqual(lines[0]["error"]["code"], -32603)
        self.assertEqual(lines[0]["error"]["message"], acp.VM_UNAVAILABLE)
        self.assertNotEqual(lines[0]["error"]["code"], -32000)
        self.assert_clean(raw + err)

    def test_session_load_known_and_missing(self):
        lines, raw, _err, _gw = self.run_acp([
            req("session/load", 1, {"sessionId": "ses-keep", "cwd": "/tmp", "mcpServers": []}),
            req("session/resume", 5, {"sessionId": "ses-1", "cwd": "/tmp", "mcpServers": []}),
            req("session/load", 2, {"sessionId": "missing"}),
            req("session/resume", 3, {"sessionId": ""}),
            req("session/load", 4, {"sessionId": 12}),
        ])
        for msg in lines[:2]:
            self.assertEqual(msg["result"]["configOptions"][0]["currentValue"], "muse-default")
            self.assertEqual(msg["result"]["configOptions"][0]["options"][0]["name"], "Muse Personal Agent")
            self.assertNotIn("sessionId", msg["result"])
        for msg in lines[2:]:
            self.assertEqual(msg["error"]["code"], -32602)
            self.assertIn("unknown session", msg["error"]["message"])
        self.assert_clean(raw)

    def test_prompt_streams_chunks_then_ends_the_turn(self):
        mcp = [{"url": "http://127.0.0.1/mcp", "headers": [{"value": SECRET}]}]
        lines, raw, err, gw = self.run_acp([
            req("session/new", 1, {"mcpServers": mcp}),
            req("session/prompt", 2, {
                "sessionId": "ses-1",
                "mcpServers": mcp,
                "prompt": [
                    {"type": "text", "text": "Hi"},
                    {"type": "image", "mimeType": "image/png", "data": SECRET},
                    {"type": "text", "text": "there"},
                ],
            }),
        ])
        self.assertEqual(err, "")
        chunks = [msg["params"]["update"]["content"]["text"]
                  for msg in lines
                  if msg.get("method") == "session/update"
                  and msg["params"]["update"].get("sessionUpdate") == "agent_message_chunk"]
        self.assertEqual(chunks, ["Hel", "lo"])
        for msg in lines:
            if msg.get("method") == "session/update":
                self.assertNotIn(msg["params"]["update"]["sessionUpdate"],
                                 ("tool_call", "tool_call_update"))
                self.assertNotIn("id", msg)
        result = next(msg for msg in lines if msg.get("id") == 2)["result"]
        self.assertEqual(result["stopReason"], "end_turn")
        self.assertEqual(result["usage"], {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0})
        # The prompt result comes after the chunks.
        ids = [i for i, msg in enumerate(lines) if msg.get("id") == 2]
        chunk_at = [i for i, msg in enumerate(lines)
                    if msg.get("method") == "session/update"
                    and msg["params"]["update"].get("sessionUpdate") == "agent_message_chunk"]
        self.assertLess(max(chunk_at), ids[0])
        self.assertEqual(gw.opened[0][0], "chat.stream")
        self.assertEqual(gw.opened[0][1]["items"][0]["text"], "Hi\n\nthere")
        self.assertEqual(gw.opened[0][1]["session_id"], "ses-1")
        self.assertNotIn("bash", raw)
        self.assert_clean(raw)

    def test_cancel_during_prompt_returns_cancelled(self):
        gw = Gateway()
        server_box = {}

        def call_json(method, path_params=None, body=None, query=None, timeout=None):
            result = Gateway.call_json(gw, method, path_params, body, query, timeout)
            if method == "chat.history" and gw.history_n == 2:
                server_box["server"]._note_cancel({"sessionId": "ses-1"})
            return result

        gw.call_json = call_json
        stdin = io.StringIO("".join(json.dumps(msg) + "\n" for msg in [
            req("session/new", 1, {}),
            req("session/prompt", 2, {"sessionId": "ses-1", "prompt": [{"type": "text", "text": "Hi"}]}),
        ]))
        stdout = io.StringIO()
        server = acp.AcpServer(connect=lambda _cfg: gw, wake=lambda _cfg: None, load_config=cfg,
                               stdin=stdin, stdout=stdout, sleep=lambda _s: None, wait=2, poll=0)
        server_box["server"] = server
        server.serve()
        lines = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
        result = next(msg for msg in lines if msg.get("id") == 2)["result"]
        self.assertEqual(result["stopReason"], "cancelled")
        self.assertNotIn("lo", stdout.getvalue())

    def test_delete_removes_the_muse_session(self):
        lines, _raw, _err, gw = self.run_acp([
            req("session/new", 1, {}),
            req("session/delete", 2, {"sessionId": "ses-1"}),
            req("session/load", 3, {"sessionId": "ses-1"}),
        ])
        self.assertEqual(lines[1]["result"], {})
        self.assertEqual(gw.deleted, [{"method": "/api/session/delete", "session_id": "ses-1"}])
        self.assertEqual(lines[2]["error"]["code"], -32602)

    def test_unknown_method(self):
        lines, _raw, _err, _gw = self.run_acp([req("nope", 9, {})])
        self.assertEqual(lines[0]["error"], {"code": -32601, "message": "Method not found"})

    def test_crlf_and_blank_lines(self):
        stdin = io.StringIO('\n{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\r\n\n')
        stdout = io.StringIO()
        acp.AcpServer(connect=lambda _cfg: Gateway(), load_config=cfg, stdin=stdin, stdout=stdout,
                      sleep=lambda _s: None).serve()
        line = stdout.getvalue().strip()
        self.assertNotIn("\n", line)
        self.assertEqual(json.loads(line)["result"]["protocolVersion"], 1)

    def test_acp_command_skips_the_update_check(self):
        previous = os.environ.get("MUSE_NO_UPDATE_CHECK")
        stdin = io.StringIO(json.dumps(req("initialize", 1, {"protocolVersion": 1})) + "\n")
        stdout = io.StringIO()
        stderr = io.StringIO()
        try:
            with patch("sys.stdin", stdin), patch("sys.stdout", stdout), patch("sys.stderr", stderr), \
                    patch("muse_cli.cli.start_update_check") as check:
                cli.main(["acp"])
            check.assert_not_called()
        finally:
            if previous is None:
                os.environ.pop("MUSE_NO_UPDATE_CHECK", None)
            else:
                os.environ["MUSE_NO_UPDATE_CHECK"] = previous
        self.assertEqual(stderr.getvalue(), "")
        msg = json.loads(stdout.getvalue())
        self.assertEqual(msg["result"]["protocolVersion"], 1)
        self.assertNotIn("release", stdout.getvalue().lower())
        self.assert_clean(stdout.getvalue())


class LogoutTest(unittest.TestCase):
    def test_logout_removes_login_files_and_keeps_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            cookies = os.path.join(tmp, "cookies.txt")
            tokens = os.path.join(tmp, "tokens.json")
            config = os.path.join(tmp, "config.json")
            for path, text in ((cookies, COOKIE + "\n"), (cookies + ".bak", "old\n"),
                               (tokens, '{"access_token": "%s"}\n' % TOKEN),
                               (config, '{"node_id": "abc"}\n')):
                with open(path, "w") as fh:
                    fh.write(text)
            stdout = io.StringIO()
            with patch.object(cli, "COOKIES_FILE", cookies), \
                    patch.object(cli, "TOKENS_FILE", tokens), \
                    patch("sys.stdout", stdout):
                cli.cmd_auth_logout(None)
            self.assertFalse(os.path.exists(cookies))
            self.assertFalse(os.path.exists(cookies + ".bak"))
            self.assertFalse(os.path.exists(tokens))
            with open(config) as fh:
                self.assertEqual(fh.read(), '{"node_id": "abc"}\n')
            self.assertEqual(json.loads(stdout.getvalue()), {"logged_out": True})
            self.assertNotIn("secret-cookie", stdout.getvalue())
            self.assertNotIn(TOKEN, stdout.getvalue())

    def test_logout_succeeds_when_files_are_already_gone(self):
        with tempfile.TemporaryDirectory() as tmp:
            cookies = os.path.join(tmp, "cookies.txt")
            stdout = io.StringIO()
            with patch.object(cli, "COOKIES_FILE", cookies), \
                    patch.object(cli, "TOKENS_FILE", os.path.join(tmp, "tokens.json")), \
                    patch("sys.stdout", stdout):
                cli.cmd_auth_logout(None)
            self.assertEqual(json.loads(stdout.getvalue()), {"logged_out": True})

    def test_logout_reports_a_removal_failure_without_a_success_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            cookies = os.path.join(tmp, "cookies.txt")
            os.mkdir(cookies)
            tokens = os.path.join(tmp, "tokens.json")
            with open(tokens, "w") as fh:
                fh.write("{}\n")
            stdout = io.StringIO()
            stderr = io.StringIO()
            with patch.object(cli, "COOKIES_FILE", cookies), \
                    patch.object(cli, "TOKENS_FILE", tokens), \
                    patch("sys.stdout", stdout), patch("sys.stderr", stderr):
                with self.assertRaises(SystemExit) as raised:
                    cli.cmd_auth_logout(None)
            self.assertEqual(raised.exception.code, 2)
            self.assertEqual(stdout.getvalue(), "")
            self.assertTrue(os.path.exists(tokens))
            self.assertIn("auth error:", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
