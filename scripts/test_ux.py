#!/usr/bin/env python3
"""UX & v0.2.0 CLI / Web UI verification suite for xullm."""

import argparse
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_xullm


def run_cmd(args, env=None, input_text=None):
    return subprocess.run(
        [str(a) for a in args],
        env=env,
        input=input_text,
        text=True,
        capture_output=True,
    )


def strip_volatile(text):
    return "\n".join(
        ln for ln in text.splitlines()
        if not ln.startswith(("load_ms:", "prefill_ns:", "decode_total_ns:"))
    )


def check_help(exe):
    for cmd in ("run", "chat"):
        a = run_cmd([exe, "help", cmd])
        b = run_cmd([exe, cmd, "--help"])
        c = run_cmd([exe, cmd, "-h"])
        assert a.returncode == 0 and b.returncode == 0 and c.returncode == 0, (cmd, a.stderr, b.stderr, c.stderr)
        assert f"xullm {cmd}" in a.stdout and a.stdout == b.stdout == c.stdout, (cmd, a.stdout, b.stdout, c.stdout)
    main_h = run_cmd([exe, "help"])
    assert main_h.returncode == 0 and "Quick Start:" in main_h.stdout and "xullm run" in main_h.stdout
    print("help run/chat & Quick Start verified")


def check_typos_and_strict_flags(exe, model_path):
    r_cmd = run_cmd([exe, "serv"])
    assert r_cmd.returncode == 1 and "unknown command" in r_cmd.stderr and "serve" in r_cmd.stderr, r_cmd

    r_flag = run_cmd([exe, "serve", str(model_path), "--prot", "8080"])
    assert r_flag.returncode == 1 and "unknown option" in r_flag.stderr and "--port" in r_flag.stderr, r_flag

    r_miss = run_cmd([exe, "serve", str(model_path), "--port"])
    assert r_miss.returncode == 1 and "missing value" in r_miss.stderr, r_miss

    r_bad_model = run_cmd([exe, "run", "definitely-missing-model-xyz"])
    assert r_bad_model.returncode == 1 and "model not found" in r_bad_model.stderr and "models list" in r_bad_model.stderr, r_bad_model
    print("typo suggestions, strict flags, missing value, and model-not-found guidance verified")


def check_float_vs_milli_parity(exe, model_path):
    out_f = run_cmd([
        exe, "generate", str(model_path), "ids:1,7,42",
        "-n", "4", "-t", "0.8", "--top-p", "0.75", "--min-p", "0.15",
        "--repeat-penalty", "1.25", "--seed", "77", "--ignore-eos", "--cpu",
    ])
    out_m = run_cmd([
        exe, "generate", str(model_path), "ids:1,7,42",
        "-n", "4", "-t", "800", "--top-p", "750", "--min-p", "150",
        "--repeat-penalty", "1250", "--seed", "77", "--ignore-eos", "--cpu",
    ])
    assert out_f.returncode == 0 and out_m.returncode == 0, (out_f.stderr, out_m.stderr)
    assert strip_volatile(out_f.stdout) == strip_volatile(out_m.stdout), (out_f.stdout, out_m.stdout)
    print("float vs legacy milli-int sampling parity verified")


def check_run_and_chat(exe, models_dir, expected_toks):
    r_run = run_cmd([
        exe, "run", "mini_ux", "ids:1,7,42",
        "--models-dir", str(models_dir), "--cpu", "--greedy", "-n", "4", "-q",
    ])
    assert r_run.returncode == 0, (r_run.stdout, r_run.stderr)
    assert "token:" not in r_run.stdout, r_run.stdout
    expected_text = "".join(f"tok_{t}" for t in expected_toks)
    assert r_run.stdout.strip() == expected_text, (r_run.stdout, expected_text)

    script = "\n".join([
        "/help",
        "tok_1tok_7",
        "tok_42",
        "/stats",
        "/reset",
        "tok_1",
        "/quit",
        "",
    ])
    r_chat = run_cmd([
        exe, "chat", "mini_ux",
        "--models-dir", str(models_dir), "--cpu", "--greedy", "--raw", "-n", "2",
    ], input_text=script)
    assert r_chat.returncode == 0, (r_chat.stdout, r_chat.stderr)
    assert "Slash commands:" in r_chat.stderr, r_chat.stderr
    assert "turns:2" in r_chat.stderr and "conversation cleared." in r_chat.stderr, r_chat.stderr
    assert r_chat.stdout.strip(), r_chat.stdout
    print("run (cached name, clean stream) & piped multi-turn chat REPL verified")


def check_json_and_pull(exe, models_dir, model_path):
    r_insp = run_cmd([exe, "inspect", str(model_path), "--json"])
    assert r_insp.returncode == 0, r_insp.stderr
    ij = json.loads(r_insp.stdout)
    assert ij["vocab_size"] == test_xullm.CFG["vocab_size"] and "quant" in ij and "kv_bytes_per_tok_f16" in ij, ij

    r_list = run_cmd([exe, "models", "list", "--models-dir", str(models_dir), "--json"])
    assert r_list.returncode == 0, r_list.stderr
    lj = json.loads(r_list.stdout)
    assert lj["count"] == 1 and lj["models"][0]["name"] == "mini_ux.gguf", lj

    payload = b"GGUF_PULL_DEMO_BYTES"

    class PullHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/auto_demo.gguf"):
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, fmt, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), PullHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/auto_demo.gguf?download=1"
        r_pull = run_cmd([exe, "models", "pull", url, "--models-dir", str(models_dir)])
        assert r_pull.returncode == 0, (r_pull.stdout, r_pull.stderr)
        assert (models_dir / "auto_demo.gguf").read_bytes() == payload
        r_rm = run_cmd([exe, "models", "rm", "auto_demo.gguf", "--models-dir", str(models_dir)])
        assert r_rm.returncode == 0 and not (models_dir / "auto_demo.gguf").exists()
    finally:
        srv.shutdown()
        srv.server_close()
    print("inspect --json, models list --json, and 1-arg models pull auto-filename verified")


def start_serve(exe, extra_args):
    proc = subprocess.Popen(
        [str(exe)] + extra_args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    line = proc.stdout.readline().strip()
    assert line.startswith("serving:http://"), (line, proc.stderr.read())
    return proc, line.split("serving:", 1)[1]


def check_webui(exe, model_path):
    proc, base_url = start_serve(exe, [
        "serve", str(model_path), "--host", "127.0.0.1", "--port", "0", "--cpu", "--api-key", "secret123",
    ])
    try:
        with urllib.request.urlopen(base_url + "/", timeout=5) as resp:
            assert resp.status == 200
            ct = resp.headers.get("Content-Type", "")
            body = resp.read().decode("utf-8")
            assert "text/html" in ct and "xullm" in body and "/v1/chat/completions" in body, (ct, body[:200])
        try:
            urllib.request.urlopen(base_url + "/v1/models", timeout=5)
            raise AssertionError("expected 401 on /v1/models without api key")
        except urllib.error.HTTPError as e:
            assert e.code == 401, e.code
        req = urllib.request.Request(base_url + "/v1/models", headers={"Authorization": "Bearer secret123"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    proc2, base_url2 = start_serve(exe, [
        "serve", str(model_path), "--host", "127.0.0.1", "--port", "0", "--cpu", "--no-ui",
    ])
    try:
        try:
            urllib.request.urlopen(base_url2 + "/", timeout=5)
            raise AssertionError("expected 404 on / with --no-ui")
        except urllib.error.HTTPError as e:
            assert e.code == 404, e.code
    finally:
        proc2.terminate()
        proc2.wait(timeout=5)
    print("serve Web Chat UI (GET / 200 exempt from API key, /v1/models 401, --no-ui 404) verified")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=str(Path(__file__).resolve().parent.parent / "build" / "xullm"))
    args = ap.parse_args()
    exe = Path(args.exe).resolve()
    assert exe.exists(), f"missing binary: {exe}"

    with tempfile.TemporaryDirectory(prefix="xullm_ux_") as td:
        work = Path(td)
        models_dir = work / "models"
        models_dir.mkdir()
        tensors = test_xullm.generate_weight_dict(test_xullm.CFG)
        gguf_path = models_dir / "mini_ux.gguf"
        q4_data, _ = test_xullm.write_gguf_q4_0(gguf_path, test_xullm.CFG, tensors)
        expected_toks, _ = test_xullm.py_run_request(tensors, [1, 7, 42], 4, q4_data=q4_data, use_q8_act=True)

        check_help(exe)
        check_typos_and_strict_flags(exe, gguf_path)
        check_float_vs_milli_parity(exe, gguf_path)
        check_run_and_chat(exe, models_dir, expected_toks)
        check_json_and_pull(exe, models_dir, gguf_path)
        check_webui(exe, gguf_path)
    print("ALL UX TESTS PASSED")


if __name__ == "__main__":
    main()
