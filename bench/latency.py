"""Seconds until the first token through the server, for a chat with a long start (about 4,600 tokens). latency.py PULI_BLOOD MODEL_FOLDER"""
import http.client, json, os, subprocess, sys, tempfile, time
binary, model, port = sys.argv[1], sys.argv[2], 8792
words = " ".join(f"Rule {i}: keep item {i * 37 % 1000} in order." for i in range(290))
tool = lambda n: dict(type="function", function=dict(name=n, description="Does " + n, parameters=dict(type="object", properties=dict(path=dict(type="string")))))
tools = [tool(n) for n in ("read", "bash", "edit", "write", "tool_search")]
def server(folder):
    p = subprocess.Popen([binary, "serve", "--port", str(port), "--model", model], env=dict(os.environ, PULI_CACHE=folder), stderr=open("dev/latency.log", "a"))
    for _ in range(50):
        try: http.client.HTTPConnection("127.0.0.1", port).connect(); return p
        except OSError: time.sleep(0.05)
def ask(label, messages, tools):
    t = time.time(); c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    c.request("POST", "/v1/chat/completions", json.dumps(dict(messages=[dict(role="system", content=words)] + messages, tools=tools, max_tokens=1))); u = json.loads(c.getresponse().read())["usage"]
    print(f"{time.time() - t:6.2f} s  {label}: {u['prompt_tokens']} tokens, {u['prompt_tokens_details']['cached_tokens']} from cache", flush=True)
def unload(): c = http.client.HTTPConnection("127.0.0.1", port, timeout=60); c.request("POST", "/models/unload"); c.getresponse().read()
user = lambda s: dict(role="user", content=s)
with tempfile.TemporaryDirectory() as folder:
    p = server(folder)
    try:
        ask("first chat ever", [user("Hello there")], tools)
        ask("a new chat", [user("What is in this folder?")], tools)
        chat = [user("What is in this folder?"), dict(role="assistant", content="Let me see."), user("Go on")]; ask("next message", chat, tools)
        chat += [dict(role="assistant", content="", tool_calls=[dict(id="a", type="function", function=dict(name="tool_search", arguments='{"path": "x"}'))]), dict(role="tool", tool_call_id="a", content="found t3_thread_list")]
        ask("T3 loads another tool", chat, tools + [tool("t3_thread_list")])
        unload(); ask("a new chat, model not loaded", [user("Good morning")], tools)
        ask("back to the earlier chat", chat + [dict(role="assistant", content="ok"), user("and now?")], tools + [tool("t3_thread_list")])
    finally: unload(); p.kill(); p.wait()
