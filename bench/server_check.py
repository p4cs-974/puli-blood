"""Checks the server without a GPU or the weights: prompts equal to transformers' own, then replies over HTTP from a stand-in engine.
server_check.py PULI_BLOOD MODEL_FOLDER (only the tokenizer and template are read; needs transformers)"""
import copy, glob, http.client, json, os, random, subprocess, sys, tempfile, time, threading
if len(sys.argv) > 3 and sys.argv[-1] == "-":  # the stand-in engine: python passes itself as --engine through a small shell script
    n = 0
    print("loaded", file=sys.stderr, flush=True)
    for line in sys.stdin:
        if line == "\n": continue
        limit, mark, ids = line.split(":"); ids = [int(x) for x in ids.split(",")]; n += 1
        with open(os.environ["FAKE_LOG"], "a") as f: f.write(json.dumps(dict(limit=int(limit), mark=int(mark), ids=ids)) + "\n")
        reply = json.load(open(os.environ["FAKE_REPLY"]))
        if reply == "die": sys.exit(1)
        if reply == "slow":
            sys.stdin.readline(); print("0:", flush=True); open(os.environ["FAKE_LOG"], "a").write('"cancelled"\n'); continue
        sys.stdout.write("7:"); sys.stdout.flush()
        for i in range(0, len(reply), 3): sys.stdout.write("".join(f"{t}," for t in reply[i:i + 3])); sys.stdout.flush()
        sys.stdout.write("\n"); sys.stdout.flush()
    open(os.environ["FAKE_LOG"], "a").write('"end"\n'); sys.exit()
binary, model = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
from transformers import AutoTokenizer
hf = AutoTokenizer.from_pretrained(model, local_files_only=True)
def blood(body): return [int(x) for x in subprocess.run([binary, "prompt", model], input=json.dumps(body, ensure_ascii=False).encode(), capture_output=True, check=True).stdout.split()]
def ref(messages, tools=None, strength="low"): return hf.apply_chat_template(messages, tools=tools, tokenize=True, return_dict=False, reasoning_strength=strength, add_generation_prompt=True)
def same(name, a, b):
    if a != b:
        i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        sys.exit(f"{name}: differ at token {i} of {len(a)}/{len(b)}: {hf.decode(a[max(0, i - 8):i + 5])!r} against {hf.decode(b[max(0, i - 8):i + 5])!r}")
    print(f"ok  {name}: {len(a)} tokens")

rng = random.Random(5)
odd = ["Olá 🐕 don't WE'RE I'ſt 12345 1,234.5\r\n\r\n  \t x  \n", "a" * 500, " " * 300 + "b", "日本語のテキスト、한국어 العربية עברית ไทย हिन्दी", "e\u0301 ﬁ ǅ ʰ \u200b\ufeff \x01\x7f", "<|eot|> <|nope|> <| x |> <|start|>", "/usr//bin\n/// ***\n\n\n--", "", "👨‍👩‍👧‍👦🇧🇷"]
odd += ["".join(chr(rng.choice([rng.randrange(32, 127), rng.randrange(160, 0x3000), rng.randrange(0x4e00, 0x9fff), rng.randrange(0x1f300, 0x1faff), 32, 10])) for _ in range(400)) for _ in range(20)]
code = [open(f, encoding="utf-8").read() for f in sorted(glob.glob(os.path.dirname(os.__file__) + "/*.py"))[:25]]
text = [dict(role="user", content=t) for t in odd + code]
same("text", blood(dict(messages=text)), ref(text))
tools = [dict(type="function", function=dict(name=n, description="Read <a> file & \"more\" é\n\\ \t\x1f", parameters=dict(type="object", properties=dict(path=dict(type="string"), limit=dict(type="integer"), edits=dict(type="array"), x=dict(anyOf=[dict(type="number"), dict(type="null")])), required=["path"], additionalProperties=False))) for n in ("read", "mcp.a", "mcp.b")]
args = {"path": "/a \"b\"\n", "limit": 5, "edits": [{"a": 1.5, "b": None}, []], "x": True, "y": None, "z": {}}
call = lambda i, a: dict(id=i, type="function", function=dict(name="read", arguments=a))
chat = [dict(role="system", content="Be brief."), dict(role="user", content=[dict(type="text", text="Olá "), dict(type="text", text="🐕")]), dict(role="assistant", content=None, reasoning_content="Hm.", tool_calls=[call("c1", args), call("c2", {})]),
        dict(role="tool", tool_call_id="c1", content="x\ny"), dict(role="tool", tool_call_id="c2", content=""), dict(role="assistant", content="Done.", reasoning_content="ok"), dict(role="user", content="ok")]
sent = copy.deepcopy(chat)
for c in sent[2]["tool_calls"]: c["function"]["arguments"] = json.dumps(c["function"]["arguments"])
for s in ("low", "high"): same(f"chat with functions, {s}", blood(dict(messages=sent, tools=tools, chat_template_kwargs=dict(reasoning_strength=s))), ref(chat, tools, s))
same("no system text", blood(dict(messages=sent[1:2])), ref(chat[1:2]))
effort = [dict(role="system", content="Reasoning Effort: high."), dict(role="user", content="q")]; same("effort in the system text", blood(dict(messages=effort)), ref(effort))

folder = tempfile.mkdtemp(); log, reply_file, engine = f"{folder}/log", f"{folder}/reply", f"{folder}/engine"
open(engine, "w").write(f'#!/bin/sh\nexec "{sys.executable}" "{os.path.abspath(__file__)}" "$@"\n'); os.chmod(engine, 0o755); open(log, "w").close()
port = 8791; server = subprocess.Popen([binary, "serve", "--port", str(port), "--model", model, "--engine", engine, "--idle-unload", "4"], env=dict(os.environ, FAKE_LOG=log, FAKE_REPLY=reply_file, PULI_CACHE=folder), stderr=open(f"{folder}/err", "w"))
def ask(method, path, body=None, headers={}):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20); c.request(method, path, None if body is None else json.dumps(body), headers); r = c.getresponse(); return r.status, r.read().decode(), r
def deltas(body, raw):
    json.dump(raw if isinstance(raw, str) else raw, open(reply_file, "w")); status, data, r = ask("POST", "/v1/chat/completions", dict(body, stream=True)); assert status == 200, data
    assert r.getheader("X-Model-Credit") and data.endswith("data: [DONE]\n\n"), data[-200:]
    return [json.loads(l[6:]) for l in data.splitlines() if l.startswith("data: {")]
last = lambda: [json.loads(l) for l in open(log)][-1]
try:
    for _ in range(100):
        try: assert ask("GET", "/health")[1] == '{"status": "ok"}'; break
        except OSError: time.sleep(0.1)
    raw = ' to=self<|message|>Think 🐕👨‍👩‍👧‍👦.<|eom|><|start|>assistant to=user<|message|>Wait.<|eom|><|start|>assistant to=read<|message|><atem:function_calls>\n<atem:invoke name="read">\n<atem:parameter name="path"> 5\n</atem:parameter>\n<atem:parameter name="limit">5</atem:parameter>\n<atem:parameter name="edits">[{"a": 1}]</atem:parameter>\n<atem:parameter name="x">oops</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>'
    raw_ids = hf.encode(raw, add_special_tokens=False); base = dict(messages=sent[:2], tools=tools)
    d = deltas(base, raw_ids); join = lambda k: "".join(c["choices"][0]["delta"].get(k) or "" for c in d)
    assert join("reasoning_content") == "Think 🐕👨‍👩‍👧‍👦." and join("content") == "Wait.", d
    c = next(c["choices"][0]["delta"]["tool_calls"][0] for c in d if "tool_calls" in c["choices"][0]["delta"]); a = json.loads(c["function"]["arguments"])
    assert a == {"path": " 5\n", "limit": 5, "edits": [{"a": 1}], "x": "oops"} and c["function"]["name"] == "read", a
    assert d[-1]["choices"][0]["finish_reason"] == "tool_calls" and d[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 7 and d[-1]["usage"]["completion_tokens"] == len(raw_ids)
    first = last()["ids"]; assert first == ref(chat[:2], tools); mark = last()["mark"]; assert first[mark - 1] == 200008 and 200008 not in first[:mark - 1]
    print("ok  reply over HTTP: thinking, text, a call with typed parameters")
    # The next request replays the reply, and brings a new function. All of the earlier prompt and reply must be a prefix of it.
    c.pop("index"); more = tools + [dict(type="function", function=dict(name="late", description="Late", parameters=dict(type="object", properties={})))]
    history = sent[:2] + [dict(role="assistant", reasoning_content=join("reasoning_content"), content="Wait.", tool_calls=[c]), dict(role="tool", tool_call_id=c["id"], content="found: late")]
    deltas(dict(messages=history, tools=more), raw_ids); second = last()["ids"]
    assert second[:len(first) + len(raw_ids)] == first + raw_ids, "a replayed reply must match what was generated"
    tail = hf.decode(second[len(first) + len(raw_ids):]); assert tail.count('"name": "late"') == 1 and tail.endswith("<|start|>assistant") and '"late.*"' in tail, tail
    deltas(dict(messages=history + [dict(role="assistant", content="Hi."), dict(role="user", content="more")], tools=more), raw_ids); third = last()["ids"]
    assert third[:len(second)] == second; print("ok  new functions leave the earlier prompt unchanged")
    json.dump(raw_ids, open(reply_file, "w")); m = json.loads(ask("POST", "/v1/chat/completions", base)[1]); m2 = m["choices"][0]["message"]
    assert m2["content"] == "Wait." and m2["reasoning_content"].startswith("Think") and json.loads(m2["tool_calls"][0]["function"]["arguments"]) == a and "credit" in m; print("ok  reply without streaming")
    d = deltas(dict(base, max_tokens=9), hf.encode(" to=user<|message|>cut 🐕", add_special_tokens=False)[:-1]); assert d[-1]["choices"][0]["finish_reason"] == "length" and last()["limit"] == 9
    d = deltas(base, hf.encode(" to=user<|message|>" + "ha " * 900, add_special_tokens=False)); assert d[-1]["usage"]["completion_tokens"] < 500; print("ok  a cut-off reply, and a loop")
    json.dump("slow", open(reply_file, "w")); s = http.client.HTTPConnection("127.0.0.1", port, timeout=20); s.request("POST", "/v1/chat/completions", json.dumps(dict(base, stream=True))); r = s.getresponse(); r.read(700)
    assert json.loads(ask("GET", "/v1/models")[1])["data"][0]["busy"]; done = []
    waiter = threading.Thread(target=lambda: done.append(ask("POST", "/models/unload")[0])); waiter.start(); time.sleep(0.3); assert not done, "unload must wait for the reply"
    r.close(); s.close(); waiter.join(10); assert done == [200] and [json.loads(l) for l in open(log)][-2:] == ["cancelled", "end"]
    assert json.loads(ask("GET", "/v1/models")[1])["data"][0]["status"]["value"] == "unloaded"; print("ok  a client that leaves, busy, and unload")
    json.dump("die", open(reply_file, "w")); status, data, _ = ask("POST", "/v1/chat/completions", base); assert status == 500 and "engine stopped" in data
    deltas(base, raw_ids); time.sleep(20 if "idle" in sys.argv else 0); print("ok  the engine is started again after it stops")
    assert ask("POST", "/v1/chat/completions", dict(messages=3))[0] == 400 and ask("GET", "/x")[0] == 404 and ask("GET", "/v1/models", headers={"Origin": "http://x"})[0] == 400
    status, data, _ = ask("POST", "/v1/chat/completions", dict(messages=[dict(role="user", content="word " * 140000)])); assert status == 400 and "maximum context length" in data; print("ok  refusals")
finally:
    server.kill(); print(open(f"{folder}/err").read()[-600:])
print("PASS")
