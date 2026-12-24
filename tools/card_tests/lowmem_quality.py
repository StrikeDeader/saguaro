"""lowmem_quality.py PORT OUTDIR: six short agent-style tasks at temperature 0 against a running server; pass/fail each, transcripts kept."""
import json, re, subprocess, sys, tempfile, urllib.request

port, out = sys.argv[1], sys.argv[2]


def ask(prompt, mx=700):
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": mx, "temperature": 0,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", body,
                                                                {"Content-Type": "application/json"}), timeout=600))
    return r["choices"][0]["message"].get("content") or ""


def code(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def run_py(src, test):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src + "\n" + test)
    try:
        return subprocess.run([sys.executable, f.name], capture_output=True, timeout=20).returncode == 0
    except Exception:
        return False


TASKS = []
TASKS.append(("fix-mean", "This Python function is wrong. Fix it and reply with only the corrected function in a python code block.\n\n"
              "def median(xs):\n    xs = sorted(xs)\n    n = len(xs)\n    if n % 2 == 1:\n        return xs[n // 2]\n    return (xs[n // 2] + xs[n // 2 + 1]) / 2\n",
              lambda t: run_py(code(t), "assert median([3,1,2])==2 and median([4,1,3,2])==2.5 and median([5])==5")))
TASKS.append(("fix-words", "This Python function should return the words of a sentence in reverse order joined by single spaces, but it has a bug. "
              "Fix it and reply with only the corrected function in a python code block.\n\n"
              "def reverse_words(s):\n    words = s.split(' ')\n    out = []\n    for i in range(len(words) - 1, 0, -1):\n        out.append(words[i])\n    return ' '.join(out)\n",
              lambda t: run_py(code(t), "assert reverse_words('a b c')=='c b a' and reverse_words('one')=='one' and reverse_words('x  y')=='y x'")))


def toolcheck(t):
    m = re.search(r"\{.*\}", t, re.S)
    try:
        j = json.loads(m.group(0))
        a = j.get("arguments") or j.get("parameters") or {}
        return j.get("name") == "get_weather" and str(a.get("city", "")).lower() == "paris" and a.get("unit") == "celsius"
    except Exception:
        return False


TASKS.append(("tool-json", 'You can call one tool: get_weather(city: string, unit: "celsius"|"fahrenheit"). The user says: "What is the weather in Paris in celsius?" '
              'Reply with only a JSON object {"name": ..., "arguments": {...}} and nothing else.', toolcheck))
TASKS.append(("reasoning", "Alice has 3 times as many apples as Bob. Together they have 48. Alice then gives 6 apples to Bob. How many apples does Bob have now? "
              "Think step by step, then finish with 'ANSWER: <number>'.", lambda t: re.search(r"ANSWER:\s*\**\s*18\b", t) is not None))
TEXT = ("The Kepler Library opened in 1923 in the town of Aldermoor. It holds 40,000 books, of which about 3,000 are rare manuscripts kept in a "
        "climate-controlled vault. In 2019 a fire destroyed the east wing; the reconstruction finished in 2022 and cost 12 million euros.")
TASKS.append(("summary", f"Summarize this text in at most 40 words:\n\n{TEXT}",
              lambda t: len(t.split()) <= 45 and sum(k in t for k in ("1923", "40,000", "2019", "fire", "2022", "12 million", "manuscripts")) >= 3))
TASKS.append(("instructions", "Write exactly 3 bullet points about cacti. Each line must start with '- ' and have fewer than 8 words. "
              "After the bullets write the single word DONE on its own line. Nothing else.",
              lambda t: [l for l in t.strip().splitlines() if l.strip()][-1].strip() == "DONE" and
              len([l for l in t.strip().splitlines() if l.startswith("- ")]) == 3 and
              all(len(l.split()) < 9 for l in t.splitlines() if l.startswith("- "))
              and len([l for l in t.strip().splitlines() if l.strip()]) == 4))
res = []
for name, prompt, check in TASKS:
    try:
        text = ask(prompt)
        ok = bool(check(text))
    except Exception as e:
        text, ok = f"ERROR {e}", False
    open(f"{out}/quality-{name}.txt", "w").write(text)
    res.append((name, ok))
    print(f"quality {name}: {'PASS' if ok else 'FAIL'}")
print(f"quality total {sum(o for _, o in res)}/{len(res)}")
