## Step3: Write Test Set and Score the Model Automatically

import json, re, time, argparse, collections, requests

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://localhost:8080/v1")   # Ollama: http://localhost:11434/v1
ap.add_argument("--model", default="qwen3-4b")                  # Ollama: qwen3:4b
ap.add_argument("--file", default="seed_questions.jsonl")
ap.add_argument("--temp", type=float, default=0.0)
ap.add_argument("--repeats", type=int, default=1)
ap.add_argument("--mode", choices=["direct", "cot", "think"], default="direct")
args = ap.parse_args()

INSTR = {
    "short": "Answer with only the final answer on the last line, formatted as 'ANSWER: <answer>'.",
    "mcq": "Answer with only the letter of the correct option on the last line, formatted as 'ANSWER: <letter>'.",
    "json": "Return only a JSON object and nothing else.",
}

COT = {"short": "Reason step by step briefly, then put the final answer on the last line as 'ANSWER: <answer>'.",
       "mcq": "Reason step by step briefly, then put the final answer on the last line as 'ANSWER: <letter>'."}

def ask(q):
    instr = COT.get(q["type"], INSTR[q["type"]]) if args.mode == "cot" else INSTR[q["type"]]
    suffix = "" if args.mode == "think" else " /no_think"
    prompt = f"{q['question']}\n\n{instr}{suffix}"
    max_tokens = {"direct": 512, "cot": 1024, "think": 4096}[args.mode]
    r = requests.post(f"{args.base}/chat/completions", json={
        "model": args.model, "temperature": args.temp, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}]}).json()
    text = r["choices"][0]["message"]["content"]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return text, r["usage"]["completion_tokens"]

def same(a, b):
    try:
        fb = float(b.replace(",", ""))
    except ValueError:
        return a.strip().lower() == b.strip().lower()
    m = re.search(r"-?\d[\d,]*\.?\d*", a)
    return m is not None and abs(float(m.group().replace(",", "")) - fb) < 1e-6

def score(q, text):
    if q["type"] == "json":
        t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
        try:
            obj = json.loads(t)
        except ValueError:
            return {"valid": False, "correct": False, "answer": None}
        ok = isinstance(obj, dict) and all(obj.get(k) == v for k, v in q["answer"].items())
        return {"valid": True, "correct": ok, "answer": json.dumps(obj, sort_keys=True)}
    found = re.findall(r"ANSWER:\s*(.+)", text, flags=re.I)
    got = found[-1].strip().strip("*.` ") if found else None
    return {"valid": got is not None, "correct": got is not None and same(got, str(q["answer"])), "answer": got}

qs = [json.loads(line) for line in open(args.file) if line.strip()]
rows = []
for q in qs:
    for _ in range(args.repeats):
        t0 = time.time()
        text, ntok = ask(q)
        rows.append({**score(q, text), "id": q["id"], "type": q["type"], "skill": q.get("skill", "seed"),
                     "tokens": ntok, "secs": round(time.time() - t0, 2), "output": text})

json.dump(rows, open("scored.json", "w"), indent=1)

by_type = collections.defaultdict(list)
for r in rows:
    by_type[r["type"]].append(r)
for t, rs in by_type.items():
    print(f"{t:6s} accuracy {sum(r['correct'] for r in rs)/len(rs):.0%}   "
          f"valid format {sum(r['valid'] for r in rs)/len(rs):.0%}   n={len(rs)}")
print(f"overall accuracy {sum(r['correct'] for r in rows)/len(rows):.0%}")

by_skill = collections.defaultdict(list)
for r in rows:
    by_skill[r["skill"]].append(r["correct"])
for s, v in sorted(by_skill.items()):
    print(f"  {s:26s} {sum(v)}/{len(v)}")

if args.repeats > 1:
    by_q = collections.defaultdict(list)
    for r in rows:
        by_q[r["id"]].append(r["answer"])
    agree = [collections.Counter(a).most_common(1)[0][1] / len(a) for a in by_q.values()]
    print(f"consistency (agreement with the most common answer): {sum(agree)/len(agree):.0%}")


print(f"mean tokens/answer {sum(r['tokens'] for r in rows)/len(rows):.0f}   total time {sum(r['secs'] for r in rows):.0f}s")