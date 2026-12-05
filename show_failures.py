import json
rows = json.load(open("scored.json"))
qs = {json.loads(l)["id"]: json.loads(l) for l in open("seed_questions.jsonl") if l.strip()}
for r in rows:
    if not r["correct"]:
        print(f"--- id {r['id']} [{r['skill']}] valid={r['valid']} tokens={r['tokens']}")
        print("expected:", qs[r["id"]]["answer"], "| got:", r["answer"])
        print(r["output"][-300:])