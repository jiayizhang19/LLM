import requests

## STEP 1: Simple test of the model server and timing
    ## Run "ollama run qwen3:4b --verbose" to see the server logs, and check the /api/generate endpoint for more details.
r = requests.post("http://localhost:11434/api/generate", json={
    "model": "qwen3:4b",
    "prompt": "Explain what quantisation does to a neural network, please explain in both llm and vlm contexts, also in vision foudational model, for example SAM3 context.",
    "stream": False,
}).json()

tps = r["eval_count"] / (r["eval_duration"] / 1e9)
print(f"generated {r['eval_count']} tokens at {tps:.1f} tokens/s in {r['eval_duration']/1e9:.2f}s")
print(f"prompt: {r['prompt_eval_count']} tokens, load time: {r['load_duration']/1e9:.2f}s")
# print(r["response"])

## STEP 1.1: Controlled version test that fixes the output length to investigate which of them (time to first token / prefill time or generation time) changes with a fixed prompt length.
    ## num_predict is the number of tokens to generate, temperature=0 means deterministic output, num_ctx is the context window size 
        ## A caveat: if the prompt is longer than num_ctx, for example n=200 in this case, it will be truncated to the last num_ctx tokens, meaning the prefill and generation times will be affected.
import requests, uuid

BASE = "Large language models read text as tokens and predict the next one. " * 5

def run(n_repeats):
    prompt = f"Run {uuid.uuid4()}. " + BASE * n_repeats + "\nWrite a detailed essay about the topic above. /no_think"
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "qwen3:4b",
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": 200, "temperature": 0, "num_ctx": 16384}, #num_ctx=8192
    }).json()
    gen = r["eval_count"] / (r["eval_duration"] / 1e9)
    pre = r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9)
    print(f"prompt {r['prompt_eval_count']:5d} tok | out {r['eval_count']:4d} tok ({r['done_reason']}) | "
      f"prefill {pre:7.1f} tok/s ({r['prompt_eval_duration']/1e9:.2f}s) | generate {gen:6.1f} tok/s ({r['eval_duration']/1e9:.2f}s)")

run(1)   # warm-up, discard
for n in (40, 100, 150, 200):
    run(n)





# STEP 2: Run llama.cpp as a server and test it with the same prompt and options, to compare the performance between STEP2 and STEP3.
# The llama.cpp server needs to be started with the following command: 
# ./build/bin/llama-server -m ~/jiayi-project/models/Qwen3-4B-Q4_K_M.gguf -ngl 99 -c 16384 --port 8080

import requests, uuid

BASE = "Large language models read text as tokens and predict the next one. " * 5

def run(n_repeats):
    prompt = f"Run {uuid.uuid4()}. " + BASE * n_repeats + "\nWrite a detailed essay about the topic above. /no_think"
    r = requests.post("http://localhost:8080/completion", json={
        "prompt": prompt, "n_predict": 200, "temperature": 0, "cache_prompt": False,
    }).json()
    t = r["timings"]
    print(f"prompt {t['prompt_n']:5d} tok | out {t['predicted_n']:4d} tok | "
          f"prefill {t['prompt_per_second']:8.1f} tok/s | generate {t['predicted_per_second']:6.1f} tok/s")

run(1)  # warm-up, discard
for n in (40, 100, 150, 200):
    run(n)

## STEP 2.1: Make the benchmark trustworthy with 5 repeated calls for each case and saves the median to a csv
import requests, uuid, statistics, csv

BASE = "Large language models read text as tokens and predict the next one. " * 5

def ollama(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "qwen3:4b", "prompt": prompt, "stream": False,
        "options": {"num_predict": 200, "temperature": 0, "num_ctx": 16384}}).json()
    return (r["prompt_eval_count"], r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9),
            r["eval_count"], r["eval_count"] / (r["eval_duration"] / 1e9))

def llamacpp(prompt):
    t = requests.post("http://localhost:8080/completion", json={
        "prompt": prompt, "n_predict": 200, "temperature": 0, "cache_prompt": False}).json()["timings"]
    return t["prompt_n"], t["prompt_per_second"], t["predicted_n"], t["predicted_per_second"]

BACKENDS = {"ollama": ollama, "llama.cpp": llamacpp}
REPEATS = 5

with open("results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["backend", "n_repeats", "prompt_tok", "prefill_median", "prefill_min", "prefill_max",
                "gen_median", "gen_min", "gen_max"])
    for name, fn in BACKENDS.items():
        fn(f"Run {uuid.uuid4()}. warm-up /no_think")          # warm-up, discarded
        for n in (10, 40, 100, 200):
            rows = [fn(f"Run {uuid.uuid4()}. " + BASE * n + "\nWrite a detailed essay about the topic above. /no_think")
                    for _ in range(REPEATS)]
            pre = [r[1] for r in rows]; gen = [r[3] for r in rows]
            line = [name, n, rows[0][0], round(statistics.median(pre)), round(min(pre)), round(max(pre)),
                    round(statistics.median(gen), 1), round(min(gen), 1), round(max(gen), 1)]
            w.writerow(line); print(line)
