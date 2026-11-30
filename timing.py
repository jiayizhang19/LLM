import requests

## Simple test of the model server and timing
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

## Controled version test that fixes the output length to investigate which of them (time to first token / prefill time or generation time) changes with a fixed prompt length.
    ## num_predict is the number of tokens to generate, temperature=0 means deterministic output, num_ctx is the context window size 
        ## A caveat: if the prompt is longer than num_ctx, for example n=200 in this case, it will be truncated to the last num_ctx tokens, meaning the prefill and generation times will be affected.
    ## In the report, prefill is the speed of processing the prompt (time to first token), generate is the speed of generating the output.
    ## The prefill is so much faster than the generation because when reading a prompt, the GPU processes all the tokens in parallel.
        ## When writing, it must produce one token at a time, and each one needs a pass over the model weights.
    ## Prefill is limited by compute, and generation by memory bandwidth, and that's why benchmarkds report time to first token(prefill) and tokens per second(generation) separately.
        ## Benchamrk harness: to report each configuraion five times and give the median as there is a run-to-run noise in the measurements.
import requests, uuid

BASE = "Large language models read text as tokens and predict the next one. " * 5

def run(n_repeats):
    prompt = f"Run {uuid.uuid4()}. " + BASE * n_repeats + "\nWrite a detailed essay about the topic above. /no_think"
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "qwen3:4b",
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": 200, "temperature": 0, "num_ctx": 8192}, 
    }).json()
    gen = r["eval_count"] / (r["eval_duration"] / 1e9)
    pre = r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9)
    print(f"prompt {r['prompt_eval_count']:5d} tok | out {r['eval_count']:4d} tok ({r['done_reason']}) | "
      f"prefill {pre:7.1f} tok/s ({r['prompt_eval_duration']/1e9:.2f}s) | generate {gen:6.1f} tok/s ({r['eval_duration']/1e9:.2f}s)")

run(1)   # warm-up, discard
for n in (1, 10, 40, 100, 200):
    run(n)
