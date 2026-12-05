## STEP 1: Run Model Locally with Ollama and Time It
commands: 
```shell
ollama run qwen3:4b --verbose
ollama show qwen3:4b  # check model details such as quantization and etc.
curl http://localhost:11434  ## check ollama server in the background
```
### Prefill and Generation
In the report, prefill is the speed of processing the prompt (time to first token), generate is the speed of generating the output.
The prefill is so much faster than the generation because when reading a prompt, the GPU processes all the tokens in parallel. When generating, it must produce one token at a time and each new token has to attend to everything before it, and each one needs a pass over the model weights. 
Prefill is limited by compute, and generation by GPU memory bandwidth (VRAM), and that's why benchmarkds report time to first token(prefill) and tokens per second(generation) separately. 
A caveat: Benchamrk harness: to report each configuraion five times and give the median as there is a run-to-run noise in the measurements.

### KV Cache
#### What is it?
In attention, each token produces three vectors: a query (Q), a key (K), and a value (V). To generate the next token, the new token's query is compared against the **keys of the all eariler tokens**, and the result is used to mix their **values**. The earlier tokens' keys and values don't change once they're computed, so the model stores them instead of recomputing them for every new token. That store collection is the KV cache.
#### How large is it?
2 (K and V) x num of layers x number of KV heads x number of head dimension x 2 bytes (FP16) per token
#### Impact on Prefill
During prefill, the model processes your whole prompt at once and fills the cache. All tokens are handled in parallel, so **it's limited by the GPU's raw compute.**
#### Impact on Generation and Memory Bandwidth
or each new token, the GPU must read from memory:
1. All the model weights (about 2.5 GB), and
2. The entire KV cache so far.
The work per token is small, so the GPU spends its time waiting for data to arrive from memory. **Generation is memory-bandwidth-bound, not compute-bound.**

## STEP 2: Run Model in llama.cpp
### Install build tools and build llama.cpp
```shell
nvcc --version # check cuda compiler version
sudo apt install build-essential cmake git libcurl4-openssl-dev g++-12
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89  #-DCMAKE_CUDA_ARCHITECTURES=89 tells to compile only for the GPU's architecture, which makes the build much shorter
cmake --build build --config Release -j
```
### Download Hugging Face Model and Run llama Bench
```shell
# In the project virtual environment, run below commands
pip install -U huggingface_hub
hf download Qwen/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf --local-dir ~/models

# Option 1: Back to the llama.cpp/, use llama-bench to benchmark model performance
./build/bin/llama-bench -m ~/models/Qwen3-4B-Q4_K_M.gguf -p 512 -n 128 -ngl 99 # -ngl 99 puts all layers on the GPU, without it, llama.cpp would run on the CPU only. In the returned messages, pp512 is prefill speed of a 512-token prompt, and tg128 is generation speed of 128 tokens.
# Option 2: Build llama server and benchmark it in a same way as STEP 2 does, as the script in STEP2 shows.
# -fa flash attention, attention compares every token with every earlier token, which computes a big table of scores (tokenxtoken) and write it to VRAM, then read it back to apply softmax and write the result to VRAM again, finally read that back to mix the values. Flash attention computers the same result in small tiles that fit in the GPU's fast on-chip memory, and it never erites the full table to VRAM. The outputs are the same as with the standard method, what changes is the memory traffic.
# -ub
./build/bin/llama-server -m ~/models/Qwen3-4B-Q4_K_M.gguf -ngl 99 -c 16384 --port 8080 -fa on

```

## Step3: Write Test Set and Score the Model Automatically
For each of the wrong answers, decide which kind of failure it was:
- Model error: the model reasoned wrongly or didn't know
- Scorer error: the answer was right but the parser rejected it (eval.py)
- Question error: the wording or answer key was ambiguous or wrong (seed_questions.jsonl)
### AI Model Test
Every model test answers a question in five parts:
- What question am i asking? (e.g. Does Q4 lose accuracy compared with Q8?)
- What do I measure? (the metrics, success criteria)
- Compared with what? (the baseline)
- What am I changing? (the variable)
- What am I holding fixed? (everything else)  

And in six dimensions:
- **Functional**. Does it laod, serve and respond correctly? Key metrics: Server starts, API returns the right format, no crashes.
- **Quality**. Is it right? Key metrics: Accuracy, exact match, pass rate, format validity.
- **Speed**. How fast? Key metrics: Time to first token (prefill), time per question.
- **Resources**. What does it need? Key metrics: VRAM, RAM, power.
- **Reliability**. Can user trust it to behave the same? Key metrics: Consistency across repeats, sensitivity to wording, robustness to long inputs, failure modes (truncation, loops).
- **Safety and calibration**. Does it know when it's unsure and avoid harmful output? Key metrics: refusal behaviour, confidence versus conrrectness.

## Compare Q8 and Q4 Versions on Speed and Accuracy

## Serve with vLLM and Load-test it

## QLoRA-fine-tune A Small Model on a Narrow Task
