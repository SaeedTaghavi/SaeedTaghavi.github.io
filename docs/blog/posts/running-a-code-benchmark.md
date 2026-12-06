---
date:
  created: 2026-12-06
categories:
  - Engineering
slug: running-a-code-benchmark
description: "What running a code benchmark means in practice: HumanEval against a local model in Ollama, built by hand in five steps, with the scoring in a container that has no network."
cover: img/running-a-code-benchmark-cover.png
tags:
  - LLM
  - Ollama
  - Docker
  - Python
  - Testing
---

# Running a code benchmark by hand: HumanEval on a local model

A code benchmark sounds like a big machine. It is five small steps repeated for every problem: read a problem, build a prompt, ask the model, extract the code from its answer, and score that code with tests the model never saw. This post builds each step in plain Python, with no benchmark framework, so that every piece is visible. The model runs locally in Ollama, on the stack from an [earlier post](local-llm-stack.md).

<!-- more -->

The first six steps follow one HumanEval problem from the dataset file to a verdict. The last three turn that code into two scripts that handle all 164 problems, and one shell script that runs them for several models.

```mermaid
flowchart LR
    data["HumanEval.jsonl"] --> gen["generate<br/>host, talks to Ollama"]
    gen --> samples["samples.jsonl"]
    samples --> eval["evaluate<br/>container, no network"]
    eval --> results["results.jsonl"]
```

All the files are in the [`04-running-a-benchmark`](https://github.com/SaeedTaghavi/ai-projects/tree/main/04-running-a-benchmark) folder of my `ai-projects` repository. The same walk-through is there as a notebook, `walkthrough.ipynb`, where the variables of earlier steps stay available from cell to cell. The machine is a Windows PC with Docker Desktop on WSL 2 and an RTX 4070 with 12 GB of VRAM.


## Step 1: getting the data

HumanEval is a set of 164 small Python programming problems published by OpenAI in 2021. The data lives in the official repository as one compressed file:

```bash
git clone https://github.com/openai/human-eval
gunzip -c human-eval/data/HumanEval.jsonl.gz > HumanEval.jsonl
wc -l HumanEval.jsonl
```

The last command prints `164`. The extension `.jsonl` means JSON Lines: every line of the file is one complete JSON object, and one line is one problem. That is why the file looks ugly in an editor. A whole problem with its code and tests sits on one very long line, and it has to, because the line break is what separates one record from the next.

The next snippet loads the file and prints one record field by field.

**In the repository:** [`01-print-problem.py`](https://github.com/SaeedTaghavi/ai-projects/blob/main/04-running-a-benchmark/01-print-problem.py) runs this step as one script.

```python
import json

with open("HumanEval.jsonl", encoding="utf-8") as handle:
    problems = [json.loads(line) for line in handle]

problem = problems[2]
for key, value in problem.items():
    print(f"--- {key} ---")
    print(value)
```

````text
--- task_id ---
HumanEval/2
--- prompt ---


def truncate_number(number: float) -> float:
    """ Given a positive floating point number, it can be decomposed into
    and integer part (largest integer smaller than given number) and decimals
    (leftover part always smaller than 1).

    Return the decimal part of the number.
    >>> truncate_number(3.5)
    0.5
    """

--- entry_point ---
truncate_number
--- canonical_solution ---
    return number % 1.0

--- test ---


METADATA = {
    'author': 'jt',
    'dataset': 'test'
}


def check(candidate):
    assert candidate(3.5) == 0.5
    assert abs(candidate(1.33) - 0.33) < 1e-6
    assert abs(candidate(123.456) - 0.456) < 1e-6
````

Three things are worth noticing in this output:

- The `prompt` is an unfinished function. It stops right after the docstring, and the model's job is to write the body.
- The `canonical_solution` is only that missing body. Glued to the end of the prompt, it gives a complete, working function.
- The `test` field defines a function called `check` but never calls it. The scorer adds the call later, using the name stored in `entry_point`.

| Field | Content | Who sees it |
|---|---|---|
| `task_id` | A name such as `HumanEval/2` | Bookkeeping only |
| `prompt` | A function signature and its docstring | The model |
| `entry_point` | The name of the function to test | The scorer |
| `canonical_solution` | A reference answer written by a human | Nobody during the run |
| `test` | A `check` function made of `assert` statements | The scorer |

The split in the last column is the whole idea of a benchmark. The model receives the `prompt` and nothing else. The `test` field stays hidden and is used afterwards to decide whether the answer is correct.

## Step 2: building the prompt

HumanEval was designed for completion models, which continue whatever text they are given. The models most people run today are chat models. A chat model given a bare unfinished function may complete it, explain it, or ask what you want. So the prompt needs one more piece: an instruction that says what to do and in which format to answer.

**In the repository:** [`02-building-the-prompt.py`](https://github.com/SaeedTaghavi/ai-projects/blob/main/04-running-a-benchmark/02-building-the-prompt.py) runs steps 1 and 2 as one script.

```python
INSTRUCTION = (
    "Complete the following Python function. Return the complete function, "
    "with its name, parameters and type annotations unchanged, in a single "
    "```python code block. Do not add tests or explanations.\n\n"
)

content = INSTRUCTION + problem["prompt"]
print(content)
```

````text
Complete the following Python function. Return the complete function, with its name, parameters and type annotations unchanged, in a single ```python code block. Do not add tests or explanations.



def truncate_number(number: float) -> float:
    """ Given a positive floating point number, it can be decomposed into
    and integer part (largest integer smaller than given number) and decimals
    (leftover part always smaller than 1).

    Return the decimal part of the number.
    >>> truncate_number(3.5)
    0.5
    """
````

That string is everything the model will see. The same instruction is used for all 164 problems, and only the second part changes.

Each phrase of the instruction is there because a later step depends on it:

| Phrase | Why it is there |
|---|---|
| "Return the complete function" | A body alone has to be glued to the prompt with exactly the right indentation. A whole function is a self-contained piece of code. |
| "name, parameters and type annotations unchanged" | The scorer calls the function by the name in `entry_point`. A renamed function fails every test even when its logic is right. |
| "in a single python code block" | The answer is text, and the code has to be cut out of it. One fenced block gives the cutting step a clear target. |
| "Do not add tests or explanations" | Extra prose and extra code make extraction harder and waste output tokens. |

An instruction is a request, not a guarantee. Chat models often wrap the code in a sentence or two anyway, and some change the signature in spite of being told not to. The pipeline must not trust the format it asked for, which is why extraction gets its own step.

## Step 3: asking the model

### Where the model runs

The model in this post does not run inside Python. It runs in Ollama, a model server, and Ollama itself runs in a Docker container on the same machine with access to the GPU. I described that setup in an earlier post, [Running a language model locally: Ollama, Open WebUI and nginx](local-llm-stack.md), and this post reuses its Ollama service unchanged. The chat interface and nginx from that post are not needed here.

Two things have to be added to that stack for a benchmark run.

**The API port must be reachable from the host.** In the original stack only nginx publishes a port, and Ollama is visible only to the other containers. A small `compose.override.yml` next to the original `compose.yml` publishes it on localhost:

```yaml title="01-local-llm-stack/compose.override.yml"
services:
  ollama:
    ports:
      - "127.0.0.1:11434:11434"
    environment:
      OLLAMA_CONTEXT_LENGTH: "4096"
```

Binding to `127.0.0.1` keeps the API off the local network. The context length is lowered from 8192 to 4096 so that the largest model used here fits in 12 GB of GPU memory. HumanEval prompts are short, so nothing is lost.

**The models must be downloaded.** Start the service and pull the three sizes of one model family:

```bash
docker compose up -d ollama
docker compose exec ollama ollama pull qwen2.5-coder:1.5b-instruct
docker compose exec ollama ollama pull qwen2.5-coder:7b-instruct
docker compose exec ollama ollama pull qwen2.5-coder:14b-instruct
curl http://localhost:11434/api/tags
```

The last command lists the models as JSON. If it answers, the request below will work.

### The request

Ollama speaks the same HTTP protocol as the OpenAI API. A program sends a JSON document to one URL and gets a JSON document back. No special library is needed for that, so this step uses only the standard library.

**In the repository:** [`03-asking-the-model.py`](https://github.com/SaeedTaghavi/ai-projects/blob/main/04-running-a-benchmark/03-asking-the-model.py) runs steps 1 to 3 as one script.

```python
import urllib.request

BASE_URL = "http://localhost:11434/v1"
MODEL = "qwen2.5-coder:7b-instruct"

payload = {
    "model": MODEL,
    "messages": [{"role": "user", "content": content}],
    "temperature": 0.0,
    "max_tokens": 1024,
    "seed": 0,
}

request = urllib.request.Request(
    BASE_URL + "/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)

with urllib.request.urlopen(request, timeout=600) as response:
    reply = json.loads(response.read().decode("utf-8"))

answer = reply["choices"][0]["message"]["content"]
print(answer)
print(reply["usage"])
```

````text
```python
def truncate_number(number: float) -> float:
    """ Given a positive floating point number, it can be decomposed into
    and integer part (largest integer smaller than given number) and decimals
    (leftover part always smaller than 1).

    Return the decimal part of the number.
    >>> truncate_number(3.5)
    0.5
    """
    return number - int(number)
```
{'prompt_tokens': 144, 'prompt_tokens_details': {'cached_tokens': 0}, 'completion_tokens': 91, 'total_tokens': 235}
````

The code has three parts.

**The payload** is the question, written as a dictionary.

- `model` is the name Ollama knows the model by, the same one `ollama list` shows.
- `messages` is the conversation so far. Here it has one entry, a `user` message holding the prompt.
- `temperature` controls randomness. At `0.0` the model always picks its most likely next token, so the same prompt gives the same answer on every run.
- `max_tokens` caps the length of the answer. It matters for the rare case where a model starts repeating itself and would otherwise never stop.
- `seed` fixes the random number generator. With temperature zero it changes nothing, but it makes the intent explicit.

**The request** wraps that dictionary for transport. `json.dumps` turns it into text, `.encode` turns the text into bytes, and the `Content-Type` header tells the server the bytes are JSON. The timeout is generous on purpose: the first request to a model also has to load several gigabytes into GPU memory.

**The reply** is another JSON document. The text the model wrote sits at `reply["choices"][0]["message"]["content"]`. The protocol allows several alternative answers per request, and `choices` is the list of them. We asked for one, so we take index `0`.

Two properties of this exchange matter for benchmarking:

1. **Each request is independent.** The server keeps no memory between calls. Any context the model should have must be inside `messages`.
2. **Nothing here is specific to Ollama.** The same code works against llama.cpp, vLLM, LM Studio or a hosted API. Only `BASE_URL` and `MODEL` change, and a hosted service additionally needs an `Authorization` header.

## Step 4: extracting the code

The model answered with text. The scorer needs Python. This step cuts the code out of the answer, and it is the most fragile part of any benchmark pipeline, because it has to cope with whatever the model decided to write.

**In the repository:** [`04-extracting-the-code-from-model-reply.py`](https://github.com/SaeedTaghavi/ai-projects/blob/main/04-running-a-benchmark/04-extracting-the-code-from-model-reply.py) runs steps 1 to 4 as one script.

```python
import re


def extract_code(text: str, entry_point: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.DOTALL)
    for block in blocks:
        if f"def {entry_point}" in block:
            return block
    return blocks[0] if blocks else text


code = extract_code(answer, problem["entry_point"])
print(code)
```

````text
def truncate_number(number: float) -> float:
    """ Given a positive floating point number, it can be decomposed into
    and integer part (largest integer smaller than given number) and decimals
    (leftover part always smaller than 1).

    Return the decimal part of the number.
    >>> truncate_number(3.5)
    0.5
    """
    return number - int(number)
````

The fences are gone and what remains is plain Python. Each line of the function handles one way an answer can be shaped.

- **The first line removes reasoning text.** Some models think out loud inside `<think>` tags before answering. That text can contain code fragments that are not the answer.
- **The second line finds every fenced block.** The pattern matches an opening fence, an optional `python` or `py` label, the end of that line, then the code, then a closing fence. The flag `re.DOTALL` lets the capture span many lines. The `?` in `.*?` makes the match stop at the first closing fence, so two blocks are not captured as one.
- **The loop chooses the right block.** When a model returns the function and then a usage example, the block that contains `def` followed by the expected name wins.
- **The last line is the fallback.** With no matching block, take the first one. With no fences at all, assume the whole answer is code.

A weak extractor does not make the pipeline crash. It quietly lowers the score, and the model gets blamed for a mistake the benchmark made.

Extraction also has a limit. It can remove what surrounds the code, but it cannot repair the code. If a model returns the signature and docstring with no body, the extractor hands that over faithfully, and the tests fail as they should.

## Step 5: scoring with the hidden tests

HumanEval decides correctness in the most direct way possible. It runs the code against the hidden tests and looks at whether anything fails.

### Assembling one runnable file

Three pieces are glued together. The first is the part of the prompt that comes before the function to be completed. To find where that function starts, the code uses `ast`, a module from the standard library. It reads Python source and, without running it, turns it into a tree in which every statement is a node with a type, a name and a line number.

**In the repository:** [`05-scoring.py`](https://github.com/SaeedTaghavi/ai-projects/blob/main/04-running-a-benchmark/05-scoring.py) runs steps 1 to 5 as one script.

```python
import ast


def find_function(source: str, name: str) -> ast.FunctionDef | None:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


reference = find_function(problem["prompt"], problem["entry_point"])
lines = problem["prompt"].splitlines(keepends=True)
header = "".join(lines[: reference.lineno - 1])

program = (
    f"{header}{code}\n\n"
    f"{problem['test']}\n\n"
    f"check({problem['entry_point']})\n"
)
print(program)
```

````text


def truncate_number(number: float) -> float:
    """ Given a positive floating point number, it can be decomposed into
    and integer part (largest integer smaller than given number) and decimals
    (leftover part always smaller than 1).

    Return the decimal part of the number.
    >>> truncate_number(3.5)
    0.5
    """
    return number - int(number)




METADATA = {
    'author': 'jt',
    'dataset': 'test'
}


def check(candidate):
    assert candidate(3.5) == 0.5
    assert abs(candidate(1.33) - 0.33) < 1e-6
    assert abs(candidate(123.456) - 0.456) < 1e-6


check(truncate_number)
````

How `find_function` works:

- `ast.parse(source)` builds the tree. The prompt is an unfinished function, but it still parses, because a function whose body is only a docstring is valid Python.
- `tree.body` is the list of top-level statements: imports, function definitions, assignments.
- The loop looks for a node of type `FunctionDef` whose name equals `entry_point`.
- `reference.lineno` is the line on which that definition starts. Every line before it is the header.

The same thing can be done with a plain string search:

```python
marker = f"def {problem['entry_point']}"
header = problem["prompt"][: problem["prompt"].index(marker)]
```

On HumanEval both versions give the same header. The string search is shorter, but it matches text, not structure. It would be fooled by the same words inside a docstring, or by a helper called `sort_helper` defined above a target called `sort`.

The three f-strings in `program` sit next to each other inside one pair of parentheses with no `+` between them. Python joins adjacent string literals automatically, so `program` is a single string.

Reading the assembled program from top to bottom:

1. **The header** is empty for this problem. For others it holds imports or helper functions the task relies on.
2. **The model's code** defines the function.
3. **The `test` field** defines `check`, which takes a function and runs assertions on it.
4. **The last line** is the one piece the dataset leaves out. It calls `check` and hands it the model's function.

### Running it and reading the verdict

An `assert` that fails raises an exception, and an uncaught exception makes Python exit with a non-zero status. So the verdict comes from the exit status of the process.

**A note on safety.** The next snippet executes code written by a language model. Read the program printed above before running it. For this one short function that is easy. For the full run of 164 problems nobody reads the code first, so that stage runs inside a container with no network access.

```python
import pathlib
import subprocess
import sys

path = pathlib.Path("program.py")
path.write_text(program, encoding="utf-8")

try:
    completed = subprocess.run(
        [sys.executable, "-I", str(path)],
        capture_output=True,
        text=True,
        timeout=10,
    )
except subprocess.TimeoutExpired:
    outcome = "timeout"
else:
    if completed.returncode == 0:
        outcome = "passed"
    else:
        last_line = completed.stderr.strip().splitlines()[-1]
        outcome = last_line.split(":")[0]

print(outcome)
```

````text
passed
````

The details that matter:

- **A separate process.** If the model's code crashes, loops forever or calls `exit`, only that child process is affected.
- **`timeout=10`.** Models do write infinite loops. Without a limit, one bad answer would stall the whole run.
- **`-I`.** Isolated mode ignores environment variables and the user's own package folder, so the result does not depend on how the machine is configured.
- **`capture_output=True`.** Whatever the program prints is collected. The error text is needed to label the failure.
- **The failure label.** When Python dies from an exception, the last line of its error output starts with the exception's name. `AssertionError` means the code ran and gave a wrong answer. Other names, such as `TypeError` or `NameError`, mean it broke before it could give any answer.

## Step 6: a second judge, Pyright

The tests answer one question: does the code behave correctly? A type checker answers a different one: is the code consistent with itself? It reads the source without running it and reports places where a value of one type is used as if it were another.

Adding Pyright shows a general point about benchmarks: once the answers are saved, any number of judges can look at the same code.

**In the repository:** [`06-second-judge-pyright.py`](https://github.com/SaeedTaghavi/ai-projects/blob/main/04-running-a-benchmark/06-second-judge-pyright.py) runs steps 1 to 6 as one script.

```python
candidate = pathlib.Path("candidate.py")
candidate.write_text(header + code, encoding="utf-8")

completed = subprocess.run(
    [sys.executable, "-m", "pyright", "--outputjson", str(candidate)],
    capture_output=True,
    text=True,
)
if not completed.stdout.strip():
    raise RuntimeError("Pyright printed nothing. Its error output was:\n" + completed.stderr)
report = json.loads(completed.stdout)

for diagnostic in report["generalDiagnostics"]:
    line = diagnostic["range"]["start"]["line"] + 1
    print(diagnostic["severity"], diagnostic.get("rule"), line, diagnostic["message"])
print("errors:", report["summary"]["errorCount"])
```

````text
errors: 0
````

What the code does:

- **`candidate.py` holds the model's code and nothing else.** The tests are left out on purpose. Pyright should judge what the model wrote, not the benchmark's own test code.
- **`--outputjson`** makes Pyright print a machine-readable report.
- **`report["generalDiagnostics"]`** is a list with one entry per finding. Each entry has a `severity`, a `message`, a position, and usually a `rule` naming the kind of problem.
- **Line numbers start at zero** in the report, so the code adds one to match what an editor shows.
- **The exit status is ignored.** Pyright exits with a non-zero status whenever it finds an error. Here that is an expected result, not a failure of the pipeline.
- **The guard before `json.loads`** covers the case where Pyright is not installed. It then prints nothing on standard output, and the real message is in its error output.

A type checker has settings, and the same code can pass under one and fail under another. The full run writes them to a file named `pyrightconfig.json`, so that the result is repeatable:

```json
{
  "typeCheckingMode": "standard",
  "reportRedeclaration": "none"
}
```

## Step 7: all problems, the generate stage

Every step now works for one problem. A benchmark run is the same steps inside a loop, split into two stages with a file between them.

| Stage | Script | Needs | Must not have |
|---|---|---|---|
| Generate | `07-generate.py` | Network access to the model | Any execution of model output |
| Score | `08-evaluate.py` | Permission to run code | Network, access to personal files |

[`07-generate.py`](https://github.com/SaeedTaghavi/ai-projects/blob/main/04-running-a-benchmark/07-generate.py) wraps the code of steps 1 to 4 in three functions, `read_jsonl`, `ask` and `extract_code`. Only its `main` function is new, and everything interesting in it is about the output file:

```python title="07-generate.py, the loop"
model = sys.argv[1]
samples_path = pathlib.Path(sys.argv[2])
problems = read_jsonl(pathlib.Path("HumanEval.jsonl"))

samples_path.parent.mkdir(parents=True, exist_ok=True)
done = set()
if samples_path.exists():
    done = {sample["task_id"] for sample in read_jsonl(samples_path)}

with open(samples_path, "a", encoding="utf-8") as handle:
    for index, problem in enumerate(problems, start=1):
        if problem["task_id"] in done:
            continue
        reply = ask(model, INSTRUCTION + problem["prompt"])
        answer = reply["choices"][0]["message"]["content"] or ""
        sample = {
            "task_id": problem["task_id"],
            "model": model,
            "raw_response": answer,
            "code": extract_code(answer, problem["entry_point"]),
            "usage": reply.get("usage"),
        }
        handle.write(json.dumps(sample) + "\n")
        handle.flush()
        print(f"[{index}/{len(problems)}] {problem['task_id']}")
```

```bash
python 07-generate.py qwen2.5-coder:7b-instruct runs/qwen2.5-coder-7b-instruct/samples.jsonl
```

- **The model name comes from the command line.** `sys.argv` is the list of words typed after `python`. Nothing about a particular model is written into the script, which is what makes a loop over several models possible.
- **One line per problem is written at once.** The file is opened in append mode and each answer is written as soon as it arrives. `handle.flush()` pushes the line to disk immediately. Collecting all answers in a list and writing them at the end would lose everything in a crash at problem 160.
- **The run can resume.** Before the loop starts, the script collects the `task_id` values already in the output file and skips them. If the run stops for any reason, the same command continues where it left off. For 164 small problems this is a convenience. For a benchmark that takes hours or costs money per request, it is a necessity.
- **The raw answer is kept next to the extracted code.** If the extraction rule turns out to be wrong, it can be fixed and applied again without asking the model. Model output is the expensive part of a benchmark, so it should never be thrown away.
- **`or ""` guards against an empty reply.** A server can return `null` as the content. The empty answer then simply fails the tests.

At this point the model's part is over. Everything that follows works from `samples.jsonl` and never contacts the model again.

## Step 8: all problems, the evaluate stage

[`08-evaluate.py`](https://github.com/SaeedTaghavi/ai-projects/blob/main/04-running-a-benchmark/08-evaluate.py) reads `samples.jsonl` and judges every answer with the code of steps 5 and 6. Three parts of it are new.

**One file per answer.** For each sample the script writes the model's code to `candidates/`, for Pyright, and the same code with the tests attached to `programs/`, for execution. A `task_id` contains a slash, which cannot be part of a file name, so `HumanEval/2` becomes `HumanEval_2.py`. The files stay on disk after the run, so any single result can be inspected or run again by hand. A benchmark that only keeps its final number cannot be debugged.

**Pyright once, for the whole folder.** Starting Pyright 164 times would work, but each start costs a second or two. Pointed at a folder with `-p`, it checks every file in one go and returns a single list of findings, each naming its file:

```python title="08-evaluate.py, Pyright on a folder"
completed = subprocess.run(
    [sys.executable, "-m", "pyright", "--outputjson", "-p", str(folder)],
    capture_output=True,
    text=True,
    errors="replace",
)
report = json.loads(completed.stdout)
errors = collections.defaultdict(list)
for diagnostic in report["generalDiagnostics"]:
    if diagnostic["severity"] == "error" and diagnostic.get("rule"):
        errors[pathlib.Path(diagnostic["file"]).stem].append(diagnostic)
```

**Counting.** Every answer now has two verdicts, and the summary counts the four combinations:

```python title="08-evaluate.py, the table"
table = collections.Counter()
for result in results:
    passed = result["outcome"] == "passed"
    flagged = bool(result["pyright_errors"])
    table[(passed, flagged)] += 1
```

A `Counter` is a dictionary that starts every key at zero. The key is a pair of two booleans, so there are exactly four possible keys.

### The scoring image

This stage executes code that a language model wrote and nobody has read. Nearly always that is a harmless ten-line function. But a benchmark runs hundreds of them, and nothing prevents one from deleting files or opening a network connection. The authors of HumanEval ship their evaluator with the execution line commented out for exactly this reason. So the stage runs in a throwaway container, and Pyright has to be inside the image before the network is cut:

```dockerfile title="Dockerfile"
FROM python:3.12-slim
ENV PYRIGHT_PYTHON_IGNORE_WARNINGS=1
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pyright==1.1.414 && pyright --version
WORKDIR /work
```

Three lines in it are there for reasons that are not obvious:

- **`pyright==1.1.414`** pins the version. A newer Pyright may report different errors on the same code, and a benchmark number without a tool version cannot be reproduced.
- **`&& pyright --version`** looks useless but is essential. The Python package is only a small wrapper. The real Pyright is a Node.js program that the wrapper downloads the first time it runs. Running it once during the build puts that download into the image.
- **`libatomic1`** is a system library that the downloaded Node.js binary needs and the slim Python image does not include. Without it the build stops with `error while loading shared libraries: libatomic.so.1`. I found this the usual way, by hitting the error.

```bash
docker build -t benchmark-eval .

docker run --rm --network none --memory 4g -v "$PWD":/work benchmark-eval \
  python 08-evaluate.py runs/qwen2.5-coder-7b-instruct --allow-exec
```

- `--network none` removes all network access.
- `--memory 4g` caps what a runaway program can allocate.
- `-v "$PWD":/work` exposes only the project folder, so results can be written back and nothing else on the machine is visible.
- `--rm` deletes the container when it finishes.

The script refuses to start without `--allow-exec`. That flag does nothing technical. It is there so that nobody runs model-written code on the host by accident.

## Step 9: one command for several models

Two commands per model, one of them with four Docker options, are easy to forget. [`run.sh`](https://github.com/SaeedTaghavi/ai-projects/blob/main/04-running-a-benchmark/run.sh) holds them:

```bash title="run.sh, the loop"
for model in "${MODELS[@]}"; do
  # A model name can contain ':' and '/', which do not belong in a folder name.
  run_dir="runs/$(echo "$model" | tr ':/' '--')"

  python3 07-generate.py "$model" "$run_dir/samples.jsonl"

  docker run --rm --network none --memory 4g -v "$PWD":/work "$IMAGE" \
    python 08-evaluate.py "$run_dir" --allow-exec | tee "$run_dir/summary.txt"
done
```

Before the loop, the script checks that Ollama answers and builds the scoring image if it does not exist yet.

```bash
bash run.sh                              # the three default models
bash run.sh qwen2.5-coder:7b-instruct    # one model
```

A finished run for one model ends like this:

```text
Model: qwen2.5-coder:7b-instruct
Tests passed: 144 of 164

                Pyright clean  Pyright error
tests passed              137              7
tests failed               17              3

Failures by outcome:
  AssertionError        17
  NameError              1
  IndexError             1
  ImportError            1
```

Each model gets its own folder under `runs/`:

| Item | Written by | Content |
|---|---|---|
| `samples.jsonl` | `07-generate.py` | One line per problem: the raw answer, the extracted code, token counts |
| `candidates/` | `08-evaluate.py` | The model's code per problem, without tests |
| `programs/` | `08-evaluate.py` | The same code with the hidden tests attached |
| `results.jsonl` | `08-evaluate.py` | One line per problem: the test outcome and the Pyright errors |
| `summary.txt` | `run.sh` | The printed summary |

`samples.jsonl` is the only file that costs GPU time. The rest can be rebuilt from it in under a minute. With temperature 0 the numbers repeat exactly from run to run on the same machine. I ran the 7B model twice, with two versions of the scripts, and got the same result both times.

## Summary

That is the whole machine. A dataset file, one instruction, an HTTP request, a regular expression, and a subprocess with a timeout. Everything a benchmark framework adds on top of this is convenience: more datasets, more model providers, parallel runs. The five steps underneath stay the same. The details that mattered in practice:

- keep the model's raw answers, because they are the expensive part;
- treat extraction as a place where scores are silently lost;
- run model-written code in a container without network, and keep that stage separate from the one that talks to the model;
- pin the version of every tool that judges, and write its settings to a file.

To run it yourself, the [project folder](https://github.com/SaeedTaghavi/ai-projects/tree/main/04-running-a-benchmark) has the scripts, the notebook, and a README with the setup from the first command to the last.

## Further reading

**The original benchmark.** HumanEval was introduced together with OpenAI's Codex model in [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374). The data and the reference evaluator are in the [human-eval repository](https://github.com/openai/human-eval). Reading its `execution.py` next to `08-evaluate.py` is a good exercise, because both solve the same problem of running untrusted code.

**HumanEval+.** The original tests are thin. Problem 2 in this post is judged by three assertions, and a wrong function can pass three assertions by luck. [HumanEval+](https://arxiv.org/abs/2305.01210) keeps the same 164 problems and prompts and replaces the tests with far larger ones, so answers that only look correct start to fail. The dataset is on Hugging Face as [evalplus/humanevalplus](https://huggingface.co/datasets/evalplus/humanevalplus), with the same five fields used in this post, which means the generate stage works on it unchanged. The scoring stage needs two small additions: the file comes as Parquet and has to be converted to JSON Lines, and the tests import `numpy`, so that package must be added to the scoring image.

**BaxBench.** HumanEval asks for one function. [BaxBench](https://baxbench.com) asks for a complete backend server, described by an API specification, and judges it by sending real HTTP requests to it. It also attacks the server with known exploits, so an answer can be functionally correct and still fail for being insecure. The five steps are the same as here, with a container started for every answer in place of a subprocess. Its harness can talk to a local OpenAI-compatible server, so it runs against the same Ollama setup used in this post. The paper is [BaxBench: Can LLMs Generate Correct and Secure Backends?](https://arxiv.org/abs/2502.11844) and the code is in the [baxbench repository](https://github.com/logic-star-ai/baxbench).
