---
date:
  created: 2026-12-06
categories:
  - Engineering
slug: ticket-routing-api
description: "A fine-tuned 3B model behind a FastAPI endpoint, and two load tests, a plain Python script and Locust, that show what one GPU lock does to waiting time."
cover: img/ticket-routing-api-cover.png
tags:
  - LLM
  - FastAPI
  - Locust
  - Python
  - Testing
---

# Serving a fine-tuned model: a ticket-routing API and its load test

A fine-tuned model that only runs inside an evaluation script is an experiment. To be used, it has to answer requests. This post takes the ticket router from an [earlier post](llm-fine-tuning-ticket-routing.md), puts it behind an HTTP endpoint with FastAPI, and then measures what happens when several clients call it at once, first with a short script in plain Python and then with Locust.

<!-- more -->

The service is one file of about a hundred lines. Most of this post is about three decisions inside it: load the model once, let one request at a time use the GPU, and report the model's time separately from the client's waiting time. The load test then shows what the second decision costs.

```mermaid
flowchart LR
    c1["client"] --> api
    c2["client"] --> api
    c3["client"] --> api
    api["FastAPI<br/>POST /route"] --> lock(["lock<br/>one at a time"])
    lock --> model["Qwen2.5-3B in 4 bits<br/>+ LoRA adapter<br/>on the GPU"]
```

All the files are in the [`0301-routing-api`](https://github.com/SaeedTaghavi/ai-projects/tree/main/03-ticket-routing-qlora/0301-routing-api) folder, inside the project of the fine-tuning post. The machine is a Windows PC with WSL 2 and an RTX 4070 with 12 GB of VRAM.

## Where we start

The fine-tuning project left three things on disk that the service needs:

- `common.py`, with the system prompt, the lists of allowed labels and the function `parse_answer` that turns the model's text into three labels;
- `train.py`, with the function `load_4bit` that loads Qwen2.5-3B-Instruct quantized to 4 bits;
- `runs/n3000/adapter`, the LoRA adapter trained on 3,000 tickets, a folder of about 120 MB.

The project also has a notebook, `walkthrough.ipynb`, that follows one ticket through this code. Its section 8 ends with a function `ask` that takes a ticket and returns the model's answer. The service is that function behind a web address.

## Step 1: the contract

Before any code, it helps to write down what goes in and what comes out.

```
POST /route
{"subject": "Invoice charged twice", "body": "My card was charged twice this month."}
```

The answer has six fields:

| Field | Meaning |
|---|---|
| `type`, `queue`, `priority` | The three labels, or `null` for a label the model invented or left out |
| `valid` | `true` when all three labels are from the allowed lists |
| `raw_answer` | The text the model wrote, before parsing |
| `latency_ms` | The time the model needed for this ticket |

Two of these fields exist because the model is not a classifier. A classifier can only answer with a label it knows. A language model writes text, and the text can be broken JSON or a label that does not exist. So the service does not fail in that case. It returns `null` and `valid: false`, and the caller decides what to do, for example send the ticket to a person. `raw_answer` is there for the day somebody has to find out why.

A second endpoint, `GET /health`, says whether the model is loaded.

## Step 2: the environment

The service runs in the virtual environment of the fine-tuning project, which already holds PyTorch, Transformers and PEFT. Two packages come on top:

```bash
cd ai-projects/03-ticket-routing-qlora
source .venv/bin/activate
cd 0301-routing-api
python -m pip install -r requirements.txt
```

`requirements.txt` has two lines:

```
fastapi==0.165.2
uvicorn==0.55.0
```

FastAPI is the framework in which the endpoints are written. Uvicorn is the server that listens on a port and hands each HTTP request to FastAPI.

## Step 3: reusing the project's code

The prompt and the parser must be the same in the service as in the evaluation. If the service built its prompt slightly differently, the accuracy measured on the test set would say nothing about the service. The safest way to keep them the same is not to copy them. `serve.py` imports them from the folder above:

```python
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from common import BASE_MODEL, FIELDS, RUNS, parse_answer, prompt_messages  # noqa: E402
from train import load_4bit  # noqa: E402

ADAPTER = Path(os.environ.get("ROUTER_ADAPTER", RUNS / "n3000" / "adapter")).resolve()
```

The first two lines add the project folder to the places where Python looks for modules. The last line chooses the adapter: the one trained on 3,000 tickets, unless the environment variable `ROUTER_ADAPTER` names another folder.

This reuse has a price. `train.py` is a training script, and importing it also imports the training libraries. The service never trains, but it needs them installed. That is acceptable on a development machine and is the first thing to clean up before the service goes into a container.

## Step 4: the shapes of a request and an answer

FastAPI describes data with Pydantic classes. A class lists the fields and their types, and FastAPI checks every request against it before the endpoint runs.

```python
class Ticket(BaseModel):
    subject: str = Field(default="", max_length=500)
    body: str = Field(min_length=1, max_length=20000)

    @field_validator("body")
    @classmethod
    def body_has_text(cls, value):
        if not value.strip():
            raise ValueError("body must contain text")
        return value


class Routing(BaseModel):
    type: str | None
    queue: str | None
    priority: str | None
    valid: bool
    raw_answer: str
    latency_ms: int
```

A ticket may come without a subject, as many tickets in the dataset do. It may not come without a body. `min_length=1` rejects an empty string, and the validator rejects a body of spaces only. In both cases FastAPI answers with status 422 and a message that names the field, and the model is never called.

The upper limits keep one huge request from filling the GPU. The prompt builder of the project cuts the body at 1,500 characters anyway, so a long ticket is shortened, not refused.

`Routing` is the contract of step 1 written as a class. `str | None` means a label is either text or `null`.

## Step 5: loading the model once

Loading the model takes some tens of seconds. Generating an answer takes one or two. So the model must be loaded when the server starts, and stay in GPU memory between requests. FastAPI has a hook for this, called the lifespan: a function whose first half runs before the first request and whose second half runs at shutdown.

```python
state = {}


@asynccontextmanager
async def lifespan(app):
    if not ADAPTER.is_dir():
        raise RuntimeError(f"no adapter at {ADAPTER}; train one with ../train.py or set ROUTER_ADAPTER")
    t0 = time.perf_counter()
    state["tokenizer"] = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = PeftModel.from_pretrained(load_4bit(BASE_MODEL), str(ADAPTER))
    model.eval()
    state["model"] = model
    print(f"loaded {BASE_MODEL} with {ADAPTER} in {time.perf_counter() - t0:.0f} s")
    yield
    state.clear()


app = FastAPI(title="Ticket routing", lifespan=lifespan)
```

Everything before `yield` is start-up. The check on the adapter folder comes first, so that a wrong path stops the server at once with a clear message, not after a minute of loading. Then come the tokenizer, the base model in 4 bits, and the adapter on top of it. `model.eval()` switches off dropout, which belongs to training.

The tokenizer and the model go into the dictionary `state`, where the endpoints find them.

## Step 6: the endpoint

This is the function `ask` from the notebook, with three additions: a lock, a clock, and a typed answer.

```python
gpu = threading.Lock()


@app.post("/route")
def route(ticket: Ticket) -> Routing:
    tokenizer, model = state["tokenizer"], state["model"]
    row = {"subject": ticket.subject, "body": ticket.body}
    text = tokenizer.apply_chat_template(prompt_messages(row), tokenize=False, add_generation_prompt=True)

    with gpu:
        t0 = time.perf_counter()
        enc = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        latency_ms = round(1000 * (time.perf_counter() - t0))
    answer = tokenizer.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True)

    parsed, _ = parse_answer(answer)
    labels = parsed or dict.fromkeys(FIELDS)
    return Routing(
        **labels,
        valid=all(labels[f] for f in FIELDS),
        raw_answer=answer,
        latency_ms=latency_ms,
    )
```

Line by line:

- **The prompt.** `prompt_messages` builds the system message and the user message, and the chat template of the tokenizer writes them as one string that ends with an open assistant turn. The model continues from there.
- **Generation.** `do_sample=False` is greedy decoding: the same ticket gets the same answer every time. `max_new_tokens=64` is a ceiling. The JSON needs about 25 tokens.
- **Cutting the prompt off.** The output of `generate` holds the prompt followed by the new tokens. The slice keeps only the new ones.
- **Parsing.** `parse_answer` finds the first `{...}` in the text, reads it as JSON, and replaces every label that is not in the allowed lists by `None`. When there is no JSON at all it returns `None`, and `dict.fromkeys(FIELDS)` then gives three empty labels.

### The lock

A web server handles several requests at the same time. A GPU that is generating an answer should not be given a second generation in the middle of the first: the model is not built for concurrent calls from several threads, and one GPU would not finish two answers faster than one after the other.

`threading.Lock` is the smallest tool that enforces this. The line `with gpu:` lets one request in. Every other request waits at that line until the one inside leaves.

Two details make this work:

- The endpoint is written with `def`, not `async def`. FastAPI runs a plain `def` endpoint in a pool of worker threads, so a request that waits for the lock, or works on the GPU, does not block the server itself. `/health` still answers while a ticket is being routed.
- The clock starts inside the lock. `latency_ms` is therefore the time the model worked on this ticket, without the time the request stood in line. The difference between the two is what the load test is about.

### The health endpoint

```python
@app.get("/health")
def health():
    return {
        "status": "ok",
        "base_model": BASE_MODEL,
        "adapter": str(ADAPTER),
        "gpu_memory_gb": round(torch.cuda.memory_allocated() / 2**30, 2),
    }
```

It does not take the lock and does not touch the model. It answers as soon as start-up is over, which makes it the right thing to ask "is the service ready?".

## Step 7: running it and calling it

```bash
python -m uvicorn serve:app --host 127.0.0.1 --port 8000
```

`serve:app` means: the object `app` in the file `serve.py`. The address `127.0.0.1` makes the service reachable from this machine only. It has no authentication, so it should not listen on the network.

I write `python -m uvicorn` and not just `uvicorn` on purpose. My first attempt with the short form failed with `ModuleNotFoundError: No module named 'peft'`, although PEFT was installed. The first line of the traceback showed why: the shell had started a `uvicorn` that lives outside the virtual environment, with a Python that cannot see the environment's packages. `python -m uvicorn` always runs Uvicorn with the Python that is active.

The server is ready when it prints a line that starts with `loaded Qwen/Qwen2.5-3B-Instruct`. From a second terminal:

```bash
curl -s http://127.0.0.1:8000/health
```

```json
{"status":"ok","base_model":"Qwen/Qwen2.5-3B-Instruct","adapter":"/mnt/d/ai-projects/03-ticket-routing-qlora/runs/n3000/adapter","gpu_memory_gb":2.03}
```

The model with its adapter takes 2 GB of GPU memory. Now a ticket. I use one from the test set, so that the right answer is known: `Request`, `Billing and Payments`, `medium`.

```bash
curl -s http://127.0.0.1:8000/route \
  -H "Content-Type: application/json" \
  -d '{"subject": "Available Options for Annual Subscription Payments", "body": "Could you please list the available payment methods for annual subscriptions?"}'
```

```json
{"type":"Request","queue":"Billing and Payments","priority":"medium","valid":true,"raw_answer":"{\"type\": \"Request\", \"queue\": \"Billing and Payments\", \"priority\": \"medium\"}","latency_ms":2136}
```

All three labels are right, and they are the same labels the evaluation script recorded for this ticket. The ticket travelled over HTTP and still went through the same prompt and the same parser.

FastAPI also builds a page at `http://127.0.0.1:8000/docs` from the two Pydantic classes, with a form in which a ticket can be typed and sent.

The 2,136 ms belong to the very first request after start-up, which is slower than the ones that follow. How fast the service really is, and what happens with more than one client, is a question for a load test.

## Step 8: a load test in plain Python

A load test needs three things: many requests, a way to send several at the same time, and a clock. Python's standard library has all three. `load_test.py` needs no installation.

The requests are real tickets, the first 24 of the test set:

```python
def read_tickets(n):
    with open(TICKETS, encoding="utf-8") as handle:
        rows = [json.loads(line) for _, line in zip(range(n), handle)]
    return [{"subject": r.get("subject") or "", "body": r["body"]} for r in rows]
```

Using real tickets matters. Tickets differ in length, and the time a model needs depends on the length of its input. Sending the same short ticket 24 times would measure a best case.

One function sends one ticket and measures how long the client waited:

```python
def send(url, ticket):
    request = urllib.request.Request(
        f"{url}/route",
        data=json.dumps(ticket).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            answer = json.loads(response.read())
    except Exception as error:
        return {"error": repr(error), "client_ms": 1000 * (time.perf_counter() - t0)}
    answer["client_ms"] = 1000 * (time.perf_counter() - t0)
    return answer
```

The answer of the service already holds `latency_ms`, the model's time. The function adds `client_ms`, the time from sending the request to having the answer. So every answer carries both clocks. A request that fails is kept too, with its error, because a load test that silently drops failures reports a service that is faster than the real one.

Concurrency comes from a thread pool. With `max_workers=4`, four tickets are on their way at any moment, and a new one is sent as soon as an answer returns:

```python
for level in args.levels:
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=level) as pool:
        answers = list(pool.map(lambda ticket: send(args.url, ticket), tickets))
    seconds = time.perf_counter() - t0
```

The levels are 1, 2, 4 and 8 clients. For each level the script prints the tickets per second, the median of both clocks, the longest wait, and how many answers were valid.

### The prediction

It is worth writing down what to expect before running the test. With the lock of step 6:

- the model's time per ticket should not depend on the number of clients;
- the client's waiting time should grow in proportion to the number of clients;
- the tickets per second should not grow at all.

### The result

```
$ python3 load_test.py
first request: model 1472 ms, client 1486 ms

clients  tickets  tickets/s  model ms  client ms  max client ms  valid  failed
      1       24       0.65      1498       1499           1874     24       0
      2       24       0.66      1483       2980           3415     24       0
      4       24       0.68      1452       5817           6426     24       0
      8       24       0.68      1442      11514          12385     24       0
```

| Clients | Model time | Client time | Client time, relative | Tickets per second |
|---:|---:|---:|---:|---:|
| 1 | 1,498 ms | 1,499 ms | 1.0 | 0.65 |
| 2 | 1,483 ms | 2,980 ms | 2.0 | 0.66 |
| 4 | 1,452 ms | 5,817 ms | 3.9 | 0.68 |
| 8 | 1,442 ms | 11,514 ms | 7.7 | 0.68 |

All three predictions hold.

- The model needs about 1.5 seconds for a ticket, whatever the load.
- With one client, the two clocks agree to the millisecond: HTTP, validation and parsing cost nothing next to the model. With eight clients, a client waits 11.5 seconds, of which 10 are spent in line.
- The service routes about 0.67 tickets per second, or 40 per minute, and more clients do not change that number. It is simply one divided by 1.5 seconds.

All 96 answers had three valid labels, and no request failed.

The lock does what it should, and it is also the bottleneck. More clients only make the line longer.

## Step 9: the same test with Locust

The script answers one question with one table. [Locust](https://locust.io) is a load-testing tool that does more: it starts simulated users one by one, keeps them running for as long as you like, and reports requests per second and the distribution of response times while the test runs, in a web page.

```bash
python -m pip install -r requirements-dev.txt     # locust==2.48.0
```

A Locust test is a Python file that describes one user. Locust then runs as many copies of that user as you ask for.

```python
with open(TICKETS_FILE, encoding="utf-8") as handle:
    TICKETS = [json.loads(line) for line in handle]
# All users draw from one endless stream, so they send different tickets.
STREAM = itertools.cycle({"subject": t.get("subject") or "", "body": t["body"]} for t in TICKETS)


class TicketSender(HttpUser):
    wait_time = constant(0)

    @task
    def route_ticket(self):
        with self.client.post("/route", json=next(STREAM), catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"status {response.status_code}")
                return
            answer = response.json()
            if not answer["valid"]:
                response.failure("answer without three valid labels")
            self.environment.events.request.fire(
                request_type="MODEL",
                name="generation",
                response_time=answer["latency_ms"],
                response_length=0,
                exception=None,
                context={},
            )
```

- **`HttpUser`** is a simulated user with an HTTP client.
- **`@task`** marks what the user does, again and again: take the next ticket from the stream and post it.
- **`wait_time = constant(0)`** means the user sends the next ticket as soon as the previous answer arrives. This is the same behaviour as the thread pool of step 8.
- **`catch_response=True`** lets the test decide what a failure is. For Locust, any answer with status 200 is a success. For this service, an answer without three valid labels is a failure too, and the test says so.

The last block is the part Locust does not do by itself. Locust measures the time a user waited. It cannot know how much of that was the model, but the service says so in `latency_ms`. `events.request.fire` hands that number to Locust as a second kind of request, so it gets its own row in the statistics.

Start it with the address of the service:

```bash
python -m locust --host http://127.0.0.1:8000
```

Then open `http://localhost:8089`, ask for 8 users that start at a rate of 1 per second, and press Start.

<figure markdown="span">
  ![The statistics table of Locust with 8 users: the row POST /route has a median of 12,000 ms, the row MODEL generation a median of 1,500 ms, both with 30 requests and no failures](img/ticket-routing-api-locust.png){ loading=lazy }
  <figcaption>Locust with 8 users. A user waits 12 seconds for an answer that the model produces in 1.5.</figcaption>
</figure>

The two rows are the two clocks of step 8, and they show the same numbers: a median of 12,000 ms for the client and 1,500 ms for the model, against 11,514 ms and 1,442 ms from the script. Two independent tools agree.

The smallest value in the `/route` row, 1,712 ms, is the first request. At that moment only one user existed and nobody stood in line.

### A trap in my own test

The header of the page says `RPS 1.4`. The service does 0.7 requests per second, as the column `Current RPS` of the `/route` row shows. The header counts both rows, and since I report the model's time as a second request, every ticket is counted twice. The row `Aggregated` mixes the two rows in the same way and means nothing here.

I kept the second row, because the gap between the rows is the result of the test. The price is that the totals of the page must be ignored. A custom metric in a tool that knows only requests is always a little bit of a lie, and it is better to know where.

### Which of the two

| | `load_test.py` | Locust |
|---|---|---|
| Installation | none | one package |
| Output | one table in the terminal | live web page, charts, CSV files |
| Shape of the load | fixed batches at fixed levels | users ramp up, test runs as long as you want |
| Good for | a quick check after a change | watching a service under changing load |

For this service, both give the same answer. The script is what I would run after every change to `serve.py`. Locust is what I would use to see how a service behaves over ten minutes, or while the number of users rises.

## What the numbers say

The service works, and it is slow in a specific way. It cannot do more than 0.67 tickets per second, and it uses a fraction of what the GPU can do.

The evaluation script of the fine-tuning project gives a hint of how large that fraction is. It ran the same model with the same adapter over 500 test tickets in 131 seconds, which is 0.26 seconds per ticket, or 3.8 tickets per second. The only difference is that it sends the tickets to the model in batches of 16. A GPU processes 16 prompts side by side in little more time than one.

So the next version of the service should not make requests wait for each other. It should collect the requests that arrive within a few milliseconds and give them to the model as one batch. From the numbers above I expect a gain of five to six times with many clients. That is an estimate from a different script, measured under Windows and not under WSL, and it stays an estimate until the service itself has been measured.

Two more limits, to be honest about what this is:

- **It is a demonstration of serving, not a router to rely on.** On the 500 test tickets the adapter gets the type right for 81.6 % of the tickets, the queue for 42.2 %, and all three labels for 18.8 %. The labels of the dataset are noisy, and the fine-tuning post explains why.
- **It has no authentication and no limit on the number of waiting requests.** A real deployment needs both.

## Summary

Serving a fine-tuned model took one file. The parts that mattered:

- import the prompt and the parser from the code that was evaluated, so the service is the thing that was measured;
- load the model once, at start-up, and check its inputs before loading;
- decide what happens when two requests arrive together, here with a lock;
- measure the model's time inside the service and report it, so that a load test can tell working from waiting;
- write down the expected result of a load test before running it.

To run it yourself, the [project folder](https://github.com/SaeedTaghavi/ai-projects/tree/main/03-ticket-routing-qlora/0301-routing-api) has the service, both load tests and a README with the setup.

## Further reading

**FastAPI.** The [FastAPI documentation](https://fastapi.tiangolo.com) explains the two features this service leans on: the lifespan function for work at start-up, and the rule that a plain `def` endpoint runs in a thread pool while an `async def` endpoint runs on the event loop.

**Locust.** The [Locust documentation](https://docs.locust.io) covers what this post did not use: running without the web page, shapes of load that change over time, and spreading the simulated users over several machines.

**The model behind the service.** The [fine-tuning post](llm-fine-tuning-ticket-routing.md) describes the data, the leak in it, the training and the results. The notebook `walkthrough.ipynb` in the [project folder](https://github.com/SaeedTaghavi/ai-projects/tree/main/03-ticket-routing-qlora) follows one ticket through that code, one step per cell.
