# Benchmarking inference serving

`specforge benchmark` measures an SGLang server on one or more tasks and
reports output throughput, acceptance length, and, for scored tasks, accuracy.
It can measure a server you already started, or launch one server per
speculative-decoding configuration and sweep a matrix.

## Quick start

Measure a running server:

```bash
specforge benchmark \
  --model Qwen/Qwen3-8B \
  --base-url http://127.0.0.1:30000 \
  --task gsm8k:200 --task mtbench \
  --concurrency 16
```

Sweep target-only and speculative configurations from a config file (see
`examples/benchmarks/eagle3_matrix.yaml` for EAGLE3 and
`examples/benchmarks/dflash_matrix.yaml` for DFlash/DFlash2/DSpark):

```bash
specforge benchmark --config examples/benchmarks/eagle3_matrix.yaml
specforge benchmark --config examples/benchmarks/dflash_matrix.yaml \
  draft_model=/path/to/exported-dflash-draft
```

Every run prints a summary table and writes a JSON report to
`output.dir/<output.name>_<timestamp>.json`.

```text
config              task            samples  failed     tokens      tok/s  accept_macro  accept_micro   accuracy
----------------------------------------------------------------------------------------------------------------
baseline            gsm8k               200       0      61234      812.3             -             -      92.5%
eagle3-s3-k1-d4     gsm8k               200       0      61102     2154.7         3.485         3.412      92.0%
```

## Configuration

A benchmark is one validated config. Load it from YAML or JSON with `--config`,
set the common fields with flags, and adjust anything else with dotted
`section.field=value` overrides; later sources win in that order.

```yaml
model: meta-llama/Llama-3.1-8B-Instruct
draft_model: /path/to/exported-draft

tasks:
  - name: mtbench
  - name: gsm8k
    num_samples: 200
  - name: ceval
    num_samples: 50
    subset: [accountant, law]

server:
  launch: true
  base_url: http://127.0.0.1:30000
  args: [--tp-size, "1", --mem-fraction-static, "0.8", --attention-backend, fa3]

matrix:
  - {label: baseline}
  - {steps: 3, topk: 1, draft_tokens: 4}
  - {steps: 5, topk: 4, draft_tokens: 8, batch_size: 8}

sampling:
  temperature: 0.0
  max_new_tokens: 2048

concurrency: 1
output:
  dir: ./benchmark_results
  name: llama3.1-8b-eagle3
```

| Section | Fields |
| --- | --- |
| top level | `model` (tokenizer, chat template, served model), `draft_model`, `concurrency`, `warmup`, `enable_thinking`, `trust_remote_code`, `seed`, `plugins` |
| `tasks[]` | `name`, `num_samples`, `subset`, `max_new_tokens`, `path` (for `jsonl` / file-backed tasks), `options` (task-specific kwargs) |
| `server` | `base_url`, `launch`, `launch_timeout_seconds`, `request_timeout_seconds`, `args` (verbatim `sglang.launch_server` flags), `env` |
| `matrix[]` | `label`, `batch_size`, `algorithm` (`EAGLE`, `EAGLE3`, `DFLASH`, `DSPARK`), `draft_model` (per-entry override), `steps`, `topk`, `draft_tokens` (EAGLE-family), `block_size` (DFlash/DSpark), `args` (per-entry SGLang flags); an entry without `algorithm`/`steps` is the target-only baseline |
| `sampling` | `temperature`, `top_p`, `top_k` (default `-1`, disabled; `1` is greedy at any temperature), `max_new_tokens` (global override replacing each task's default when set; per-task `tasks[].max_new_tokens` still wins) |
| `output` | `dir`, `name` |

`matrix` requires `server.launch: true` (setting `matrix` with `server.launch: false`
is rejected). A running server is measured as-is and its rows are labeled `server`;
the benchmark never changes a server it did not start.

On the command line, `--task NAME[:N[:SUBSET,...]]` is repeatable and replaces
the file's task list, so `--task ceval:50:accountant,law` is the same as the
YAML entry above. `--list-tasks` prints the registry.

## Tasks

| Task | Dataset | Scored |
| --- | --- | --- |
| `gsm8k` | openai/gsm8k test | final number |
| `math500` | HuggingFaceH4/MATH-500 | boxed answer |
| `aime` | Maxwell-Jia/AIME_2024 (32k-token cap) | integer answer |
| `humaneval` | openai/openai_humaneval | runs the unit tests |
| `mbpp` | google-research-datasets/mbpp sanitized | runs the asserts |
| `ceval` | ceval/ceval-exam test, `subset` = subjects | choice letter |
| `mmlu` | cais/mmlu test, `subset` = HF config names | choice letter |
| `gpqa` | Idavidrein/gpqa main, seeded choice order | choice letter |
| `mmstar` | Lin-Chen/MMStar val (image input) | choice letter |
| `mtbench` | HuggingFaceH4/mt_bench_prompts, two turns | no |
| `simpleqa` | basicv8vc/SimpleQA | no |
| `financeqa` | AfterQuery/FinanceQA | no |
| `livecodebench` | livecodebench/code_generation | no |
| `jsonl` | local `.jsonl` file (`path`, single-turn or multi-turn) | no |

Prompts are rendered client-side with the target tokenizer's chat template and
sent to `/generate`, the endpoint that returns speculative-decoding telemetry.
Multi-turn tasks replay each assistant reply into the next turn. `mmstar` emits
multimodal `{"type": "image"}` content blocks for vision-language chat templates
and passes the image path as `image_data`.

### Benchmarking a local JSONL file

Use `name: jsonl` with `path` to benchmark local single-turn prompts (`prompt`,
`question`, `text`), user turn lists (`turns`), or OpenAI / ShareGPT multi-turn
conversations (`messages` or `conversations`):

```yaml
tasks:
  - name: jsonl
    path: /path/to/conversations.jsonl
    num_samples: 100
    options:
      history_mode: auto  # auto | recorded | live
```

With `history_mode: auto` (default), rows containing recorded `assistant` or
`tool` turns replay the recorded message prefix before each assistant turn
(preserving multi-turn and tool-call context); rows with only `user` turns
(or `history_mode: live`) feed the model's live replies into subsequent turns.

### Adding a task

Subclass `BenchmarkTask`, yield `Sample` objects from `load`, optionally
implement `score`, and register the class. Built-in tasks live in
`specforge/benchmarks/tasks/`; external ones are imported through `plugins`.

```python
from specforge.benchmarks.tasks import TASKS, BenchmarkTask, Sample
from specforge.benchmarks.tasks.answers import extract_final_number, numbers_equal

@TASKS.register
class MyMathTask(BenchmarkTask):
    name = "mymath"
    description = "in-house math set"
    max_new_tokens = 4096

    def load(self):
        for row in self.limit(load_my_rows()):
            yield Sample(turns=[row["question"]], label=row["answer"])

    def score(self, output, label):
        return numbers_equal(extract_final_number(output), label)
```

```yaml
plugins: [my_package.benchmarks]
tasks:
  - name: mymath
```

## Metrics

- **tok/s** is output tokens divided by the wall-clock time of the timed phase.
  With `warmup: true` (the default) one concurrency-sized batch runs first,
  untimed, and the prefix cache is flushed before measuring.
- **accept_macro** is the request-level mean acceptance length: the unweighted
  average of each `/generate` request's mean acceptance length (`mean_i(tau_i)`)
  across requests that underwent at least one verification (for multi-turn
  tasks, each generation turn is one request).
- **accept_micro** is the step-level mean acceptance length: total accepted
  length divided by total verification rounds (`sum_i(L_i) / sum_i(R_i)` =
  `sum_i(R_i * tau_i) / sum_i(R_i)`) across requests with `spec_verify_ct > 0`.
  Both fields are blank when the server reports no speculation.
- **accuracy** is the fraction of scored samples the task marked correct.
- **failed** counts samples whose request errored or timed out. They are left
  out of tokens, acceptance and accuracy, so a row with failures describes only
  the samples that succeeded. The report is still written and the command
  exits with status 1.

## Greedy draft with a sampled target

With the bundled SGLang and `server.launch: true`, pass `--greedy-draft` (YAML
`greedy_draft: true`) to choose the highest-scoring candidate at each DFlash2
selector step or the highest corrected logit at each DSpark Markov step.
The default is off. Plain DFlash already drafts greedily. Other algorithms in
a mixed matrix keep their existing behavior.

For example, append `--greedy-draft --save-spec-details sampling.temperature=1.0`
to a benchmark invocation. Target temperature, top-k and top-p are unchanged.
The verifier treats the proposal as a point mass. The recorded `q` remains
the pre-argmax softmax confidence. The benchmark tags the affected report
configurations and JSONL records with `greedy_draft: true`.

For an external server, set `SGLANG_SPEC_GREEDY_DRAFT=1` at server startup
instead of passing the benchmark flag. Add `SGLANG_SPEC_TRACE=1` on the server
for `--save-spec-details`. The DSpark-only `SGLANG_DSPARK_USE_GREEDY_DRAFT=1`
also supports tracing. DSpark tracing requires static verification and the
standard Markov walk without the int8 optimization.

## Per-position probabilities and acceptance

Add `--save-spec-details` (YAML `save_spec_details: true`) to write a
same-stem JSONL next to the JSON report. Use the bundled SGLang with
`server.launch: true`, or start it with `SGLANG_SPEC_TRACE=1`. Supported
configurations are static EAGLE3.1 chains (`EAGLE3`, `topk: 1`), DFlash
and DFlash2 (`DFLASH`), and DSpark (`DSPARK`). For seven proposals use
EAGLE3 steps 7 and draft_tokens 8, DFlash block_size 8, or DSpark block_size 7.

- Each `request` line identifies the configuration, task, zero-based sample
  and turn. `output_ids` contains the complete generated sequence, excluding
  the prompt. `prefill_token_id` is its first token, or null for empty output.
- Each entry of `rounds` contains aligned `token_ids`, draft `q`,
  target `p`, and `accepted_length` excluding the bonus. Arrays start with
  the first proposal. Scores after a rejection condition on the proposed
  prefix and do not represent further acceptance decisions.
  The target token following the accepted prefix is `replacement_token_id`
  on rejection or `bonus_token_id` on full acceptance. This field is null
  if generation stopped before that token was emitted.
- `prefill_top_tokens` covers the first output token. Each round has a
  `target_top_tokens` list aligned with all proposed positions, plus
  `bonus_top_tokens` on full acceptance. Each position stores exactly 32
  `token_ids` and matching `probs`, highest probability first, even when one
  token already exceeds 0.99. These are full-vocabulary softmax probabilities
  after temperature scaling (unscaled for greedy), before top-k/top-p filtering.
  They are not renormalized over the 32 entries. If their sum is below the
  desired threshold, the required count is greater than 32.
- To analyze generated positions, start with prefill, then take the first
  `accepted_length` entries per round and the next entry for a replacement
  or the bonus distribution on full acceptance. Stop at the length of
  `output_ids` to account for truncated final rounds.
- Each task's `summary` gives `acceptance_rate` (fraction of rounds accepting
  through each position) and `conditional_acceptance_rate` (fraction among
  rounds accepting the preceding prefix, or null if none). Warmup, failed
  samples and target-only entries are excluded.

Greedy choices report softmax confidence before argmax. Sampled choices
use the sampling distribution. DFlash2 draft scores are normalized over
the selector candidates. Tracing adds GPU synchronization and can disable
graph optimizations. Leave it off for throughput measurements.

## Comparing results

Measure target-only and speculative decoding with the same target revision,
tokenizer and chat template, tasks, sampling parameters, output cap, hardware,
tensor parallelism, and concurrency. A matrix run guarantees this by
construction; for separately started servers, keep the config identical apart
from `server.base_url`.

## Safety

`humaneval` and `mbpp` execute model-generated Python in a subprocess with a
timeout. That isolates the benchmark from hangs, not from malicious code. Run
scored code tasks only in an isolated environment without credentials or
production data.
