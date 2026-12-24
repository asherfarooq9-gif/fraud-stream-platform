# fraud-stream-platform

Card payments must be checked for fraud while they happen, and a crash must not lose a payment or give it
two different answers. This project scores a payment stream with Kafka (Redpanda), Redis and XGBoost, and
its CI kills the running consumers and checks that every payment still gets exactly one effective decision. That promise holds while Redis is
working; the [outage gap](#limits) is measured below.

> **What is real and what is not.** The payment values come from a real, anonymised dataset
> ([OpenML 1597](https://www.openml.org/d/1597), ULB credit card fraud, two days in 2013).
> **Card ids are synthetic**: the dataset has none. They only feed the velocity rule (many payments on one
> card in a short time), and **no accuracy is claimed for that rule**. This is a portfolio project: it has
> no users and has never been deployed.

## Status

**What I ran:**

- Lint, type check, tests, a dependency security check, and a scan for secrets.
- The full stack in GitHub Actions: payments scored while consumers were killed and Redis was stopped, then a broken version that the check must catch.
- A check that the model results can be rebuilt from the raw data.

**What I did not run:**

- No deployment and no users.
- No broker failure. One Kafka broker and one Redis on one machine.
- The Redis outage gap is measured but not fixed: a payment sent again can get a second, different decision. See [Limits](#limits).

**What still needs real data or real keys:**

- Recent payment data with true outcomes. The data here is from 2013.
- Real card ids. The ones here are made up, so the velocity rule has no accuracy claim.

## Measured results

### Crash test

`docker compose --env-file .env.example up -d --build && uv run python scripts/e2e.py --report out/e2e.json` →
[`reports/e2e.json`](reports/e2e.json) (CI run 51455918248: GitHub Actions, 2 CPUs, all containers on one
machine; Linux only, because the script sends SIGKILL with `sudo`)

| Check | Result |
|---|---|
| Payments sent while consumers were being killed | 30,000, plus 1,000 of them sent twice |
| Consumers killed with SIGKILL, each restarted by Docker | 6 |
| Payments without a decision | **0** |
| Payments with two different decisions | **0** |
| Extra identical copies on the topic (allowed) | 1,000, all from the double sending |
| Stored messages then processed a second time on purpose | 58,000 (57,000 payments); **0** decisions changed |
| Corrupt messages of this run that reached the dead-letter topic | 25 of 25 |
| Decisions while Redis was stopped | 1,000 of 1,000, all marked `degraded` |
| Those 1,000 payments sent again after Redis returned | **1,000 got a second, different decision** (known gap, see [Limits](#limits)) |

"Effective" means that repeated copies are byte-identical, so a reader that keeps the first record per
`event_id` always gets the same answer. A random kill rarely lands in the short gap between "published" and
"committed". So the script also creates that state for every message: it moves the consumers' position back
to zero and lets them process everything again.

**Can this check fail?** CI runs it three times on the same stack, without a reset:

| Run | Different decisions after the kills | Changed after processing again | Check |
|---|---|---|---|
| [Normal](reports/e2e.json) | 0 of 30,000 | 0 of 57,000 | passes |
| [Normal, second time](reports/e2e-second-run.json) | 0 of 30,000 | 0 of 57,000 | passes |
| [Deduplication removed](reports/e2e-broken-dedup.json) | **1,000** of 30,000 | **57,000** of 57,000 | **fails, as it must** |

The third run mounts a patch from [`tests/broken_dedup`](tests/broken_dedup) into the consumer. The patch is
not in the image and there is no setting that turns deduplication off. Its 1,000 conflicts are the payments
that were sent twice.

### Speed

Same command. Over 13 measurements in CI, **p50 was 1–8 ms, p95 8–191 ms and p99 14–463 ms**; clearing a
backlog of 20,000 ran at 8,503–15,094 decisions per second. The code changed a little between runs.

<details><summary>Every measurement</summary>

| Run | p50 | p95 | p99 | Clearing a backlog of 20,000 |
|---|---|---|---|---|
| [51426931505](reports/other-runs/run-51426931505.json) | 6 ms | 130 ms | 227 ms | 8,869 decisions/s |
| [51428111160](reports/other-runs/run-51428111160.json) | 2 ms | 8 ms | 21 ms | 12,666 decisions/s |
| [51429195914](reports/other-runs/run-51429195914.json) | 1 ms | 60 ms | 70 ms | 13,652 decisions/s |
| [51430414045](reports/other-runs/run-51430414045.json) (failed, see below) | 2 ms | 28 ms | 40 ms | 12,430 decisions/s |
| [51431654204, attempt1](reports/other-runs/run-51431654204-attempt1.json) | 3 ms | 84 ms | 160 ms | 8,707 decisions/s |
| [51431654204, attempt2](reports/other-runs/run-51431654204-attempt2.json) | 8 ms | 191 ms | 329 ms | 8,503 decisions/s |
| [51433596247](reports/other-runs/run-51433596247.json) | 4 ms | 142 ms | 463 ms | 9,416 decisions/s |
| [51437828444, first](reports/other-runs/run-51437828444-first.json) | 2 ms | 34 ms | 85 ms | 13,532 decisions/s |
| [51437828444, second](reports/other-runs/run-51437828444-second.json) | 2 ms | 8 ms | 14 ms | 13,405 decisions/s |
| [51453651625, first](reports/other-runs/run-51453651625-first.json) | 3 ms | 55 ms | 70 ms | 14,055 decisions/s |
| [51453651625, second](reports/other-runs/run-51453651625-second.json) | 2 ms | 34 ms | 67 ms | 13,351 decisions/s |
| [51455918248, first](reports/e2e.json) | 1 ms | 21 ms | 73 ms | 13,784 decisions/s |
| [51455918248, second](reports/e2e-second-run.json) | 1 ms | 8 ms | 17 ms | 15,094 decisions/s |

</details>

Latency is the time between two broker timestamps, payment stored and decision stored, for 6,000 payments at
200 per second with no crash in progress. The backlog speed is for two consumers, from the first to the last
decision, without start-up time.

**Where the slow p95 and p99 come from**, for run 51455918248 (first), from the metrics in `reports/e2e.json`:

| Stage | p50 | p95 | p99 |
|---|---|---|---|
| Whole path, payment stored to decision stored | 1 ms | 21 ms | 73 ms |
| Redis and scoring, per batch | 0.6 ms | 2.4 ms | 4.5 ms |
| Broker handling a write request | 0.1 ms | 0.2 ms | 0.3 ms |

So the slow tail is **not** scoring, Redis or the broker's write. It comes in short stalls: 254 of the 255
payments slower than 25 ms fell into two stalls, 1 and 6 seconds into the phase. The machine's two CPUs were 64%
busy with all containers and the test script. What is left is waiting between the programs (network, client
threads, CPU queue). I did not separate those, found no obvious cause, and changed nothing.
The stage figures are read from histogram buckets, so they are approximate. In one other run the app's own
whole-path p99 showed 17 seconds while the broker timestamps showed at most 67 ms; I have not explained that.

Run 51430414045 failed one check of the test script itself: kills were timed by a clock, and the last two came
after the stream had ended. No payment was lost or changed. Kills now follow the number of payments sent.

### Model

`uv run python -m fraudstream.train` (writes to `out/`) →
[`reports/model_evaluation.json`](reports/model_evaluation.json)

Trained on the oldest 60% of payments, thresholds chosen on the next 20%, measured on the newest 20%
(56,746 payments, 74 frauds). **What the running system does, at its threshold of 0.490:**

| Served model on the test part | Value (95% interval) |
|---|---|
| Frauds caught (recall) | **74.3%** (64.9–83.8%): 55 of 74 |
| Payments flagged for review | 60, of which 55 were fraud |
| Genuine payments flagged | 0.009% |
| Cost: missed fraud + 5 per review | 2,943 (957–6,148). Flagging nothing: 7,728 |

The threshold is the cheapest one on the validation part. **The 5 per review is my assumption**, not a figure
from a bank.

**Is XGBoost better than logistic regression?** Both are measured on the same 1,000 resamples of the test part:

| | XGBoost | Logistic regression | Difference (95% paired interval) | Clear? |
|---|---|---|---|---|
| PR-AUC | 0.771 (0.672–0.866) | 0.696 (0.598–0.788) | +0.075 (−0.005 to +0.152) | no, includes zero |
| Recall at each model's cost threshold | 74.3% | 73.0% | +1.4 points (−4.1 to +6.8) | no, includes zero |
| Cost at each model's cost threshold | 2,943 | 3,151 | −208 (−389 to −73) | only for this one model |
| Recall at the 0.1% false-positive budget (not served) | 81.1% | 75.7% | +5.4 points (+1.4 to +10.8) | only for this one model |

**My answer: not proven.** The last two rows exclude zero, but the interval only covers the luck of the test
sample, not the luck of training. Two earlier versions of this XGBoost model cost 3,929 and 4,489 on the same
test part, so there **logistic regression was the cheaper model** ([history](reports/model-history)). A result
that changes sign when the training recipe changes slightly is not a win. At the 0.1% budget XGBoost also
flagged 0.101% of genuine payments, slightly over. XGBoost stays because its ranking was higher in all three
versions and the streaming system is the point of this project. Logistic regression would be a sound choice
too, and simpler. More fraud cases are needed to decide.

**The test part has been looked at three times.** Each change had a reason that is not the test score, but a
fresh test set would still be cleaner:

| Version | Why it changed | PR-AUC | Cost |
|---|---|---|---|
| 1 | first version | 0.798 | 3,929 |
| 2 | 57 validation frauds chose both the tree count and the threshold, which is biased. The tree count now comes from the newest fifth of the training part, then the model is refitted on all of it. Splitting the 57 would have left too few for a stable threshold | 0.758 | 4,489 |
| 3 (served) | training must give the same model everywhere (below) | 0.771 | 2,943 |

**Same model on Windows and Linux.** Versions 1 and 2 used random row and column sampling, and Linux built other
trees than my Windows PC (version 1: 0.7915 instead of 0.798). `uv run python scripts/platform_gap.py` shows
why: with sampling the two systems disagree, and Windows even changes with the number of threads; without
sampling both give the same score, to six decimals, for every test payment ([Windows](reports/platform-windows.json),
[Linux](reports/platform-linux.json)). The old check allowed a difference of 0.02. That number was a guess:
ten random seeds alone spread PR-AUC from 0.726 to 0.797 on Windows and 0.759 to 0.801 on Linux. Now there is no
sampling, and CI retrains and fails if any test score moves by more than 0.000001. The largest difference was
0.00000003, from rounding.

- **Served = trained**: a test sends 63 stored payments through JSON, validation and the reloaded model and
  compares each score with the one computed during training (`tests/test_model.py`).
- Calibration: XGBoost predicted 66.6 frauds in total and there were 74.

## Architecture

```mermaid
flowchart LR
    R[Replay of test payments] -->|key: card id| P[(payments)]
    P --> C[Consumer x2]
    C <-->|velocity window, saved decisions| S[(Redis)]
    C --- M[XGBoost model, sha256 checked]
    C -->|key: event id| D[(decisions)]
    C -->|invalid or poison| Q[(payments.dlq)]
    H[HTTP client] -->|API key| A[FastAPI]
    A <--> S
    A --- M
    C & A & K[Redpanda metrics] --> O[Prometheus alerts] --> G[Grafana]
```

For each batch the consumer: validates → looks up saved decisions → updates the velocity window → scores →
saves the decision if none exists → publishes → waits for the broker → commits its position.

## Quick start

Needs Docker and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env          # then change the values
docker compose up -d --build
uv sync
uv run python -m fraudstream.replay --count 10000 --rate 200   # downloads the dataset (73 MB) once
docker compose exec redpanda rpk topic consume decisions -n 3
```

Grafana: <http://localhost:3000> (user `admin`), dashboard "Fraud stream". API docs:
<http://localhost:8000/docs>. Without Docker: `uv run pytest --cov`, `uv run mypy`, `uv run ruff check`.

## How it fails and recovers

| Failure | What happens |
|---|---|
| Consumer is killed | Docker restarts it, Kafka repeats the uncommitted batch, saved decisions are reused |
| The same payment arrives twice | The saved decision is published again |
| Broken message | Dead-letter topic with its origin and the failing field, never the rejected value in the log |
| One payment breaks the scoring code | Its batch is retried one by one; only that payment is dead-lettered |
| Five payments in a row break it | The consumer stops: the fault is probably ours, and the topic must not drain into the DLQ |
| Redis is down or full | Model-only decisions marked `degraded`; Redis is tried again every 5 seconds |
| Kafka does not confirm a decision | Nothing is committed, the process exits and restarts |
| All consumers are dead | Lag is computed from the broker's own metrics, so the alert still fires |
| The same payments crash the consumer again and again | `PartitionStuck` (payments wait, nothing is committed for 2 minutes) and `ConsumerCrashLoop` (3 restarts in 10 minutes). Both are tested with `promtool`; the second also fired in the crash test |
| A payment dated more than 5 minutes ahead of the broker's clock | Dead-letter topic: it would empty the card's velocity window. Old dates are accepted, so history can be replayed |

## Design decisions

| Choice | Rejected | Why |
|---|---|---|
| Repeat delivery + deduplication by event id | Kafka transactions | Transactions do not catch a sender that submits the same payment twice |
| First decision wins (`SET NX GET`) | Compare and overwrite | Two workers can race during a rebalance; one atomic command settles it |
| Velocity window as a sorted set keyed by event id | A counter | Adding the same payment again after a crash changes nothing |
| Score without Redis | Stop scoring | A model-only answer is better than none, and it is labelled |
| Fixed consumer identity per container | Default group membership | A restarted container gets its partitions back without a full rebalance |
| Refuse a model whose sha256 or feature order differs | Trust the file | Swapped columns give wrong scores without any error |

## Limits

- **"Exactly one decision" does not cover a Redis outage, and no crash is needed to see it.** If Redis fails at
  any time before a decision is saved, even between looking it up and saving it, the decision is published as
  `degraded` but not stored. It can change whenever the same payment is processed again: the sender repeats
  it, a commit fails, partitions move, or the API is asked. The window closes only when no copy can come any more.
  If only the reply from Redis is lost, the stored and the published version can differ too. Stopping
  during an outage would close the gap, but then no payment is checked at all. Readers should keep the first
  record per `event_id`.
- Redis saves to disk once per second. If Redis itself crashes, up to a second of saved decisions is lost.
- If a crash happens after the velocity update, payments on one card with the *same* timestamp all see each
  other on the second attempt. Each is counted once, but the total can be higher than the first time.
- One Kafka broker in development mode, one Redis, one machine. No broker failure was tested, and the speed
  figures describe a small CI machine, not a production cluster.
- The features V1–V28 are anonymised, so nobody can explain a single decision in business terms.
- Two days of data from 2013. The model would need retraining, and delayed labels, before real use.
- The API has one shared key and no rate limit; put a gateway in front. `/metrics` has no key.
- **Anyone who may send payments can fill Redis.** Every new event id is kept for 8 days, and memory is capped at
  512 MB. When it is full, saving fails and the system runs in degraded mode, without deduplication.
- `ConsumerCrashLoop` counts restarts it can see. If a consumer always dies before it is scraped, only
  `PartitionStuck` fires, and that one needs a partition that was committed at least once.

## Dataset

[OpenML 1597, "creditcard" version 1](https://www.openml.org/d/1597), by Andrea Dal Pozzolo, Olivier Caelen and
Gianluca Bontempi (Worldline and the Machine Learning Group of ULB). OpenML lists its licence as "Public". The
authors ask to cite:

> Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi. Calibrating Probability with
> Undersampling for Unbalanced Classification. In Symposium on Computational Intelligence and Data Mining
> (CIDM), IEEE, 2015

The full dataset is downloaded, not stored here. `models/parity_sample.json` holds a few dozen of its rows for a test.

Interview-style questions and answers: [`docs/INTERVIEW.md`](docs/INTERVIEW.md). Licence: MIT (code).
