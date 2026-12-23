# fraud-stream-platform

Card payments must be checked for fraud while they happen, and a crash must not lose a payment or give it
two different answers. This project scores a payment stream with Kafka (Redpanda), Redis and XGBoost, and
its CI kills the running consumers and checks that every payment still gets exactly one effective decision.

> **What is real and what is not.** The payment values come from a real, anonymised dataset
> ([OpenML 1597](https://www.openml.org/d/1597), ULB credit card fraud, two days in 2013).
> **Card ids are synthetic**: the dataset has none. They only feed the velocity rule (many payments on one
> card in a short time), and **no accuracy is claimed for that rule**. This is a portfolio project: it has
> no users and has never been deployed.

## Measured results

### Crash test

`docker compose --env-file .env.example up -d --build && uv run python scripts/e2e.py` →
[`reports/e2e.json`](reports/e2e.json) (CI run 51429195914: GitHub Actions, 2 CPUs, all containers on one
machine; Linux only, because the script sends SIGKILL with `sudo`)

| Check | Result |
|---|---|
| Payments sent while consumers were being killed | 30,000, plus 1,000 of them sent twice |
| Consumers killed with SIGKILL, each restarted by Docker | 6 |
| Payments without a decision | **0** |
| Payments with two different decisions | **0** |
| Extra identical copies on the topic (allowed) | 1,002: 1,000 from the double sending, 2 from crashes |
| Stored messages then processed a second time on purpose | 58,000 (57,000 payments); **0** decisions changed |
| Corrupt messages that reached the dead-letter topic | 25 of 25 |
| Decisions while Redis was stopped | 1,000 of 1,000, all marked `degraded` |

"Effective" means that repeated copies are byte-identical, so a reader that keeps the first record per
`event_id` always gets the same answer. A random kill rarely lands in the short gap between "published" and
"committed" (2 of 31,000 messages here, none in the first run). So the script also creates that state for
every message: it moves the consumers' position back to zero and lets them process everything again.

### Speed

Same command. CI runs of the same application code gave quite different times, so six are shown, not the best one:

| Run | p50 | p95 | p99 | Clearing a backlog of 20,000 |
|---|---|---|---|---|
| [51429195914](reports/e2e.json) | 1 ms | 60 ms | 70 ms | 13,652 decisions/s |
| [51428111160](reports/other-runs/run-51428111160.json) | 2 ms | 8 ms | 21 ms | 12,666 decisions/s |
| [51426931505](reports/other-runs/run-51426931505.json) | 6 ms | 130 ms | 227 ms | 8,869 decisions/s |
| [51430414045](reports/other-runs/run-51430414045.json) (failed, see below) | 2 ms | 28 ms | 40 ms | 12,430 decisions/s |
| [51431654204, first](reports/other-runs/run-51431654204-attempt1.json) | 3 ms | 84 ms | 160 ms | 8,707 decisions/s |
| [51431654204, second](reports/other-runs/run-51431654204-attempt2.json) | 8 ms | 191 ms | 329 ms | 8,503 decisions/s |

Latency is the time between two broker timestamps, payment stored and decision stored, for 6,000 payments at
200 per second with no crash in progress. The backlog speed is for two consumers, from the first to the last
decision, without start-up time. I have not investigated what causes the slow p95; the broker, Redis,
the consumers, monitoring and the test script all share two CPUs.

Run 51430414045 failed one check of the test script itself: kills were timed by a clock, and the last two came
after the stream had ended. No payment was lost or changed. Kills now follow the number of payments sent.

### Model

`uv run python -m fraudstream.train` → [`reports/model_evaluation.json`](reports/model_evaluation.json)

Trained on the oldest 60% of payments, tuned on the next 20%, tested once on the newest 20%
(56,746 payments, 74 frauds). The table is from my Windows PC. CI retrains on Linux and fails if PR-AUC or
recall moves by more than 0.02; there XGBoost gets PR-AUC 0.7915 and the same recall.

| On the test part | XGBoost | Logistic regression | Amount only |
|---|---|---|---|
| PR-AUC (95% interval) | **0.798** (0.715–0.877) | 0.696 (0.598–0.788) | 0.001 |
| Recall when at most 0.1% of genuine payments may be flagged | **81.1%** | 75.7% | 0% |
| False-positive rate that this really gave | 0.097% | 0.094% | 0.044% |
| Cost at the cost-based threshold | 3,929 | **3,151** | 7,603 |

- Flagging nothing would cost 7,728. Cost = amount of missed fraud + 5 per manual review. **The 5 is my
  assumption**, not a figure from a bank.
- **Logistic regression was cheaper on the test part**, although XGBoost ranks payments better. With 74
  frauds, a few large payments decide this number, and the intervals overlap. I did not change the
  threshold afterwards: that would be tuning on the test part. A real release would need more fraud cases.
- Calibration: XGBoost predicted 73.2 frauds in total and there were 74. Between 1% and 10% it is too
  high (predicted 2.8%, observed 0.6%, 154 payments).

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

- **Redis down and a consumer crash at the same time**: decisions are not saved then, so two copies could
  differ if Redis returns in between. Readers should keep the first record per `event_id`.
- Redis saves to disk once per second. If Redis itself crashes, up to a second of saved decisions is lost.
- If a crash happens after the velocity update, payments on one card with the *same* timestamp all see each
  other on the second attempt. Each is counted once, but the total can be higher than the first time.
- One Kafka broker in development mode, one Redis, one machine. No broker failure was tested, and the speed
  figures describe a small CI machine, not a production cluster.
- The features V1–V28 are anonymised, so nobody can explain a single decision in business terms.
- Two days of data from 2013. The model would need retraining, and delayed labels, before real use.
- The API has one shared key and no rate limit; put a gateway in front. `/metrics` has no key.

Interview-style questions and answers: [`docs/INTERVIEW.md`](docs/INTERVIEW.md). Licence: MIT (code). The
dataset is downloaded from OpenML and is not part of this repository.
