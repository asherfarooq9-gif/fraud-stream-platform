# Interview questions about this project

Short answers in plain English, with the file to open.

**1. What does it do?**
It reads card payments from Kafka, gives each one a fraud score, and writes "approve" or "review" to
another topic. An HTTP endpoint gives the same answer for a single payment.
→ `src/fraudstream/consumer.py`, `src/fraudstream/api.py`

**2. The consumer dies halfway through a batch. What happens?**
It had not committed its position, so Kafka hands the same batch out again. The first decision for each
payment was saved in Redis, so the second attempt finds it and publishes the same bytes. The topic may
hold two copies, but they are identical. The end-to-end test kills consumers, and also makes them process
every message a second time, and checks this. To prove the test can fail, CI runs it once more with
deduplication removed: it then reports 1,000 conflicts after the kills and 57,000 after the second pass.
→ `processor.py` (`process`), `store.py` (`save`), `scripts/e2e.py` (`run_crash`, `run_redelivery`), `tests/broken_dedup`

**3. Why commit after publishing, not before?**
Committing first can lose a payment: if the process dies in between, Kafka believes it was handled.
Committing last can only repeat work, and repeats are harmless here.
→ `consumer.py` (`run`)

**4. Why not Kafka's exactly-once transactions?**
They stop the consumer from writing two results for one *message*. They do not help when the sender
retries and the same *payment* arrives as two messages. Deduplicating by event id covers both cases.
The price is a dependency on Redis; see question 5.
→ `store.py`, README "Design decisions"

**5. What if Redis is down?**
Scoring continues with the model alone and each decision is marked `degraded: true`. The velocity rule and
the deduplication are off, and these decisions are not stored. If the same payment is processed again later,
for example because the sender repeats it, it gets a new decision. No crash is needed. I measured it: 1,000
of 1,000 changed. Readers should keep the first one. An alert fires after 30 seconds.
→ `engine.py` (`_load`, `_save`), `ops/prometheus/alerts.yml` (`DegradedMode`)

**6. Why PR-AUC and not accuracy?**
About 1 payment in 600 is fraud. Approving everything is 99.8% accurate and catches nothing. PR-AUC only
looks at how well fraud is ranked above normal payments.
→ `evaluate.py`

**7. Why split by time?**
In real life you train on the past and score the future. A random split mixes them and makes the result
look better than it would be. Rows with the same timestamp also stay on the same side.
→ `data.py` (`time_split`)

**8. How was the threshold chosen, and did it work?**
On the validation part, by minimising "money lost to missed fraud + 5 per manual review" (the 5 is my
assumption). At that threshold the served model caught 55 of 74 test frauds with 60 flags. The tree count is
chosen inside the training part, because using the same 57 validation frauds twice would be biased.
Is XGBoost better than logistic regression? Not proven. The PR-AUC difference is +0.075 with an interval
that includes zero. The served model was cheaper, but two earlier versions were more expensive.
→ `train.py`, `reports/model_evaluation.json`, `reports/model-history`

**9. How do you notice that the model is getting old?**
Fraud labels arrive weeks late, so I watch the inputs. For every 5,000 payments the consumer compares each
feature with the training data (PSI). Above 0.25 for five minutes raises an alert. Drift means "look at
this", not "the model is wrong".
→ `drift.py`

**10. What is the difference between a bad message and a broken consumer?**
One bad message goes to the dead-letter topic and the rest continue. If five in a row fail, the fault is
probably ours, so the consumer stops. Otherwise a broken model would quietly move every payment to the
dead-letter topic. Docker restarts the consumer, it fails again, and two alerts notice: the partition makes
no progress, and the restarts pile up.
→ `processor.py` (`_decide_one_by_one`)
