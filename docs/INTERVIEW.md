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
every message a second time, and checks this.
→ `processor.py` (`process`), `store.py` (`save`), `scripts/e2e.py` (`run_crash`, `run_redelivery`)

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
the deduplication are off during that time, so if a consumer also crashes then, two copies of a decision
could differ. Readers should keep the first one. An alert fires after 30 seconds.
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
On the validation part, by minimising "money lost to missed fraud + 5 per manual review". On the test part
XGBoost ranks better than logistic regression, but logistic regression had the *lower cost*. With only 74
frauds in the test part, a few large payments decide that number. I reported it instead of re-tuning,
because tuning on the test part would make the result meaningless.
→ `train.py`, `reports/model_evaluation.json`

**9. How do you notice that the model is getting old?**
Fraud labels arrive weeks late, so I watch the inputs. For every 5,000 payments the consumer compares each
feature with the training data (PSI). Above 0.25 for five minutes raises an alert. Drift means "look at
this", not "the model is wrong".
→ `drift.py`

**10. What is the difference between a bad message and a broken consumer?**
One bad message goes to the dead-letter topic and the rest continue. If five in a row fail, the fault is
probably ours, so the consumer stops. Otherwise a broken model would quietly move every payment to the
dead-letter topic.
→ `processor.py` (`_decide_one_by_one`)
