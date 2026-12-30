# Decision template for a local language model server

This template is for teams that want to run a language model on their own hardware. The decision record is intended for the architect, the purchase criteria for the budget holder and the acceptance tests for those who approve the system. All limits should be agreed before the first test. The examples come from [this repository](README.md) and have to be replaced.

## Decision record

| Element | Content | Example |
| --- | --- | --- |
| **Status** | Proposed, accepted or replaced, with a date and the name of the person responsible | Proposed, subject to the five acceptance tests |
| **Context** | Number and type of simultaneous requests, model and hardware | Up to eight simultaneous requests, short and independent. Qwen3.6-27B on two GPUs with 32 GB each |
| **Decision** | The configuration and the measurements that support it | One llama.cpp server across both GPUs (`--split-mode tensor`), without copies of conversation states in system memory (`--cache-ram 0 --ctx-checkpoints 0`): 163 tokens per second, 9.8 seconds per answer of 200 tokens |
| **Reasons** | Why this configuration was preferred, and what still has to be confirmed | Highest measured throughput with one, four and eight clients. Because tensor split is experimental, the decision is final only after the acceptance tests |
| **Alternatives** | Every alternative considered, with one reason each. The first can take over if it avoids the cause of a failed test | Two servers, one per GPU. Measured throughput is a third lower with four requests and expected throughput slightly lower with eight, but one server remains available if a GPU fails |
| **To be evaluated** | A different server program, in case this one is ruled out | vLLM |
| **Risks** | What has to be ruled out or accepted before the system is used | Service interruption if one GPU fails. Open bug reports on mixed-up conversations and on growing memory use |
| **Review** | The events that reopen the decision | Requests share a long text or turn into long chats, a new version is released, or more than eight requests regularly arrive at once |

## Criteria for buying further GPUs

| Criterion | Met if | How it is measured | Result |
| --- | --- | --- | --- |
| **Utilisation** | At peak load, all GPUs are simultaneously idle for under 10% of the wait for the first token, excluding time-saving copies (see [copy_costs.py](copy_costs.py)) | Power of each GPU during the load test (see below). Idle means below a third of the power limit. With layer split, the GPUs also wait for each other, which only the third criterion shows | |
| **Software version** | The load test has been repeated with the current version | Version number in the test report | |
| **Benefit of a further GPU** | At full load with the expected requests, it adds at least half of its proportional share: 50% for a second GPU, 25% for a third | The same load with and without the additional GPU, on rented hardware if necessary. One server per GPU should also be tested | |

The thresholds are suggestions. Suitable values depend on hardware prices and on the cost of waiting time. If all three criteria are met and users still wait too long, a further GPU is justified. If the first or the second is not met, the settings or the software should be corrected before any purchase. If only the third is not met, other configurations should be tested first, for example one server per GPU, another inference engine, a smaller model or shorter reasoning. A model that does not fit into the available GPU memory and a need for higher availability are separate reasons for a purchase.

**Recording GPU power** (Ctrl+C stops the recording). The evaluation covers all readings while a request is waiting for its first token.

```bash
# NVIDIA, in watts
nvidia-smi --query-gpu=timestamp,index,power.draw.instant --format=csv -lms 250 > power.csv
# AMD on Linux, in microwatts
while sleep 0.25; do date +%s.%N; cat /sys/class/drm/card*/device/hwmon/hwmon*/power1_average; done > power.txt
```

## Acceptance tests before a pilot

| Test | Passed if | Approved by | Result, date |
| --- | --- | --- | --- |
| **Load:** typical requests with realistic lengths and pauses | At peak load, nine out of ten answers show their first visible word within the agreed time, for example 10 seconds. Hidden reasoning counts as waiting time | Process owner | |
| **Endurance:** 24 hours at full load | Once any caches are full, memory use grows by less than 1 GiB and throughput falls by less than 5%. The hottest point of each GPU stays at least 5 °C below its limit | Operations | |
| **Separation:** every conversation of those 24 hours contains a unique marker that the model has to repeat in each answer. The load includes follow-up questions from more conversations of realistic length than slots | No answer or hidden reasoning contains a marker from another conversation. Answers without their own marker are investigated. Projects whose data must never be mixed are given separate servers in any case | Information security | |
| **Correctness:** 50 real questions with known answers. The answers are compared blind with those of a reference, the same model in its simplest configuration, for example on one GPU | No critical error, as defined in writing beforehand. At least 45 correct answers and at most two fewer than the reference | Subject-matter experts | |
| **Change control:** version, settings and checksum of the model are on file | An approved procedure requires every change to the software, the settings or the model to pass the other four tests on a test system before use. Until then, the accepted version remains in operation | System owner | |

**Start command.** Every test should use the exact start command of the pilot, because a single additional option can change speed, memory use and the assignment of conversations to slots.

**Statistical limits.** With 95% confidence, 1,000 answers without a mix-up rule out only rates above 0.3%. On a server with 2,900 answers per hour, that would still allow nine mix-ups per hour. At this throughput, the 24-hour run yields about 70,000 answers and lowers the limit to about 4 in 100,000. Similarly, 45 correct answers out of 50 are sufficient for a pilot, although the true rate could be as low as about 80%.

**Stop rule.** If a marker appears in another conversation, the server program is ruled out, and the next candidate starts again with the first test. If any other test is not passed, the cause is corrected or the first alternative is used, and all tests are repeated. If it is suspected during the pilot that text from one conversation has appeared in another, the server is taken offline immediately and can be returned to service only by information security.

The five tests show only whether a server is technically suitable for a pilot. The intended use and the risk assessment have to be settled first, because the limits depend on them. Access control, logging and data protection are separate tasks. For regulated uses, quality assurance also approves the limits and the results. For processes subject to pharmaceutical good practice regulations (GxP), the infrastructure also has to be qualified and the application validated for its intended use.
