# From 80 to 163 tokens per second on the same two AMD GPUs

Ralf Dumler · AI architect · [LinkedIn](https://www.linkedin.com/in/ralfdumler)

An update to the open-source inference engine llama.cpp and changes to two settings of its server component, `llama-server`, raised the combined throughput for eight simulated clients from 80 to 163 tokens per second. The settings switch off the copying of conversation states to system memory, during which the GPUs are almost idle. The median time to a complete answer of 200 tokens fell from 20.1 to 9.8 seconds and GPU energy per token by 38%. The model (Qwen3.6-27B) and the hardware (two Radeon AI PRO R9700 GPUs in a workstation from 2020) remained the same.

![Bar chart of throughput with eight clients. llama.cpp 0.6.0 delivers 80 tokens per second with default settings and 107 with both copies off. Version 1.2.0 delivers 115 with default settings, 134 with the cache off and 163 with both copies off.](figures/steps.png)

The gain depends on the workload. Throughput rose by 49% with four clients and by 20% with one. With eight clients, the two settings alone raised it by 43% for answers of 200 tokens, but by only 11% for answers of 1,000. When all requests begin with the same long text, both settings together almost halve throughput, and [only one of them is useful](#when-the-copies-are-useful).

The article [llama-server on two AMD GPUs: an update and two settings double throughput for eight clients](https://huggingface.co/blog/qmonaventures/llama-server-throughput-two-amd-gpus) presents the results and their implications for the architecture of a local AI platform.

**In this repository**

- [`copy_costs.py`](copy_costs.py) reads a `llama-server` log and shows [what the copies cost and what they save](#measuring-an-existing-server).
- [DECISION-TEMPLATE.md](DECISION-TEMPLATE.md) is a template with a decision record, criteria for buying hardware and acceptance tests.
- [`data/`](data) holds the timings of all 3,792 requests, [`analyze.py`](analyze.py) recalculates the tables and charts, and [METHODS.md](METHODS.md) explains the test.

## Effect of the update and the settings

Both versions were tested with ROCm 10.1 on the same day in December under the same load. The old version reproduced its October throughput to within about 3%, so the gain is due to the software. The model was distributed across both GPUs with *tensor split*, in which both work on every layer.

| Eight clients | Throughput, tokens/s | Complete answer | Gain over the first row |
| --- | ---: | ---: | ---: |
| Version 0.6.0 from October, default settings | 79.5 | 20.1 s | |
| Version 0.6.0, both copies off | 106.9 | 14.9 s | +34% |
| Version 1.2.0 from December, default settings | 114.6 | 13.9 s | +44% |
| **Version 1.2.0, both copies off** | **163.3** | **9.8 s** | **+105%** |

*Mean of three blocks, each with freshly started servers. The 95% confidence intervals of the throughput lie within 4.1% of the mean.*

**The update (+44%).** The new version generates tokens faster when it computes several answers in parallel. The interval between two tokens of an answer fell from 55 to 33 milliseconds with eight clients, but only from 24 to 23 with one. The likely reason is a [new routine for AMD GPUs](https://github.com/ggml-org/llama.cpp/pull/32224) that computes 3 to 16 answers in one operation. It was not tested separately, but a [contributor's test on an R9700](https://github.com/ggml-org/llama.cpp/pull/32224#issuecomment-6892250429) shows a similar pattern.

**The two settings (+43% with the new version).** By default, `llama-server` saves finished conversations to a prompt cache in system memory before it processes new prompts. For models with a recurrent state that cannot be rolled back, such as Qwen3.6-27B, it also creates a checkpoint near the end of every new prompt. The GPUs wait while this happens. When eight requests arrived together, both were almost idle for 3.7 of the 7.2 seconds until every request had its first token. `--cache-ram 0` switches off the prompt cache and `--ctx-checkpoints 0` the checkpoints. Without these copies, there was no idle time, and the median time to first token fell from 6.9 to 2.2 seconds.

```bash
llama-server -m Qwen_Qwen3.6-27B-Q4_K_M.gguf -ngl 99 -c 16384 --parallel 8 --jinja --fit off \
  --split-mode tensor -ts 1,1 --cache-ram 0 --ctx-checkpoints 0
```

The command provides 2,048 tokens per request for prompt, reasoning and answer. Practical use requires a higher value for `-c`. The [llama.cpp guide](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/docs/multi-gpu.md) still marks tensor split as experimental and asks users to validate the output before deployment.

The copies take about the same time per request whatever the length of the answer, so the gain falls as answers get longer. The 43% applies to a full prompt cache, the normal state in continuous operation. While the cache was still filling, the gain was 34%.

## When the copies are useful

The copies save time when the server would otherwise have to process a long text again. As long as a conversation keeps its *slot* in GPU memory and is continued unchanged, no copy is needed. The copies matter in three cases:

- Another conversation has taken the slot.
- The history has changed, for example because the client left out the hidden reasoning that the model writes before its answer.
- Many requests begin with the same long system prompt.

| Time to first token | Default settings | `--cache-ram 0` alone | Both copies off |
| --- | ---: | ---: | ---: |
| One client, history unchanged | 0.7 s | 0.7 s | **0.1 s** |
| One client, reasoning dropped, 1,300 to 1,600 tokens so far | 1.0 s | 1.0 s | 1.1 s |
| One client, reasoning dropped, 4,300 tokens so far | 1.0 s | 1.0 s | 3.1 s |
| Eight clients, history unchanged | 5.6 s | 4.0 s | **0.5 s** |
| Eight clients, reasoning dropped, 1,300 to 1,600 tokens so far | 6.9 s | 5.1 s | **4.0 s** |
| Eight clients with two chats each on eight slots | 6.9 s | 9.9 s | **2.8 s** |
| Four clients, the same system prompt of 4,000 tokens in every request | 3.1 s | **2.4 s** | 6.1 s |

*Median of all follow-up questions or, in the last row, of all requests. Mean of three blocks, version 1.2.0, tensor split. The [chart](figures/follow-ups.svg) covers the chats.*

For the shared system prompt, switching off both kinds of copy almost halved throughput, to 44 tokens per second. Default settings reached 86 and `--cache-ram 0` alone 93. Without checkpoints, the server has to process all 4,000 tokens again for every question, at about 1,400 tokens per second. For eight clients with dropped reasoning or two chats each, the first token came sooner without the copies, but complete answers took 15 to 16 seconds either way. With `--cache-ram 0` alone, they took 14 and 21 seconds respectively.

The results suggest the following settings for models with a recurrent state and servers started with `--parallel`:

- **Both copies off:** short requests with no text in common and chats of up to about 1,500 tokens.
- **`--cache-ram 0` alone:** requests that share a long system prompt or document, and long chats that keep their slot. The two were not measured together.
- **Default settings with a larger `--cache-ram`:** more long chats than slots. After three questions, a test chat took 1.1 to 1.4 GiB in the cache, so the default 8 GiB hold only five to seven. A larger cache was not tested, and the prompt cache stays on (see [issue 27148](https://github.com/ggml-org/llama.cpp/issues/27148)).

## Measuring an existing server

Each server should be measured under its own load. It has to be started with default settings for the copies and the additional options `-lv 4 --log-file server.log`. After a period of normal use, the log is passed to the script:

```text
$ python3 copy_costs.py server.log
129 requests kept the server busy for 300.5 s.

                 copies      spent      saved        net
  prompt cache      122     42.9 s     11.5 s    -31.3 s
  checkpoints       273     46.7 s     18.0 s    -28.7 s

Spent is the time taken by the copies, saved the reading time they avoided.
40,951 prompt tokens did not have to be read again, at about 1,386 tokens per second.
Another 24,642 tokens were still in their slot. That works without copies.
Without either kind of copy, the same work would have taken about 240 s.

Suggested settings for this kind of work: --cache-ram 0 --ctx-checkpoints 0
```

This output comes from a session with follow-up questions and default settings. With both copies off, the same requests took 238 seconds. Across 18 sessions, the estimate was between 1% too low and 8% too high.

The script requires Python 3.9 or later and sends no data. The log is overwritten each time the server starts. It contains file paths, the address of the server, the last four characters of its API key and, in rare cases, parts of requests or answers, so only the output of the script should be shared.

## One GPU or two

Qwen3.6-27B fits into the memory of a single GPU, whereas larger models such as Llama 3.3 70B need both. For the smaller model, the second GPU adds throughput:

| Throughput in tokens/s, version 1.2.0 | 1 client | 4 clients | 8 clients |
| --- | ---: | ---: | ---: |
| One GPU, default settings | 28.3 | 74.1 | 109.6 |
| Two GPUs, tensor split, default settings | 36.1 | 87.9 | 114.6 |
| Two servers, one per GPU, default settings | not measured | 68.7 | not measured |
| One GPU, both copies off | 29.0 | 78.1 | 122.2 |
| Two GPUs, tensor split, both copies off | 39.4 | 107.4 | 163.3 |
| Two servers, one per GPU, both copies off | not measured | 70.4 | not measured |

![Two line charts for one, four and eight clients. With both copies off, two GPUs deliver 163 tokens per second with eight clients and one GPU 122. Two GPUs with default settings deliver 115, compared with 80 with version 0.6.0.](figures/clients.png)

With eight clients and layer split, the second GPU adds only 7%, with or without the copies. With tensor split, it adds about a third with both copies off, but only 5% with default settings, because each copy takes about three times as long as on a single GPU.

**Layer split,** the default mode, assigns each GPU its own share of the layers. Throughput for eight clients also roughly doubled, from 66 to 131 tokens per second, but mainly because of the update. Once both copies are off, tensor split delivers 25 to 38% more, depending on the load. For eight clients with default settings, the two are about equal, but layer split needs less energy, 2.8 joules per token compared with 3.6.

**Two servers, one per GPU,** reached 70 tokens per second with four clients and both copies off, compared with 107 with tensor split ([chart](figures/cards.png)). Most of the difference is due to slot assignment. If `--parallel` is set, version 1.2.0 computes answers together only if their slots are [adjacent](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/src/llama-batch.cpp#L753), which was the case in only every other round. The same effect can occur with one server when some slots are empty. For eight clients, about 156 tokens per second can be expected from two servers. This was not tested, because one GPU had already reached 107 °C or more.

**vLLM** was not tested. On two GPUs of this type, but in a different computer and with FP8 weights, [Puget Systems measured](https://www.pugetsystems.com/labs/articles/amd-radeon-ai-pro-r9700-dual-gpu-ai-inference-performance/) 156 tokens per second with eight clients and 320 with a tuned build and speculative decoding.

## Hardware history

The ASUS ROG STRIX X570-E board and the 64 GB of DDR4 were retained from the 2020 workstation. In 2026, a Ryzen 9 5950X replaced the 3900X, and two Radeon AI PRO R9700 cards (32 GB each) were added.

A change in the BIOS had the largest effect. While Above 4G Decoding and Resizable BAR were disabled, the processor could access the memory of each card only through a window of 256 MB. Once both were enabled, two days before the October test, a single card generated 25 tokens per second rather than 7.9 ([data](data/resizable-bar.csv), Qwen3.6-27B Q6_K on Vulkan).

## Status of the acceptance tests

None of the five [acceptance tests](DECISION-TEMPLATE.md#acceptance-tests-before-a-pilot) has been carried out yet. Their status is as follows:

- **Load: open.** The clients sent synthetic requests without pauses, and the time until the first visible word was not measured.
- **Endurance: would currently fail.** In the closed case, the hottest point of both GPUs reached 107 °C in less than three minutes, three degrees below the firmware limit. An [open report](https://github.com/ggml-org/llama.cpp/issues/35019) also describes system memory use that grows continuously with tensor split, on the same GPU model and llama.cpp version. In three sessions of just under four minutes with both copies off, it grew by at most 54 MiB, whereas the reported rate would have led to more than 2 GiB.
- **Separation: open.** In an [open llama.cpp issue](https://github.com/ggml-org/llama.cpp/issues/27148), several users report that content from one conversation appeared in another while the prompt cache was on. For two of them, it stopped with `--cache-ram 0` alone, but the original reporter, who also sets `--parallel`, still saw it in four of six trials. A [fix](https://github.com/ggml-org/llama.cpp/pull/27624) has been proposed but not merged. No generated text was stored, so these measurements cannot show whether the fault occurred.
- **Correctness: open.** The quality of the answers was not measured.
- **Change control: prepared.** Version, settings and checksums are documented in [METHODS.md](METHODS.md), and the test can be repeated after every update.

The copies also occupy system memory. The prompt cache keeps finished conversations, up to 8 GiB, until newer ones replace them or the server stops. The checkpoints of eight slots can add up to 37 GiB. In the test with follow-up questions, the server process grew to 14 GiB, not counting the model file, compared with 1.3 GiB with both copies off.

## Limitations

- The prompts were synthetic, all answers in a test had the same length and the clients never paused. Real users leave gaps between busy slots, so throughput and waiting times can be worse (see [two servers](#one-gpu-or-two)).
- The 200 tokens of an answer begin with hidden reasoning, so the time to first token does not indicate when the visible answer starts.
- The results come from one machine. The December tests were run on two consecutive days and covered only Qwen3.6-27B.

## Recalculating the results

The command `python3 analyze.py --check` recalculates the tables and charts from the files in `data/` and compares data, charts and scripts with their checksums. It requires Python 3.9 or later but no additional packages. The program that sent the requests is not included. [METHODS.md](METHODS.md) describes the method, the columns and the values taken from unpublished logs.

## Authorship

This is a private, self-funded project without vendor involvement. The author chose the question, set up the hardware, set the temperature limits and approved every run. AI tools were used for the test programs, the analysis, the charts and these pages. The author is responsible for all statements.

## Licence

Text, data and charts are available under [CC BY 4.0](LICENSE), both scripts under the [MIT License](LICENSE-CODE).
