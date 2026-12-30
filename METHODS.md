# Method and data

[Overview](README.md) · [Requests](data/requests.csv) · [Follow-up questions](data/chats.csv) · [Shared prompt and long answers](data/variants.csv) · [Block values](data/blocks.csv) · [Power](data/power.csv) · [Copies](data/copies.csv) · [Memory](data/memory.csv) · [Script](analyze.py)

This repository contains six runs of `llama-server` on one machine, one from October and five from 27 and 28 December 2026. Two smaller files hold results for one request at a time from 13 and 15 October.

| `run` in the data | Date | llama.cpp | Content | Server sessions | Requests |
| --- | --- | --- | --- | ---: | ---: |
| `october` | 15 October | 0.6.0 | Qwen3.6-27B and Llama 3.3 70B, layer and tensor split, default settings | 12 | 576 |
| `december` | 27 December | 1.2.0 | Qwen3.6-27B: layer split and tensor split with and without the copies, one card and four slots with default settings | 24 | 1,152 |
| `december-0.6.0` | 27 December | 0.6.0 | Qwen3.6-27B: layer and tensor split, with and without the copies | 12 | 576 |
| `follow-ups` | 27 and 28 December | 1.2.0 | Qwen3.6-27B: follow-up questions with tensor split, one card without the copies | 12 | 1,152 |
| `two-servers` | 28 December | 1.2.0 | Qwen3.6-27B: two servers at once, one per card, with and without the copies, four clients | 6 | 96 |
| `variants` | 28 December | 1.2.0 | Qwen3.6-27B with tensor split: a shared system prompt, and answers of 1,000 tokens | 9 | 240 |

The protocol of each run was fixed before it started. The run `follow-ups` was planned with three blocks. It was interrupted after the first on 27 December, because the computer was shut down. The other two followed on 28 December, after a restart, with the same server settings, load and prompts as planned. A second protocol, written before they started, covers them. The protocol files, the test programs and the raw logs are not part of this repository. SHA-256 checksums of the protocols:

```text
october                  e1afa46b1979b8604184773f947905811d114da33ee71d6a00ee23ec654edbef
december                 2e1fc3095ae204b041138d83426b257f8f87635548f7d6653486c81e5ab0f782
december-0.6.0           167086005a174e417528ee5dca0342a232d2c63613d6688562869f8c64bae96f
follow-ups, B01          6d5847bbb4ca0856624195493d59d12c3196a3f8db33b3a1377e9c5fa093ce55
follow-ups, B02 and B03  a6860482a061715ca9e7307389f9165fd8ae854af2282028a9078ea122684de1
two-servers              35539c1a78b251f53274107df34479a437f3d086af64e431ea189f67734eb334
variants                 c4e2e674ea1ae61184ff80acfedd645a0aaaf0033f458876c8490a319afacf0e
```

## Setup

| Part | Configuration |
| --- | --- |
| Host | Ryzen 9 5950X on an ASUS ROG STRIX X570-E (AM4), 64 GB DDR4-3600, Above 4G Decoding and Resizable BAR enabled |
| GPUs | Two GIGABYTE Radeon AI PRO R9700 AI TOP, 32 GB each, 300 W limit per card, PCIe 4.0 x8 per slot. Card A was new, card B second-hand. The tests with one card use card A |
| Software | Ubuntu 26.04, official llama.cpp packages built for ROCm 10.0 and run with ROCm 10.1 |
| Models | [Qwen3.6-27B](https://huggingface.co/bartowski/Qwen_Qwen3.6-27B-GGUF) and [Llama 3.3 70B Instruct](https://huggingface.co/bartowski/Llama-3.3-70B-Instruct-GGUF), both Q4_K_M GGUF |
| Server flags | `-ngl 99 -c 16384 --parallel 8 --jinja --fit off`, plus `--split-mode layer`, `--split-mode tensor -ts 1,1` or `--split-mode none` for one card. Each slot gets 2,048 tokens of context, or 4,096 in the test with four slots. With tensor split, the runs `follow-ups` and `variants` use `-c 40960`, so 5,120 tokens per slot. Each server in `two-servers` runs with `--split-mode none -c 8192 --parallel 4`, so 2,048 tokens per slot |
| Relevant defaults, the same in both versions | `--cache-ram 8192` with idle slots saved, 32 context checkpoints, batch 2048, micro-batch 512, KV cache in f16, no speculative decoding |
| Exchange between the cards | With tensor split, partial results travel between the cards at every layer. Direct transfers between the cards (`GGML_CUDA_P2P`) are off by default, and the packages are built without AMD's communication library RCCL |
| Before each server start | Both hotspots at or below 50 °C |

| Model file | Revision | SHA-256 |
| --- | --- | --- |
| `Qwen_Qwen3.6-27B-Q4_K_M.gguf` | `4612927` | `8739a0cbb80036e5dbdced2085f142b8ba86e3235db8b8039b3769fe5fc70843` |
| `Llama-3.3-70B-Instruct-Q4_K_M.gguf` | `b6c5c9f` | `32df3baccb556f9840059b2528b2dee4d3d516b24afdfb9d0c56ff5f63e3a664` |

**What differed between October and December, apart from the version:**

| | October | December |
| --- | --- | --- |
| llama.cpp | 0.6.0 (build 11429, commit `d812350`, 5 October) | 1.2.0 (build 13368, commit `7b923e6`, 16 December) and 0.6.0 again |
| Case | side panel open, external fan | closed |
| Hotspot peaks with Qwen3.6-27B, card A and card B | 97 °C and 101 °C (102 °C and 107 °C with Llama 3.3 70B) | 107 °C and 107 °C (106 °C and 109 °C with two servers at once) |
| Kernel | 7.0.0-38 | 7.0.0-48 |
| Memory used by the desktop on card B | about 1.7 GiB | about 0.6 GiB |
| Power profile of card A | default | compute |
| Server log | default level | detailed (`-lv 4`) |

With the same version and settings, throughput in December was 0.4 to 3.2% lower than in October, and the time to first token was 0.1 to 0.4 seconds longer. These differences therefore explain none of the gain. The firmware limit of the hotspots is 110 °C. At four samples per second, the clock speed showed no throttling from heat. Room temperature was not recorded.

## Load: independent questions

A test program simulated one, four and eight clients. Each client sent its next request as soon as its previous answer was complete, until a shared list was empty. The server kept eight slots at every load, except in the test with four. In the run `two-servers`, each server had four slots and served every second client. Both took their requests from the same list, so the faster one could answer more of them.

Prompts were random research terms, cut to 500 tokens with the server's tokenizer. The chat template brought them to 510 tokens for Qwen and 535 for Llama. Every answer had exactly 200 tokens, with the end-of-sequence token ignored and temperature zero. Hidden reasoning was on, the default for Qwen3.6, so the 200 tokens start with reasoning. How many of them belonged to a visible answer was not recorded. Every request carried `"cache_prompt": false`, and the server reported zero reused tokens for all of them.

Each run consists of blocks, and each block contains one server session for every configuration. Within a session, the load always rose from one to four to eight clients. Three warm-up requests opened the session, and each load level began with one warm-up request per client. Each session then had 8, 16 and 24 measured requests at one, four and eight clients. In the run `follow-ups`, the sessions with two cards measured only the level with eight clients. The run `two-servers` measured only four clients, after three warm-up requests per server. Its level with eight clients was planned but skipped (see [Statistics](#statistics)).

| Run | Block | Order of the sessions |
| --- | --- | --- |
| `october` | B01 | Qwen layer, Qwen tensor, Llama layer, Llama tensor |
| | B02 | Llama tensor, Llama layer, Qwen tensor, Qwen layer |
| | B03 | Llama layer, Llama tensor, Qwen layer, Qwen tensor |
| `december` | B01 | layer: default, cache off, both off; tensor: default, cache off, both off, four slots; one card |
| | B02 | the reverse order |
| | B03 | tensor default; one card; layer default; tensor both off; layer both off; four slots; tensor cache off; layer cache off |
| `december-0.6.0` | B01 | layer default, layer both off, tensor default, tensor both off |
| | B02 | the reverse order |
| | B03 | tensor default, layer default, tensor both off, layer both off |
| `follow-ups` | B01 | tensor default, one card both off, tensor cache off, tensor both off |
| | B02 | tensor both off, tensor cache off, one card both off, tensor default |
| | B03 | tensor cache off, tensor default, tensor both off, one card both off |
| `two-servers` | B01 | both off, default |
| | B02 | default, both off |
| | B03 | both off, default |
| `variants` | B01 | tensor default, tensor cache off, tensor both off |
| | B02 | the reverse order |
| | B03 | tensor cache off, tensor both off, tensor default |

*Default* means default settings, *cache off* means `--cache-ram 0`, and *both off* is short for both copies off, `--cache-ram 0 --ctx-checkpoints 0`. The two versions did not alternate. Version 1.2.0 ran first, and version 0.6.0 followed on the same day. On 28 December, `follow-ups` ran first, then `variants`, then `two-servers`.

## Load: follow-up questions

A chat starts with random terms cut to 1,000 tokens (4,000 in one situation) and a fixed instruction. Follow-up questions have 50 tokens of random terms and a fixed instruction, and every answer has 200 tokens. The client sends the whole conversation with each question, with `cache_prompt` on, the server's default. It sends the next question as soon as the answer is complete. Each slot had 5,120 tokens of context in this test.

| `situation` | Clients | Chats | Questions per chat | What the client sends back |
| --- | ---: | ---: | ---: | --- |
| `1 chat, history unchanged` | 1 | 1 | 3 | reasoning is off, and the conversation goes back exactly as the server produced it |
| `1 chat, reasoning dropped` | 1 | 1 | 3 | reasoning is on, and the client sends an answer of 200 tokens back without reasoning |
| `1 long chat, reasoning dropped` | 1 | 1 | 2 | the same after a first text of 4,000 tokens |
| `8 chats, history unchanged` | 8 | 8 | 3 | |
| `8 chats, reasoning dropped` | 8 | 8 | 3 | |
| `16 chats on 8 slots` | 8 | 16 | 2 | reasoning is off, and each client alternates between two chats, so every follow-up finds its slot taken |

The generated text itself serves as the answer in the conversation. With reasoning on, that is reasoning text without its tags. For the server, it is the same work as any other answer of 200 tokens. Before each level, one short request outside the measurement makes the server save the conversations of the previous level, so this time does not count towards the first question.

## Load: shared system prompt and long answers

The run `variants` changes the independent questions in two ways, each in its own situation. Both use tensor split, 5,120 tokens of context per slot and hidden reasoning.

| `situation` | Clients | Requests per session | Prompt | Answer | Settings |
| --- | ---: | ---: | --- | ---: | --- |
| `shared system prompt` | 4 | 16 | a system prompt of 4,000 tokens, the same in every request, and a question of 100 tokens | 200 tokens | default, cache off, both off |
| `answers of 1,000 tokens` | 8 | 16 | 500 tokens | 1,000 tokens | default, both off |

The texts are random terms again. With the shared system prompt, `cache_prompt` is on. With the long answers, it is off, as in the independent questions. Three warm-up requests open a session. Before each situation, every client sends one more request outside the measurement, so the server already knows the shared system prompt when the measurement starts. The shared system prompt always comes first. The long answers consist of only two requests per client and session.

## Copies of model state

Two defaults of `llama-server` copy model states to system memory while the GPUs wait.

**Prompt cache.** Before the server processes new prompts, it saves the state of finished requests to a cache in system memory, limited to 8,192 MiB. For a request of this test, it reads 194 MiB from the GPUs. Because `--parallel` is set, each slot has its own KV memory, and a saved conversation also stays in its slot until another request takes it. Without that option, the slots share one KV memory, and idle slots are cleared after saving. That setup was not tested.

**Full and filling cache.** With its checkpoint, one of these conversations takes 344 MiB, so the 8,192 MiB hold 23 of them. After that, every save first removes an old entry. With tensor split, a save then takes about 60% longer, 0.32 seconds rather than 0.20 (medians across the detailed logs of version 1.2.0). In the run `december`, the cache was full before the measured requests at eight clients began. In `follow-ups`, this level came first, so the cache was full only in the last third of the level. That explains why default settings delivered 121 tokens per second there rather than 115, and why switching off both copies gained 34% rather than 43%. The cache of a server in daily use is full most of the time.

**Context checkpoints.** 48 of the 64 layers of Qwen3.6-27B use linear attention with a recurrent state of 149.6 MiB per conversation. It cannot be rolled back to an earlier token. The server therefore stops four tokens before the end of each prompt and copies this state. When eight prompts arrive together, the fifth one spans two batches and gets a second checkpoint. In the follow-up test, the first question of a chat gets two checkpoints, 516 and four tokens before its end. Every later question gets three: where the reused part ends (516 tokens before the end if nothing is reused), at the start of the new question and four tokens before the end. A request with a system prompt also gets one where its question starts, and later requests with the same system prompt continue from there.

Both versions log every copy at the detailed level, and both show the same pattern with default settings: 56 saves and 66 to 68 checkpoints per session with eight slots, at tokens 24 and 506 of 510. That includes the warm-up requests, which `data/copies.csv` leaves out. The October run used the default log level, so its checkpoints were inferred from the source code, the size of the cache entries and the power readings. The repeated run with the same version confirms them.

`--cache-ram 0` switches the saves off and `--ctx-checkpoints 0` the checkpoints. With both, the logs contain neither, and the time in which both cards are almost idle falls to zero in both versions. `"cache_prompt": false` stops neither of them.

**Cost of the settings.** According to the source code of 1.2.0, a slot can continue a conversation with this model only if the new prompt contains everything it holds, token for token. If the history differs, for example because the reasoning is missing, the server goes back to the last checkpoint before the difference. Without checkpoints, it reads the whole conversation again. The prompt cache matters when another conversation has taken the slot in the meantime. The numbers of tokens read and reused in the follow-up test match this description. With 16 chats on 8 slots and default settings, 39 of 48 conversations came back from the cache. The others had to be read again.

The same rule applies to requests that begin with the same long text, such as a system prompt or a document. The server can reuse that part only with checkpoints. The run `variants` shows it for a shared system prompt of 4,000 tokens. With default settings and with only the cache off, the server read a median of 110 tokens per request. With both copies off, it read all 4,115 every time, and throughput was 49% lower than with default settings. With only the cache off, it was 8% higher, because the server saved most finished requests but loaded only two of them again in all 48 measured requests. `--ctx-checkpoints 0` on its own and `--no-cache-idle-slots` were not tested.

Llama 3.3 70B needs no checkpoints, because its state can be truncated at any token. Models with sliding-window attention, such as Gemma 3, also get checkpoints but were not measured.

**Longer answers.** With tensor split and answers of 200 tokens, switching both copies off saved the server 0.4 to 0.5 seconds per request at every load (200 tokens divided by the throughput), and the pace of generation stayed the same. The gain therefore falls as answers get longer. With eight clients and answers of 1,000 tokens, throughput rose from 197 to 219 tokens per second, or by 11%. That amounts to 0.5 seconds per request. The protocol had expected a gain of 11 to 20%. Version 0.6.0 did not run with 1,000 tokens. Its times and pace with 200 tokens suggest about 125 tokens per second for October, so both changes together would raise throughput by a factor of about 1.7. This factor was calculated, not measured.

## The script for other logs

[`copy_costs.py`](copy_costs.py) reads one server log and adds up what the copies cost. Saves and restores have a duration in the log of version 1.2.0. For version 0.6.0 and for checkpoints, the script takes the time between two log lines, with the same correction for the first checkpoint after a computing step as in `data/copies.csv`. What the copies save is an estimate: the tokens that came back from the cache or from a checkpoint, divided by the reading speed. Some prompts use both, a saved copy from the cache and a checkpoint inside it. If the slot still held the same text, only the checkpoint counts. Otherwise, the table counts them for the cache, and the recommendation assumes that they need both. None of the sessions with version 0.6.0 restored a prompt from the cache, so that part follows the source code and was not tested on a real log. The same applies to models without checkpoints, for which tokens still held by the slot do not count for the cache. The reading speed is that of the fastest group of prompts in the log, without the time for checkpoints.

The estimate was compared with the measured time wherever the same requests ran with default settings and with both copies off in the same block, 18 times in all. The estimated time without the copies was between 1% too low and 8% too high. With the cache off and only the checkpoints left, it was up to 14% too high. The script therefore tends to understate the gain. All of these values come from one machine and one model.

At `-lv 4`, the logs of this test contain times and token counts but no prompts or answers. That is not guaranteed for other logs. If the server cannot parse an answer, it writes the unparsed text to the log as a warning. If a request is not valid JSON, the error message in the log can quote part of it.

## Pace of generation

`analyze.py` measures the pace from the first progress mark in the server log to the end of an answer. It uses only requests that started together and whose generation was not interrupted by new prompts.

| Milliseconds per token of one answer | 1 client | 4 clients | 8 clients |
| --- | ---: | ---: | ---: |
| Layer split, 0.6.0, December | 35.0 | 51.1 | 91.9 |
| Layer split, 1.2.0 | 32.7 | 42.3 | 47.1 |
| Tensor split, 0.6.0, December | 24.3 | 34.2 | 55.1 |
| Tensor split, 1.2.0 | 23.4 | 29.4 | 33.4 |
| One card, 1.2.0 | 32.1 | 41.5 | 46.0 |

The copies do not change these values. The most likely reason for the gain is [pull request 32224](https://github.com/ggml-org/llama.cpp/pull/32224), merged on 28 November and part of the stable releases since 1.1.1. It adds a routine that multiplies the weights with several answers at once. For Q4_K weights on this GPU generation, it applies to 3 to 16 parallel answers. Until then, a routine for single answers was used for up to eight. The title names only RDNA3.5. Support for RDNA4, the generation of this card, was added to the same change by a second contributor, who [tested it on an R9700](https://github.com/ggml-org/llama.cpp/pull/32224#issuecomment-6892250429) with a 27B model of the same architecture in Q5_K_M. The test read prompts in small batches. The speed rose from 99.9 to 167.3 tokens per second with eight tokens per batch and from 79.0 to 86.8 with four. With one, it did not change. For this routine, eight prompt tokens are the same work as one token each for eight answers. That fits the pattern here. The change was not tested on its own, and other changes may contribute.

## Data

The files contain no prompts, generated text, device identifiers or absolute timestamps. These columns appear in several files:

| Column | Meaning |
| --- | --- |
| `run`, `llama_cpp` | The run from the first table and the version |
| `model` | `Qwen3.6-27B` or `Llama-3.3-70B` |
| `layout` | `one card`, `layer split` (each card holds a share of the layers), `tensor split` (both cards work on every layer) or `two servers` (one `llama-server` per card) |
| `copies` | `default`, `cache off` or `both off` |
| `slots`, `clients`, `block` | Slots of each server, simulated clients in total, repetition |

`data/requests.csv` has one row per independent question. Times come from the client unless stated otherwise.

| Column | Meaning |
| --- | --- |
| `request`, `server` | Order of sending, number of the server. In the run `two-servers`, server 1 runs on card A and server 2 on card B |
| `wave`, `wave_size` | Group of requests sent together, number of requests in that group. A gap of more than 0.5 seconds starts a new wave. With two servers, each has its own waves |
| `sent_s` | Send time in seconds since the first request of the level |
| `wave_admitted_ms` | From the first send of the wave until its last request had a server slot, from the server log |
| `server_prompt_ms` | Time for prompt processing reported by the server |
| `first_ms` | From sending to the first streamed chunk with content or reasoning |
| `interval_ms` | `complete_ms` minus `first_ms`, divided by 199. Version 0.6.0 streams 200 tokens in 200 chunks, version 1.2.0 in 196 to 199 |
| `mark_tokens`, `mark_ms` | First progress mark in the server log, at 100 tokens for most requests and at up to 130 for some |
| `complete_ms` | From sending to the end of the stream |
| `prompt_tokens`, `output_tokens` | Token counts reported by the server |

Client, server and power readings come from the same machine and use the same system clock. Requests and server log entries are matched by the end of the answer and the first token. When two requests end within the same step, `server_prompt_ms` can belong to the neighbour, with a difference of up to 43 ms.

`data/chats.csv` has one row per question in a chat. `client`, `chat` and `question` count from 1, `read_tokens` is the number of prompt tokens the server processed, and `reused_tokens` the number it already had.

`data/variants.csv` has one row per request of the run `variants`. `situation` is `shared system prompt` or `answers of 1,000 tokens`, and `request` counts in the order of sending. The other columns mean the same as in the two files above. With the long answers, nothing is reused, so `read_tokens` equals `prompt_tokens`. This run is not part of `blocks.csv`, `power.csv` or `copies.csv`. Table 15 of the script calculates its results from the requests.

`data/blocks.csv` has one row per configuration, load and block. `output_tok_s` is all output tokens divided by the time from the first send to the last completion. `first_ms` and `complete_ms` are medians across the requests of the block, and `first_wave_ms` is the median of the first request of every client. `power_w` is the mean power of both cards together, even when one of them is idle. `joules_per_token` is `power_w` divided by `output_tok_s`, and `requests` and `tokens_per_request` give the size of the level. `peak_hotspot_c` is the highest temperature of either card.

`data/power.csv` has the power of each card in watts (`card_a_w`, `card_b_w`) during the level with eight clients, about four readings per second. `seconds` counts from the first request of the level and starts one second earlier.

`data/copies.csv` comes from the detailed server logs of December: number (`saves`, `checkpoints`) and total time in seconds (`save_s`, `checkpoint_s`) of the saves and checkpoints within a level, and the length of the level in seconds (`level_s`). The log time of the first checkpoint after a computing step includes the wait for the GPUs. The file therefore counts this checkpoint with the usual duration of the checkpoints that follow it. With two servers, the numbers and times of the copies are added up, but `level_s` is not.

`data/memory.csv` has the system memory of each server process in the runs `follow-ups`, `two-servers` and `variants`, one row every five seconds. `seconds` counts within each server session, from its start and including the time to load the model. `resident_mib` includes the memory-mapped model file, whereas `anonymous_mib` and `shared_mib` leave it out. An [open report](https://github.com/ggml-org/llama.cpp/issues/35019) on growing memory gives 0.51 MiB per generation step. The three sessions with tensor split and both copies off in the run `follow-ups` had 4,400 to 4,600 steps each after second 25, according to the server logs. That would add up to more than 2 GiB.

`data/single-stream.csv` holds `llama-bench` results for one request at a time with version 0.6.0. They come from two runs on 15 October, `v9` and `v10` in the numbering of this project. `configuration` is one card or two cards with the split mode, `phase` is prompt or generation, `tokens` is the number of tokens processed or generated, `context_tokens` the number already in the context, `block` the repetition (six in v9, three in v10), and `tokens_per_second` the speed.

`data/resizable-bar.csv` compares each card on its own before and after Above 4G Decoding and Resizable BAR were switched on in the BIOS on 13 October. `resizable_bar` is the setting, `card` is A or B, and `run` counts the runs of a card with that setting. `phase` is prompt or generation, `request` the order within the phase, `prompt_tokens` and `output_tokens` the size of the request, and `tokens_per_second` the speed of that phase. Each run sent one request after another to Qwen3.6-27B Q6_K with the Vulkan backend of an older llama.cpp version (0.5.0-dev, commit `a25c986`), with the same command before and after. The first run of card B with the setting on ended early at the temperature limit of that test, so it was repeated.

## Statistics

Tables show the mean of the block values. The 95% intervals use the standard deviation across the three blocks and a Student t factor of 4.3027. For differences within a run, the difference is taken within each block first. Differences between two runs are unpaired and use Welch's method. The intervals describe the spread within a few hours or, in the run `follow-ups`, across two days. They do not show how well a result can be reproduced on another day. The comparison of October and December with the same version gives an indication.

**Planned before the runs:** in October, both split modes for each model and load, and layer split against the values of Puget Systems. In December, *cache off* and *both off* against the default settings, both split modes with each of the three, four against eight slots, version 0.6.0 against October, and twice the throughput of one card with four clients against two cards with eight. With default settings, twice one card gives 148 tokens per second, compared with 115 with tensor split and 118 with layer split. In the run `follow-ups`, *cache off* and *both off* against the default settings in every situation, one card against two with both copies off, and a repeat of the level with eight clients. For default settings, the protocol expected throughput there to be 3 to 5% higher than in the run `december`, because the prompt cache is not yet full at that point. It was 5.6%. In the run `two-servers`, two servers against tensor split with eight clients and the same settings, and against twice the throughput of one card with half the clients. Both comparisons need eight clients, so neither was possible. The result with four clients is therefore exploratory. In the run `variants`, *both off* against the default settings with answers of 1,000 tokens, and all three settings with the shared system prompt. There, about 100 tokens read per request were expected with checkpoints and about 4,100 without.

**Added after the runs:** the comparison of the two versions, one card against two with default settings and the same number of clients, the idle time of the GPUs in October, the share of the copies, the pace of generation, the break-even answer length, the burst of eight requests, the wave patterns and the estimate for October with answers of 1,000 tokens. These comparisons are exploratory.

**Requests come in waves.** Prompts and answers of equal length keep the clients in step, so the 24 requests of a level with eight clients are only a handful of independent observations. Milliseconds decide whether the clients stay in step. When they split into smaller groups, the median time to first token drops, because fewer requests wait together. In October, it ranged from 4.65 to 8.34 seconds between blocks with the same settings. For the first token, this repository therefore compares the first wave, in which all requests arrive together. The [timeline chart](figures/timeline.png) shows an example from October. There, the server took on a new request 2.6 milliseconds after four answers had ended, when the other four were still one token short. Those four ended 3.3 seconds later.

**Idle time.** A card counts as almost idle below 100 watts. Each reading covers half the time to its neighbours. With a limit of 60 watts, the time with both cards below it falls from 4.4 to 3.9 seconds per wave in October and from 3.7 to 2.7 in December (version 1.2.0). Without the copies, it is zero with any limit up to 100 watts.

**Estimate for version 0.6.0.** The expected throughput without the copies was written down while that run was still in progress: 105 tokens per second for tensor split and 74 for layer split. At that point, no session with tensor split and both copies off had finished, but the first of three with layer split had. Dividing the October throughput by the share of time in which the cards were not both almost idle gives nearly the same values, 105 and 73.

**Break-even length.** This is the answer length at which both split modes finish at the same time. The script draws straight lines through the first token, the progress mark and the end of the answer and reads off the crossing, up to the 200 tokens that were measured. With default settings and eight clients, layer split stays ahead over the whole length with version 1.2.0. With both copies off and eight clients, the three blocks give 8, 29 and 10 tokens.

**Four slots.** Under constant load, four slots reduced throughput by 26%. In a burst of eight requests, the first four answers are complete about 4.5 seconds sooner than with eight slots and the last one 2 to 5 seconds later. The mean of all eight shows no clear difference.

**Two servers.** With four clients, two servers delivered 68.7 tokens per second with default settings and 70.4 with both copies off, compared with 88 and 107 with tensor split. The comparison is unpaired, because the runs differ. In all six sessions, both servers alternated between two speeds. In the first and third round, the two answers of a server occupied slots 1 and 2, and a token took 36 to 37 milliseconds. In the second and fourth round, they occupied slots 0 and 3, and it took 68 to 69. The [source code](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/src/llama-batch.cpp#L753) explains this: if `--parallel` is set and the slots do not share one KV memory, the server computes answers together only if their slot numbers follow each other. The fast rounds alone correspond to about 95 tokens per second with default settings and 98 with both copies off. In the run `december`, the slots in use had such a gap for less than 2% of the time, and in the tests with chats for up to 14%. `--kv-unified`, which avoids this rule according to the source code, was not tested. Table 8 shows 52.0 and 67.6 milliseconds for two servers. That difference does not come from the copies: with both copies off, the filter for undisturbed rounds drops more of the fast answers (10 of 24) than of the slow ones (5 of 24), so the median falls among the slow ones. Eight clients were planned too, but the protocol skips that level if a card has already reached 105 °C. That happened in all six sessions, with peaks of 107 to 109 °C, so there is no value for eight clients. Each server has its own prompt cache. With default settings, both together can therefore use twice as much system memory.

**One configuration missed the precision target in October.** The target was a 95% interval within 10% of the mean. Llama 3.3 70B with layer split and four clients averaged 29.3 tokens per second with a 95% interval from 21.7 to 36.9. In block B01, the server paused three times with both GPUs idle, once for 16.9 seconds. The logs do not show why. No conclusion uses this value.

## Values that are not in the data files

These values come from server logs or other recordings that are not part of this repository: the copy times when eight requests arrive together (2.47 seconds for eight saves, 1.47 seconds for nine checkpoints), the size of the saved states, the number of saves and checkpoints including the warm-up requests, the position of the checkpoints, the reused tokens of the independent questions, the number of chunks per answer, the largest difference in the matching of requests and log entries, the 2.6 milliseconds before the wave breaks in October, the comparison of `copy_costs.py` with the measured sessions, the time of a save with a full and with a filling cache, the slot numbers of the answers, the pauses with Llama 3.3 70B, the temperature of each card, how long the cards were busy at a time, clock speeds and the memory used by the desktop.

## Reference

The load levels and token counts follow the [dual-GPU study by Puget Systems](https://www.pugetsystems.com/labs/articles/amd-radeon-ai-pro-r9700-dual-gpu-ai-inference-performance/), published in August 2026 and updated in September. For llama.cpp, it used the same model file with layer split. The host, build, load generator and arrival pattern differ, so the results are not directly comparable. The same study reports vLLM with FP8 weights on two of these cards: 15.9, 69.3 and 156.2 output tokens per second with 1, 4 and 8 clients, and 62.8, 186.3 and 320.2 with a tuned build and speculative decoding.

| Qwen3.6-27B Q4_K_M, layer split, default settings | 1 client | 4 clients | 8 clients |
| --- | ---: | ---: | ---: |
| Output tokens/s, Puget Systems | 23.4 | 55.7 | 56.0 |
| Output tokens/s, this machine, 0.6.0 in October | 25.5 | 63.0 | 66.6 |
| Output tokens/s, this machine, 1.2.0 in December | 27.8 | 76.7 | 117.5 |
| Average first token, Puget Systems | 0.38 s | 0.88 s | 2.67 s |
| Average first token, this machine, 0.6.0 in October | 0.76 s | 2.40 s | 5.11 s |

## Recalculate

```sh
python3 analyze.py            # print all tables
python3 analyze.py --check    # compare tables, charts and checksums
python3 analyze.py --render   # redraw the SVG charts
```

`SHA256SUMS.txt` covers the data, both scripts and the charts. The PNG files were rendered from the SVG files with librsvg. Font substitution can change their appearance.
