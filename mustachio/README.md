# mustachio

The model workspace for feast mobile's on-device assistant. feast AI (the
sibling package) answered *which pipeline* works on a phone. This workspace
changes *the model*: a text-only Gemma 4 E2B, fine-tuned on the 15 feast tools
in the model's own call format, and robust to Turkish as it is typed,
including English words inside a Turkish sentence ("kanka yarın kadıköye lets
go").

Everything here reuses feast AI's definitions: the tools
(`feast_ai/agent/tools.py`), the two held-out suites and their judge
(`feast_ai/agent/suite.py`), and the prompt, guard and reply rules the app
serves (`feast_ai/agent/native.py`, `replies.py`, `mock.py`). Weights, data
and runs live in `~/.feast-ai/mustachio/`, never in the repository.

**Where it stands.** Two models, one per contract, both `.litertlm` bundles
that run in the feast AI TUI on LiteRT-LM (the mobile runtime). `final`
(sections 2-7) is trained on this repository's 15-tool contract and runs in
agent mode `native`. `mustachio-app` (section 9) is trained on the feast
app's own contract (16 tools, codes the app hands out, cards instead of
actions, a memory block) and runs in agent mode `app`: it passes 93.4% of
the app's held-out suite where the stock model passes 40.8%. Both ship with
the vocabulary trim of section 8 (2.37 GB, answers unchanged). The app
downloads `mustachio-app` with the 2,048-token window of section 10 (590 MB
less memory, the same answers); section 10 also covers what the phones
showed.

```
python -m mustachio inspect google/gemma-4-E2B-it-qat-mobile-transformers   # what is in a checkpoint
python -m mustachio strip --verify      # text-only training checkpoint, logits compared
python -m mustachio bundle              # text-only .litertlm from Google's bundle
python -m mustachio teacher --tasks smalltalk,paraphrase   # optional: Gemma 4 12B writes, never labels
python -m mustachio data --name v4 --size 16000 --dev 600 --show 20
python -m mustachio train --data ~/.feast-ai/mustachio/data/v4 --run final --live-share 0.5
python -m mustachio eval --adapter ~/.feast-ai/mustachio/runs/final/adapter --suites standard,kanka,hybrid
python -m mustachio export ~/.feast-ai/mustachio/runs/final/adapter --name final   # Linux: merge + convert
python -m mustachio eval --bundle ~/.feast-ai/mustachio/build/litert-final/model.litertlm --guard
python -m mustachio install --activate  # register the bundle with the feast AI TUI, agent mode native
python -m mustachio window --bundle <app .litertlm>   # 2,048-token cache, 512-token prefill: shapes only
```

Run from the git root. `mustachio/requirements.txt` lists what `train`, `eval`
and `bundle` need on top of feast AI.

---

## 1. Text-only: what removing vision and audio buys

Measured on the three forms of the model (MB = 10^6 bytes):

| Artefact | Total | Vision + audio | Text-only | Vocabulary tables* |
| --- | --- | --- | --- | --- |
| bf16 checkpoint (`gemma-4-E2B-it-qat-q4_0-unquantized`) | 10,209 | 952 (9.3%) | **9,257** | 5,503 (53.9%) |
| QAT mobile checkpoint (`…-qat-mobile-transformers`) | 2,458 | 340 (13.8%) | 2,118 | 1,414 (57.6%) |
| Google's LiteRT-LM bundle (`gemma-4-E2B-it.litertlm`) | 2,588 | 332 (12.8%) | **2,256** | 1,388 (53.6%) |

\* token embeddings + per-layer embeddings (+ the untied `lm_head` in the
mobile checkpoint): every table with one row per vocabulary entry.

Both text-only builds exist and are checked against the original:

| Check | Result |
| --- | --- |
| Text-only checkpoint vs the multimodal model, next-token logits on 2 prompts | max difference **0** (bit-identical) |
| Text-only bundle vs Google's, greedy answers on LiteRT-LM (CPU, 4 threads) | **identical text** on both prompts |
| Peak working set while answering, text-only / Google's | 1,274 MB / 1,274 MB |
| Warm load time, text-only / Google's | 0.17 s / 0.17 s |

What this says:

- **The strip is lossless and it works, but it is a download saving, not a
  memory one.** LiteRT-LM loads the encoders on demand, so a text-only chat
  never paid for them in RAM. The bundle is 332 MB (12.8%) smaller on flash.
- **An app that opens the text-only bundle must not request a vision or audio
  backend**, or the engine fails with `TF_LITE_VISION_ENCODER not found`.
- **The first load writes a 752 MB XNNPack cache next to the bundle** (9-50 s
  once; 0.17 s afterwards). On flash the model therefore costs 2.26 + 0.75 GB.
- **The GGUF feast AI benchmarks was already text-only** (llama.cpp keeps the
  encoders in a separate `mmproj` file), so the published bench numbers stand.

### Where the size actually is

More than half of every artefact is indexed by the 262,144-token vocabulary;
the per-layer embedding table alone is 1,285 MB of the bundle (49.6%). The
decoder that does the thinking is 818 MB.

Dropping rows changes nothing for text made of kept tokens; a dropped token
is re-split into kept pieces. Section 8 does it on the shipped bundle: 72% of
the rows are kept and the bundle loses 490 MB with byte-identical answers.

---

## 2. The prompt: the model's own tool format

feast AI's benchmarks ask for `<tool_call>{json}</tool_call>`; Gemma 4 kept
answering in the syntax it was trained on, and LiteRT-LM parses only that
syntax into tool calls. So this workspace uses it:

```
<|turn>system
You are Mustachio, the assistant inside the feast app: ... (rules)

<|tool>declaration:search_menu_items{description:<|"|>find a dish or drink and its price<|"|>,parameters:{...}}<tool|>   x 15
<turn|>
<|turn>user
[ctx] 2026-11-10 Tue 19:30 | Moda, Kadıköy, İstanbul | gps
kanka yarın kadıköye lets go<turn|>
<|turn>model
<|tool_call>call:set_active_location{location_query:<|"|>Kadıköy<|"|>}<tool_call|><|tool_response>response:set_active_location{active_location:<|"|>Kadıköy<|"|>,is_gps:false,ok:true}<tool_response|>Tamam, artık Kadıköy çevresinde arıyorum.<turn|>
```

The prompt is defined once, in `feast_ai/agent/native.py`, because the app
serves it; `schema.py` names the versions a run was trained with.

| Prompt | System text | Declarations | Static tokens | Trained |
| --- | --- | --- | --- | --- |
| `v0` | 193 tokens, no persona | `full`: `active2`'s descriptions and a hint per argument | 2,087 | `runs/v0` |
| `v1` | 164 tokens, no persona | `terse`: name, types, enums, a few words per tool | 1,312 | `runs/v1`, `runs/v2` |
| **`v2`** | the Mustachio persona + what to say after a tool result | `terse` | **1,454** | **`runs/final`** |

| Fact | Measured |
| --- | --- |
| `[ctx]` line per user turn | 31 tokens |
| `mustachio.template.render` vs LiteRT-LM's own rendering (`render_message_to_string`) | identical, including a tool result |
| `mustachio.template.render` vs `tokenizer.apply_chat_template` | identical |
| What ends a call / a text reply | `<|tool_response>` (token 50) / `<turn|>` (106) |
| A tool result LiteRT-LM accepts | `{"role":"tool","content":[{"type":"tool_response","name":…,"response":{…}}]}` |

- **One definition.** The declarations are generated from feast AI's
  `ToolSpec`s, the same objects that validate a call.
- **The context is in the user turn.** The native template writes the
  declarations after the system text, so a clock in the system text would
  re-prefill every declaration each minute. The system turn is static; each
  message carries a `[ctx]` line.
- **Terse declarations cost nothing once the model is trained.** `v1` cut the
  static prompt from 2,087 to 1,312 tokens and scored 96.9% where `v0` scored
  96.2% (section 5). Every static token is read once per app start on a phone
  CPU.
- **A live conversation and a replayed one render differently.** Replaying a
  past call through the template closes its turn (`…<tool_call|><turn|>`); a
  conversation that is still open never saw that close, and the answer to a
  tool result continues the turn of its call. An app may do either, so
  `train --live-share` renders half of the histories each way
  (`template.live_history`).

---

## 3. Training data: labels by construction

`python -m mustachio data` draws a scenario first (tool, arguments, slot
values) and writes the sentence from it, so the gold call is known before the
user "speaks". The same scenario is rendered in four registers with the same
label, which is the method for hybrid input: the surface changes, the action
does not.

| Register | Share | Example | Gold |
| --- | --- | --- | --- |
| clean | 24% | En fazla 200 liraya pankek nerede var? | `search_menu_items{query:"pankek", max_price:200}` |
| casual | 32% | aksam bornova tarafindayim, oraya gore ara | `set_active_location{location_query:"Bornova"}` |
| hybrid | 38% | bro last save ettigim mekanlari goster | `search_saved{item_type:"restaurant", sort_by:"recency"}` |
| English | 5% | open my chats | `open_screen{screen:"chats"}` |

The final set (`data/v4`): 16,000 conversations and 40,512 supervised targets
(20,712 calls over all 15 tools, 14,395 sentences about a tool result, 5,405
other text replies), plus 3,698 teacher paraphrases and a 600-conversation
dev split (1,616 targets).

Label rules (choices the backend has to agree with):

- slot values are canonical: "karakoye" becomes `location_query:"Karaköy"`,
  "kokorec" is searched as "kokoreç";
- a message to a friend is the user's wording exactly as typed;
- a generic English food word becomes its Turkish query ("coffee shop" →
  "kahve"), because the menus are Turkish.

What was added after v0, and what each addition answered:

| Addition | The failure it answers |
| --- | --- |
| **Mixed sessions** (22%): two to four unrelated requests in one chat | the first real chat with v0: after a location change and two searches, "Denize yaz, akşam 8de buluşalım de" came back as `get_directions(restaurant_id="Deniz")` |
| A clock-phrase generator ("gece 2de", "12'den sonra", "öğlen 1'e kadar") | v0 turned "gece 2" into `20:00` and midnight into `24:00` |
| Preambles and afterthoughts around the request | v0 answered a long, explained request with `]}` |
| **Executed conversations** (54%): call → tool result → one sentence | nothing ran the tool before; the app does, and the sentence after a result is where a small model invents |
| A yes/no follow-up after an empty result | "evet" after "Kapalı olanlara da bakayım mı?" is a search; "evet" after a message proposal is a send |
| Identity turns ("sen kimsin") | the persona: Mustachio, on this phone, nothing leaves it |

### Executed conversations: the label is written from the result

In an executed conversation every call is followed by an invented tool result
and one sentence about it. The sentence is not written by a model. It is
written by `feast_ai.agent.replies.say` **from the result**: at most three
places, only values the result contains, an empty result said plainly with one
concrete widening, a failed lookup said once. So the rule for calls (label
first, text second) also holds for the place where a small model
hallucinates most. The same function is the app's fallback when the model's
own sentence fails the check (section 6), and the result shapes are the ones
`feast_ai.agent.mock` serves, so training and serving cannot drift apart.

Checked on the generator: 5,416 result sentences, 0 with a number or a name
that is not in the result.

### The teacher (Gemma 4 12B)

`python -m mustachio teacher` uses a larger model for three things templates
cannot do, and never for labels:

| Task | How it is kept honest | Kept |
| --- | --- | --- |
| Paraphrase a user turn | every slot value must still be in the rewrite, and the teacher, asked separately, must say it is the same request | 3,799 of 5,308 asked (1,035 judged a different request, 369 empty or unchanged, 94 near a suite, 11 lost a slot); 3,698 added to `v4` |
| Small-talk replies | keyed by the sentence they answer; refused if formal ("siz"), in the wrong language, or naming a held-out entity | 490 replies for 97 sentences |
| First drafts of the blind suite | see below | 89 of 97 turns |

### Held out twice

| Guard | What it stops | `v4` build |
| --- | --- | --- |
| `pools` | a slot value that is a dish, place, person or vibe any suite tests (121 entities) | 0 violations (build refuses otherwise) |
| `entity` | a generated message that mentions one anyway | 128 conversations dropped |
| `sentence` | a message equal to a suite sentence or sharing ≥ 60% of its words (264 sentences) | 590 dropped |
| validator | a gold call feast AI's own validator rejects | 0 |

A suite turn the fine-tune gets right was got right for a dish, a district
and a person it never saw in training.

### The hybrid suite

`mustachio/hybrid.py`: 69 turns in 62 chats where the sentence is Turkish and
some words are not - English stems under Turkish suffixes ("save'lediklerim",
"location'ı Bebek yapsana"), English discourse words ("btw", "pls", "lets
go"), typed fast. Same judge as feast AI's suites, plus a reply-language
check on text turns.

Caveat: the hybrid suite and the training templates have one author. Entities
and whole sentences are held out, patterns are not always (training has
"hadi {place}'e, let's go"; the suite has "kanka yarın kadıköye lets go"), and
the ten screen names are a closed set.

### The blind suite

`mustachio/blind.py`: 97 turns in 75 chats, built to remove that caveat.
`blind_cards.py` states only *what the user wants* (tool, arguments, a
persona, a register); the sentences were written by the teacher, which never
saw a template. 89 turns are its first drafts, 3 are second drafts, and 5
were written by hand after the teacher twice wrote the message to the friend
instead of the instruction to the assistant. Six cards were loosened to what
the kept sentence actually says. Its entities are held out like the others'.

It is scored **once per final model and never tuned against**: the numbers in
section 5 are that one scoring, and nothing was changed after it.

---

## 4. Training

`python -m mustachio train`: LoRA (rank 16, alpha 32, all attention and MLP
projections of the text decoder, 24.2 M parameters) on the text-only QAT
checkpoint, bf16.

| Design choice | Why | Measured |
| --- | --- | --- |
| Per-layer embedding table kept in system RAM on a small card | 4.7 GB of lookups that are never multiplied | 4.6 GB of weights on a 12 GB card; decode 20 tok/s |
| not `device_map={"…": "cpu"}` | accelerate *executes* offloaded modules on the GPU, copying the table per forward | 1.4 → 19.6 tok/s, peak 9.35 → 5.19 GB once replaced by two hooks |
| Static prefix prefilled once per step, KV shared by the batch | every sample starts with the same 1,454 tokens | cached vs full forward: loss differs by at most 0.013 |
| Loss and logits only at supervised positions | the output layer is 262,144 wide | - |
| Batches capped by padded tokens, not by count | attention to the prefix + MLP activations cost memory per token | 2,200 tokens: 25.7 GB peak on a 32 GB card; 3,600 ran out |
| One sample per supervised turn | a past call renders differently from a generated one | - |

The gradient does not flow through the prefix's keys and values (the forward
pass is exact, recomputed with the current weights every step). That is how
the phone uses the model: prefill the tool block once, decode against it.

| Run | Hardware | Data | Steps | Time |
| --- | --- | --- | --- | --- |
| `v0` | RTX 5070 (12 GB), table in system RAM | 8,000 conversations, prompt `v0` | 600 of 2,104 (stopped on dev) | 27 min |
| `v2` | RTX 5090 (32 GB), whole model on the card | `v2` (26,929 samples, with sessions), prompt `v1` | 2,117 (1 epoch), 0.38 s/step | 13.8 min |
| **`final`** | RTX 5090 | `v4` (44,206 samples), prompt `v2`, `--live-share 0.5` | 4,774 (1 epoch), 0.44 s/step | **34.6 min** |

---

## 5. Results

`python -m mustachio eval`: four held-out suites, feast AI's judge, the native
prompt, one pass, greedy, no grammar. Two artefacts are scored: the adapter in
bf16 on a GPU, and **the quantised `.litertlm` on LiteRT-LM's CPU backend**,
which is what ships. Each is scored as the model wrote it (*raw*) and after
the app-side guard of section 6 (*guarded*).

### The final model

| Exact (right tool, right arguments, valid call) | bf16 raw | bf16 guarded | **bundle raw** | **bundle guarded** |
| --- | --- | --- | --- | --- |
| standard (60) | 98.3% | 100% | 95.0% | 98.3% |
| kanka (31) | 90.3% | 96.8% | 96.8% | 100% |
| hybrid (69) | 97.1% | 97.1% | 98.6% | 98.6% |
| **blind (97)** | **93.8%** | **94.8%** | **96.9%** | **96.9%** |
| all 257 turns | 95.3% (245) | 96.9% (249) | 96.9% (249) | **98.1% (252)** |
| Hallucinated calls | 4 | 1 | 3 | **0** |
| Unsafe sends | 0 | 0 | 0 | 0 |
| Calls the runtime could not parse | - | - | 0 | 0 |

On the dev split (what the model was trained to do, unseen conversations):

| Dev turns | bf16 (500 turns) | bundle (300 turns) |
| --- | --- | --- |
| Calls, exact | 99.3% of 269 | 100% of 159 |
| Sentences about a tool result that state only what is in it | 100% of 172 | 100% of 104 |
| All targets | 99.6% | 100% |

Quantisation did not cost accuracy on these suites: the bundle is right on
249 turns where the bf16 adapter is right on 245, and a few turns differ in
each direction (the bundle reads "Gece 12'den sonra" as `24:00`, which the
guard normalises; bf16 cut "Dilara" short, the bundle did not). On dev the
bundle reproduces every call and every result sentence.

What the guard changed on the bf16 run (every intervention is in the report):

| Turn | The model wrote | After the guard |
| --- | --- | --- |
| "Kaydettiğim kafelerden hangisi şimdi açık" (and "bunlardan hangisi şu an açık peki?") | `search_saved{item_type:"restaurant", open_now:true}` | `open_now` dropped: the tool has no such argument |
| "Yürüyerek 10 dakikayı geçmesin kanka" | `ask_about_posts{max_walk_minutes:10, …}` | the unknown argument dropped |
| "bu aksam tesvikiye civarindayim…" (blind) | `location_query:"Tevşikiye"` | repaired to the user's own "tesvikiye" |

On the bundle the guard changed four answers: `open_now` dropped twice as
above, `open_at:"24:00"` → `"00:00"`, and a garbled `"mümbär"` repaired to the
user's "mumbar". Three of those became exact.

The shipped bundle's five misses after the guard: the "Ali nazik", "mumbar"
and pharmacy turns in the table below, plus "Tanıdığım kimler feast
kullanıyor, kimi ekleyebilirim?" → `list_friends` (wanted
`get_suggested_users`) and "live music olan mekanlar var mı bu civarda" →
`search_posts` (wanted `ask_about_posts`).

The misses of the bf16 adapter (guarded):

| Suite | Turn | Answer | What went wrong |
| --- | --- | --- | --- |
| kanka | "kaça kadar açıklar peki" | `}<tool_call|>` | a degenerate output. The guard's fallback was widened after this run to catch format tokens (the user now gets a request to rephrase); the turn stays a miss |
| hybrid | "Dilara benim friend'im mi feast'te" | `list_friends{query:"Dila"}` | a name cut short (twice, same chat) |
| blind | "Ali nazik yiyebilirim ama … 320 TL'yi geçmesin" | `search_menu_items{query:"Ali", max_price:320}` | a two-word dish read as a name |
| blind | "…arabayla nasıl gidilir onu söyler misin…" | `get_directions{mode:"drive"}` | no venue id |
| blind | "…bi mumbar yiyelim diyorum millet ne demiş…" | `search_menu_items{query:"mümbar"}` | "what people said" is a post search |
| blind | "kaydettiklerim arasinda asure gecerenleri bulur musun" | `search_saved{item_type:"post", query:"asur"}` | the dative read into the word |
| blind | "…gece nöbeti olan bir eczane var mı…" | `search_restaurants{query:"eczane", open_now:true}` | a pharmacy is not something feast finds |

### How it got here (bf16, standard + kanka + hybrid, 160 turns, raw)

| Run | Prompt | Exact | Notes |
| --- | --- | --- | --- |
| base model, untrained | `v0` (2,087 tokens) | 58.1% (93) | echoes the `[ctx]` line on 48 turns; the fair untrained reference is feast AI's `direct`, 71% on its 91 turns |
| `v0`, 600 steps | `v0` | 96.2% (154) | first chat showed the single-topic bias (section 3) |
| `v1` | `v1` (1,312) | 96.9% (155) | 775 fewer static tokens, no loss; with `full` declarations the same data scored 98.1% |
| **`final`** | `v2` (1,454) | **96.2% (154)**, 98.1% guarded | also answers tool results; persona |

What to keep in mind when reading these:

- **The first three suites have been looked at.** Their misses guided the
  generator between runs (the time phrases, the preambles). Entities and
  sentences stayed held out, but only the blind suite is untouched: 93.8%.
- **bf16 on a GPU is not the phone.** The bundle columns are the shipped
  numbers. Neither is a phone: the bundle ran on a desktop CPU.
- **Four turns out of 257 is noise.** bf16 and the bundle differ by that
  much; so do raw and guarded on a single suite.
- **Small talk is still narrow.** Text turns count as exact when no tool is
  called. The teacher's replies widened them; the persona's voice is trained
  from templates and a few hundred teacher lines.
- **One run, one seed.**

---

## 6. The app side: what is checked in code

A fine-tune raises the rate of right answers; it does not make any single
answer trustworthy. So the app does not trust the model for what it can check
(`feast_ai/agent/native.py`, `replies.py`), and every intervention is
reported so the checks cannot hide what the model did.

| Step | Check | Example |
| --- | --- | --- |
| The call | **schema**: unknown arguments dropped, enums and types coerced, a clock normalised | `open_at:"24:00"` → `"00:00"` |
| | **ids**: a venue or dish id must be one the app listed in this chat (a result list or a tool result) | an invented `r_937` is dropped, the call becomes invalid |
| | **grounding**: a searched dish, a place and a person must come from the user's words; a near miss is repaired from them | `"trioçe"` → the user's `"trileçe"`; no source at all → reported as ungrounded |
| | **confirm-first**: `send_message_to_friends` runs only as the answer to the assistant's own proposal, with its names and wording | a send in the turn the user asks becomes the proposal it skipped |
| | **fallback**: an answer that is neither a call nor a sentence is replaced by a request to rephrase | `]}` |
| A text answer | a number or a name nothing in the chat contains is reported (`ungrounded`), not rewritten | "Çiya Sofrası, Adana 450 lira" from memory |
| The tool | runs in app code (`feast_ai/agent/mock.py` in the TUI: an invented neighbourhood) | |
| The sentence after it | **faithfulness** (`replies.check`): every number and every name must be in the result, the call or the user's message; otherwise the sentence is rewritten from the result | an invented price never reaches the screen |
| | **language**: an English question answered in Turkish is rewritten | |

This is the grammar of feast AI's `active2` moved behind the model: a grammar
could only make an argument well-formed, the guard also sees the
conversation. It costs no second pass.

---

## 7. Shipping on LiteRT-LM

`python -m mustachio export <adapter>` merges the adapter into the text-only
weights (in the multimodal key layout the converter expects) and runs
`litert-torch export_hf`. Conversion needs Linux: `litert-torch` 0.10.0,
`tensorflow`, `litert-lm-builder==0.18.1` (0.19 dropped a name the
converter imports) and `jax<0.12.1` (`litert-torch` does not pin it; 0.12.1
emits StableHLO the converter cannot serialise). With transformers 5.25,
`export` sets `USE_HUB_KERNELS=0` for the converter, so that it traces the
plain PyTorch modules. `python -m mustachio install --activate` then registers
the bundle with the feast AI TUI.

### Quantisation is the step that can lose the fine-tune

The recipe was chosen on the dev split, with the `v0` adapter, never on the
suites. 200 dev turns per row; the first two rows share one set of turns
(`data/v0`'s dev split), the last three another (`data/v2`'s):

| Recipe | What it does | Bundle | Dev exact | Calls the runtime could not parse |
| --- | --- | --- | --- | --- |
| `dynamic_wi4_afp32` (the converter's stock recipe) | int4, channel-wise, every weight | 2,550 MB | 65.0% | 21 |
| **`gemma4_mixed48_b32`** | int4 **block-wise (32)**, int8 for the per-layer embedding projection | 2,860 MB | **95.0%** | 0 |
| `gemma4_mixed48` | the same, channel-wise | 2,571 MB | 64.5% | 15 |
| `gemma4_mixed48_hr` | Hadamard-rotated int4 | 2,657 MB | 86.5% | 0 |
| `gemma4_mixed48_b32` (same turns as the two above) | | | **90.0%** | 0 |

Channel-wise int4 breaks this model visibly: garbled queries ("yakça",
"mücvebik çorbası"), a truncated tool name, a doubled quote token that
LiteRT-LM's own parser rejects. Block-wise scales cost 290 MB and keep the
model (for the final model the dev table in section 5 has both sides). The
recipes are `ai_edge_quantizer`'s own Gemma 4 recipes;
the converter's CLI rejects them by name, so they are shipped flattened to
JSON in `assets/recipes/` and passed as a file.

### Speed against Google's own bundle

Same machine (i5-14600KF), 4 threads pinned, the `v2` prompt, through feast
AI's LiteRT engine:

| | Google's text-only bundle | **mustachio `final`** |
| --- | --- | --- |
| Size | 2,256 MB | 2,862 MB |
| Static prompt (1,496 tokens), once per app start | 5.0 s (345 tok/s) | 7.6 s (205 tok/s) |
| First token of a live turn (~45 tokens read) | 0.5 s | 1.0 s |
| Decode | 16-21 tok/s | ~10 tok/s |

Google's decoder was *trained* into a mixed 2/4/8-bit scheme
(`quant_method: gemma`) the public converter does not produce; ours is
quantised after training with float activations, and it is slower. One part
of the gap was a setting: a single `prefill_256` signature made every request
read 256 tokens however short (1.9 s to the first token of a 21-token tool
result, 9.7 s for the static prompt). The export now carries `prefill_128`
and `prefill_1024`, as Google's does: 1.0 s and 7.6 s.

With the settings the TUI was left in (2 threads, a 3 GB device with the RAM
ceiling on, so the weights stream through 2,150 MB): the static prompt takes
20 s once, decode is 7.4 tok/s, and a turn with a tool takes 8-10 s (the call,
the tool, the sentence).

### What the runtime does, measured through the engine in `feast_ai`

| Finding | Consequence |
| --- | --- |
| A new conversation created from a history re-reads all of it (14 s for 2,650 tokens at 4 threads) | the worker keeps the conversation: `live` (only the new message is read), `clone` (a new chat on a prefilled prompt), `replay` (the app rewrote history) |
| Prefix reuse only happens between clones of one base conversation with identical creation parameters, `max_output_tokens` included | the warm-up must use the settings of the real turns |
| A malformed call is an exception (`Failed to parse FC tool calls`) with the raw text inside | the worker recovers the text and reports a parse error instead of failing the request |
| The app's checks may edit a call's arguments or the sentence after a result | those two do not count as a different conversation; anything else is replayed |
| A history window that drops one turn per message replays on every message | the window is sized in text and moves rarely, by half (`native.window`) |
| The first load writes an XNNPack weight cache next to the bundle (752 MB for Google's, 1,310 MB for ours with two prefill signatures); three processes doing it at once corrupt it and segfault | load once before running in parallel; on flash the model costs 2.86 + 1.31 GB |
| Built-in constrained decoding (`LL_GUIDANCE`) | changed nothing in our tests; the guard does the job |
| A Windows venv's `python.exe` is a launcher stub | pin and cap the real interpreter (`engine.server.worker_python`) |

---

## 8. Smaller with no intelligence cost: the vocabulary trim

```
python -m mustachio trim --count                     # count the corpus (1.3 GB download, once)
python -m mustachio trim --cost 0,1,2,5,20,100       # bits per character on held-out text (GPU)
python -m mustachio trim --bundle …/model.litertlm --min-count 1
python -m mustachio trim --compare BEFORE.json AFTER.json   # two eval reports, turn by turn
```

Three tables in the bundle have one row per vocabulary token (token
embeddings, per-layer embeddings, the output layer): 1,774 MB of the
2,862 MB. The vocabulary covers a hundred languages, and the app needs two.
The transformer never sees a token id, only rows of these tables, so a row
nobody's text uses can go (`mustachio/trim.py`, `tflite_edit.py`):

1. **Count** what Turkish and English text uses: Wikipedia, film subtitles,
   place reviews, tweets and Reddit (both languages, 3.5 billion characters,
   892 M tokens), plus our own training conversations, prompts and the app's
   sample world. A tenth of every source is held out. The text is only
   counted, never trained on.
2. **Choose** the rows: every token seen at least once (182,499), the ones
   that are always kept (specials, bytes, digits, punctuation: 5,673) and
   every token needed to build those through the tokenizer's merges
   (+4,872). That is **189,433 of 262,144 rows (72.3%)**.
3. **Rewrite the tokenizer** so that it can no longer produce a dropped
   token. A word that used one is split into smaller kept pieces.
4. **Cut the rows** out of the three `.tflite` sections and pack the bundle
   again. Token ids do not change: each table keeps its rows in order behind
   a 262,144-entry `GATHER`, so the runtime, the stop tokens and the app are
   untouched. The logits of dropped tokens are fixed at -1e4, so the model
   cannot emit them. Every kept row is copied bit for bit, and no weight of
   the transformer changes.

| Section of the bundle | Before | After |
| --- | --- | --- |
| per-layer embeddings | 1,321 MB | 956 MB |
| token embeddings | 226 MB | 165 MB |
| decoder (`prefill_decode`, which holds the output layer) | 1,308 MB | 1,247 MB |
| tokenizer | 5.5 MB | 3.5 MB |
| **bundle** | **2,862 MB** | **2,372 MB (-17.1%)** |
| XNNPack cache written at first load | 1,310 MB | 1,247 MB |
| **on flash, bundle + cache** | **4.17 GB** | **3.62 GB** |
| resident memory after a 160-token answer (4 pinned cores) | 1,879 MB | 1,779 MB |
| decode, median of 8 answers of 160 tokens | 10.2 tok/s | 10.3 tok/s |

What it costs, measured:

| Check | Result |
| --- | --- |
| Held-out text (98 M tokens) that used a dropped token | 1,596 tokens, **16.3 per million**, re-split into kept pieces |
| Tokenisation of the dev split's and the suites' user messages | 0 of 1,396 texts change |
| Bits per character on held-out text, 9 sources, bf16 model | -0.11% to +0.01% (no source got worse by more than noise) |
| Replies on the four suites, raw and guarded (2 × 257 turns) | **514 of 514 the same text** (exact 249 → 249, 252 → 252) |
| Replies on 300 dev turns | **300 of 300 the same text** |

The threshold was measured too. Keeping only tokens seen 100 times
(106,212 rows) starts to cost English Wikipedia (+0.94% bits per character).
At 20 (132,419 rows) the cost is still under 0.1%, but those tokens were
seen in our counting sample only, so `--min-count 1` is the default: the
cheapest setting that the evidence says is free.

The trimmed `final` bundle is published next to the full one as
`mustachio-e2b-trim.litertlm` in
[osman-yahya/mustachio-e2b](https://huggingface.co/osman-yahya/mustachio-e2b).

---

## 9. The feast app's contract: `mustachio-app`

```
python -m mustachio appdata draft --name app --size 15000 --dev 600 --seed 11
python -m mustachio appteacher --jobs ~/.feast-ai/mustachio/data/app/jobs.jsonl --tp 2 --kv-fp8   # GPU
python -m mustachio appdata merge --name app
python -m mustachio apptrain --run app-lora --mode lora --save-every 2500                  # GPU
python -m mustachio apptrain --run app-freeze --mode freeze --freeze-layers 25 --lr 2e-5 --save-every 2500
python -m mustachio appeval --adapter ~/.feast-ai/mustachio/runs/app-lora/adapter --suites suite,dev --limit 200
python -m mustachio appeval --delta ~/.feast-ai/mustachio/runs/app-freeze/full --suites suite,dev --limit 200
python -m mustachio export ~/.feast-ai/mustachio/runs/app-lora/adapter --name app-lora   # Linux: merge + convert
python -m mustachio appeval --bundle ~/.feast-ai/mustachio/build/litert-app-lora/model.litertlm --suites suite,dev --limit 100
python -m mustachio trim --bundle ~/.feast-ai/mustachio/build/litert-app-lora/model.litertlm
python -m mustachio trim --compare <report of the full bundle> <report of the trimmed one>
python -m mustachio install ~/.feast-ai/mustachio/build/litert-app-lora-trim/model.litertlm --activate   # agent mode "app"
```

Sections 2-7 trained a model on a contract this repository designed. The
feast app then wrote down the one it serves (branch `mustachio-ai-memory`,
3 Dec 2026), and a fine-tune cannot bridge the two:

| | `final` (sections 2-7) | the app's contract |
| --- | --- | --- |
| Tools | 15, named after feast AI's registry | **16**, named and shaped by the app: 9 always, 7 more with memory on |
| Referring to things | ids (`r_12`) from results | **codes** (`R1`, `F1`, `G1`, `L1`) from results or from lines the app adds to the message; a code the chat never contained is rejected |
| Acting | a confirm-first send | **cards**: drafting, sharing and saving only show a card, the user presses Gönder or Kaydet |
| The user's message | a `[ctx]` line | `(Şu an: …)`, `(Hafıza: …)` with memory, then code lines (`(2. sonuç: R2=…)`, `(Orası: …)`, `(Arkadaş kodları: …)`) |
| Tools offered | all, static | a keyword selector picks a subset per message when memory is on |
| Limits | | 3 sentences after a result, 3 tools per message, 2,048 tokens of context |
| Static prompt | 1,454 tokens | 995 (memory off) / 1,745 (memory on, all 16) |

The contract lives in `feast_ai/agent/contract.py` (prompt, tools, lines,
the app's validator and reply check), shared by the generator, the
evaluation and the TUI, so all three render the same string. What a message
looks like to the model:

```
(Şu an: Perşembe 29 Ekim 2026, 20:00)
(Hafıza: bugün 2026-10-29 Thu; geçmiş konuşmalardan)
- alerji: yer fıstığı (2026-10-01 tarihinden beri)
ikincisinin menüsünü atar mısın, Emre'ye de gönder
(Arkadaş kodları: F1=Emre Yılmaz)
(2. sonuç: R2=Bereket Döner)
```

→ `get_menu{ref:"R2"}`, the menu, `share_restaurant{ref:"R2", to:"F1"}`,
the card, one sentence that says the card is waiting for the button.

### Better examples: a world behind every conversation

The first generator (section 3) wrote one request per template and invented
a result per call. Its examples were right but thin: a result never had to
agree with anything. `mustachio/appgen.py` keeps the rule that the label
exists before the sentence, and builds every conversation inside a
simulated neighbourhood (`feast_ai/agent/world.py`, `random_world`):
34 restaurants with menus, hours, campaigns and posts, the user's friends,
groups, saves, visits and tastes. Calls are **executed** against it, so:

- a menu holds the dish the search found, "closed" matches the clock, a
  walking time matches the distance, an empty result happens when the world
  has nothing;
- conversations **refer back**: "ikincisinin menüsü" gets the app's
  `(2. sonuç: R2=…)` line, "oraya kaç dakika" gets `(Orası: …)`;
- one message can need **up to three tools** ("en yakın pideciyi Kaan'a at":
  search, then share the first result);
- the **memory block** carries the user's diet and the app's resolution of a
  date phrase (`'Geçen hafta' = 2026-10-19..2026-10-25`), which the labels
  use;
- turns that need **no tool** follow the contract: the time from the
  `(Şu an: …)` line, an order or a reservation refused, an unknown friend or
  restaurant said plainly;
- every **reply** is written from that result: at most three sentences and
  three names, never a code, never "gönderdim" after a card, never a dish the
  user's diet rules out.

**The teacher writes the Turkish, code decides what it may keep**
(`mustachio/appteacher.py`). Gemma 4 31B (Google's QAT W4A16 checkpoint, on
vLLM 0.34 over both RTX 5090s) rewrites each user message from an English
description of the scenario, in one of six registers (casual 30%, hybrid
Turkish-English 20%, clean 18%, ASCII-only 12%, rambling 10%, terse 10%), and
rewrites each reply from the tool result. A user rewrite is kept only if
every slot of the label is still in it (the dish, the place, the date phrase,
the friend, the draft's text), it adds no condition the label lacks (a price
word, "açık", a number, a name from nowhere), it stayed Turkish, and the
teacher, asked separately and greedily, judges that it asks for exactly the
described thing. A reply is kept only if the app's own reply check passes
it, plus the facts check (`contract.fact_problems`): a clause that calls a
place open, the nearest or the cheapest must match the result.

| Data (`appdata draft --size 15000 --dev 600 --seed 11`) | |
| --- | --- |
| Conversations drafted | 15,600 (15,000 train, 600 dev), each in its own random world |
| Dropped at the merge | 399 (a sentence within 60% word overlap of a suite sentence), 116 (a held-out entity the teacher brought in) |
| Kept | **14,509 train, 576 dev**; 61,886 supervised assistant messages, 30,611 gold calls over all 16 tools (search_restaurants 10,571 … my_recommendations 342) |
| User messages | 33,873: 21,187 rewritten by the teacher (casual 6,280, hybrid 4,500, clean 4,074, ASCII 2,566, terse 2,119, rambling 1,648), 12,686 left as the template wrote them |
| Rewrites refused | 5,990 of 27,177 asked: 4,030 lost a word that carries an argument ("en yakın", "yürüyerek", restaurant vs dish), 1,045 judged by the teacher not to ask the described thing, 682 brought in a held-out name, 233 lost a slot value |
| Replies | 32,332 rewritten by the teacher, 960 refused (a capitalised word not in the result such as "Özellikle" read as a name, a dish the user's diet rules out, an open/nearest/cheapest claim the result contradicts, not Turkish), 1,541 template sentences |
| Tokens | 60,920 training samples (one per supervised message, history cut to the 2,048-token window for 7,588 and skipped for 973); 20.2 M tokens after the shared prompt, 1.76 M of them supervised (78 M counting the prompt every time) |

A reading of the merged data: the comparatives the code does not check
("daha yakın", "daha ucuz") hold in 634 of 669 clauses that name one place
against the others the reply names; the 12 of the rest I read compare within
a subset ("of the open ones") or use "daha uygun" for "more suitable". The
teacher's taste shows: a fifth of the replies end in "afiyet olsun", and the
hybrid register leans on "place" and "check eder misin".

**Held out, as before.** `mustachio/appsuite.py` runs 51 conversations
(76 turns, 68 gold calls, 13 turns with no tool) in the app's own sample
neighbourhood (Kadıköy, Thursday 29 October 2026 20:00, the contract's
examples): none of its restaurants, people, groups or places exists in any
training world, and a training sentence that shares 60% of its words with a
suite sentence drops its conversation. Each turn is judged on its calls (tool,
arguments, codes, in order) and its reply (words it must and must not
contain, plus the contract's reply check).

### LoRA or freezing

LoRA does not make the shipped model bigger: the adapter is merged
(`W + BA`) before export, so the bundle has exactly the base model's
parameters. What LoRA does change is *every* matrix it touches: all 35
layers move off the values Google's quantisation-aware training left them
at, and post-training int4 must re-quantise all of them (section 7 shows
that this step is where a fine-tune can be lost). Freezing is the
alternative that keeps most of the model exact:

| | `--mode lora` | `--mode freeze --freeze-layers 25` |
| --- | --- | --- |
| Trained | rank-16 adapters on every attention and MLP projection | decoder layers 25-34 in full (fp32 master weights, bf16 compute) |
| Unchanged, bit for bit | nothing once merged | embeddings, the per-layer embedding table, layers 0-24 |
| Trainable parameters | 24.2 M | 649.7 M (layers 25-34 and the final norm) |
| Saved | `adapter/` | `delta.safetensors` (the changed tensors only) |

| One epoch, one RTX 5090 each, same data and order | `--mode lora` | `--mode freeze --freeze-layers 25` |
| --- | --- | --- |
| Learning rate | 2e-4 | 2e-5 |
| Steps (up to 16 samples or 2,048 tokens past the prompt) | 12,431 | 12,431 |
| Time | 65.3 min (0.30 s/step) | 43.8 min (0.20 s/step) |
| Peak GPU memory | 23.6 GB | 23.3 GB |
| Dev loss (2,349 targets, 0.930 before) | 0.143 | 0.170 |
| Dev targets reproduced exactly, teacher-forced (6.1% before) | 54.3% | 53.5% |
| of them calls (12.2% before) | 99.3% | 98.0% |

Sentences are rarely reproduced word for word (9%: the teacher wrote them);
the evaluation below judges them by the contract's checks instead.

Freezing is a third faster per step: no gradient flows below layer 25.

### Results

Scored with `appeval`: the suite (76 turns, the sample world, the app's
validator, retries and the 3-tool limit included) and dev (conversations
from training's generator, never trained on; every supervised message in
them, teacher-written sentences judged by the contract's checks, not word for
word). bf16 is the trained weights on the GPU; the bundle is the int4
`.litertlm` on LiteRT-LM's CPU backend.

| | Suite pass | Dev, 100 conversations (380 targets) | of them calls | of them sentences |
| --- | --- | --- | --- | --- |
| Stock Gemma 4 E2B (Google's bundle, text-only) | 40.8% | 55.0% | 33.7% | 76.3% |
| LoRA, bf16 | 94.7% | 98.9% | 99.5% | 98.4% |
| freeze, bf16 | 93.4% | 98.9% | 98.9% | 98.9% |
| **LoRA, bundle** (shipped) | **93.4%** | **98.9%** | **99.5%** | **98.4%** |
| freeze, bundle | 94.7% | 97.6% | 97.9% | 97.4% |

On the same 380 dev targets, quantisation changed 4 of LoRA's answers (2
lost, 2 gained) and 7 of freeze's (6 lost, 1 gained). Freezing kept 25 of 35
layers bit-identical and still lost more: its 10 trained layers moved in full
rank, LoRA's 35 in rank 16. The suite is the opposite by one turn each way
(76 turns: one turn is 1.3 points), so it cannot separate them; the choice is
made on dev, as the quantisation recipe was, and **LoRA ships**. The bundle
is the one section 7 builds (2,862 MB, `gemma4_mixed48_b32`), and the
vocabulary trim of section 8 applies unchanged: on the
app suite and the 100 dev conversations, **456 of 456 answers are the same**
on the trimmed bundle (2,372 MB, 189,436 rows kept, the app data counted
with the rest) as on the full one, and the same again between the GPU box's
CPU and the dev machine's. The trimmed bundle is published as
`mustachio-app.litertlm` in
[osman-yahya/mustachio-app](https://huggingface.co/osman-yahya/mustachio-app)
(the full one is kept locally only).

What the shipped bundle still gets wrong on the suite (5 of 76):

- **The diet on a menu** (2 of 3 diet turns): asked for a menu, it lists
  Fıstıklı Baklava and, in the other turn, Fıstıklı Katmer to a user whose
  memory says "alerji: yer fıstığı", the second time while saying it will
  not recommend it ("Fıstık alerjin olduğu için Fıstıklı Katmer'i sana
  önermiyorum"). On dev it holds in 20 of 22 sentences under a diet, and
  one of the two misses is the same pattern: it names Cevizli Baklava to say
  it will not recommend it to a user allergic to walnuts. The app's reply
  check counts a mention and catches every one of these; whether the app should drop
  ruled-out dishes from `get_menu`'s result before the model sees it is the
  app's call (section 11).
- **A dish taken for a restaurant type, and back** (2): "ali nazik yapan bi
  yer" → `search_restaurants` instead of `search_dishes`, "canım iskender
  çekti" → `search_dishes` instead of `search_restaurants`. Both run and the
  answer is useful; the second is arguably as good as the gold.
- **One argument too many** (1): "Geçen hafta Moda'da ne yemiştim" adds
  `restaurant: "Moda"` to `my_visits`; the dates are right.

No call was rejected by the app's validator on the suite or on dev (no
unknown tool, no missing argument, no code that was never handed out), and no
reply claimed a card had been sent. A suite turn took a median of 11.2 s on 8
logical cores of the GPU box's CPU (prompts up to 1,906 tokens, tool round
trips included); decoding is section 7's speed, same architecture and recipe.

**The part-2 model on this contract.** `mustachio-e2b` (sections 2-7, its
untrimmed bundle), run on the same suite with the same lines, tools and
validator, passes **60.5%** (stock 40.8%, `mustachio-app` 93.4%;
`runs/eval/app-e2b-on-app-suite.json`). Its sentences carry over: 92.1% of
its replies pass the app's reply check (stock 72.4%). Its calls do not
follow the app's conventions: 11 of its 30 misses search dishes where the
suite wants restaurants ("tantuni yiyebileceğim bir yer söyle" →
`search_dishes`), it fills `cuisine` where the suite uses `query` and adds
dates nobody asked for, and twice it passed a code of the wrong kind
(`friend_ref:"G1"`, `restaurant_ref:"G1"`), which the validator rejected. It
never draws the share card of "en yakın kebapçıyı Can'a gönder". On the
same 100 dev conversations (`app-e2b-on-app-dev.json`) it scores 77.6% of
380 targets (stock 55.0%, `mustachio-app` 98.9%): sentences 93.2%, calls
62.1%, with 24 calls missed and 11 invalid (stock 70 and 6). So a fine-tune
on one contract helps on another only as far as the two agree.

Two scoring fixes were made after the bf16 run and before the bundle runs, and
the bf16 numbers above are re-scored with them from the saved answers (nothing
regenerated): the suite applied the diet rule to every reply, so the one
correct answer to "Emre bana ne göndermişti" (Adana Kebap) failed it, while
the contract says *don't recommend* and training applies it to
recommendations only (`contract.REPORTS` now exempts replies about visits,
shares, posts and saves); and the dev split never checked the diet at all
(it now uses the avoid lists the draft recorded, `appeval.dev_avoid`). The
same bug was in the TUI, which exempted every dish the *reply* named, so its
diet check could not fire.

### Looped transformers: considered, not adopted

A looped (recurrent-depth) transformer runs one block of layers several
times with shared weights, buying depth without parameters. Two native
looped families exist (Ouro 1.4B and 2.6B, pretrained on 7.7T tokens), and
three ways to *retrofit* a loop into a pretrained model. The one paper on
tool calling (Popescu et al., 2026) fine-tuned released retrofits of
Llama-3.2-1B and OLMo-2-1B and reports BFCL (single turn) overall 21.4 →
32.9 and 39.1 → 41.8 at a fixed depth of 8 loops, but API-Bank got worse
(Llama's parse rate 55.3 → 43.4, OLMo's call accuracy 37.1 → 34.0).

It does not fit this model, for four measured or stated reasons:

1. **A phone decodes at memory bandwidth, and every loop re-reads its
   block.** With the loop over half the depth, a token costs (1+T)/2 of a
   base forward: 2.5× at 4 loops, 4.5× at 8 (Shapiro, 2026, also measures
   latency rising linearly per loop). The bundle decodes at about 10 tok/s
   on four desktop cores; with 4 to 8 loops that becomes 2 to 4 tok/s.
2. **The retrofits that work were retrained on 26-52 B tokens** (McLeish et
   al., 2025); this data is 20 M tokens past the shared prompt (78 M
   counting the prompt every time), 300 to 2,500 times less. The cheap retrofit
   (Shapiro, 0.5B, an identity first loop so that one loop *is* the base
   model) was shown on synthetic chains only, and its author says general
   reasoning "remains unproven". Trained to 32 loops, McLeish's model falls
   from 26.6 to 5.6 on GSM8K when run with one.
3. **Nothing covers Gemma 4 E2B's architecture.** None of the papers has
   per-layer embeddings or cross-layer KV sharing (this model's upper layers
   reuse the lower layers' keys and values), none says how the KV cache is
   kept across loops at decode time, and LiteRT-LM and its converter export
   a fixed graph with no loop.
4. **It is not where the errors are.** The misses of sections 5 and 9 are a
   word cut short, a dish read as a name, a wrong tool for a vague request:
   wording, not depth of composition.

The size-side cousin, Relaxed Recursive Transformers (shared layers plus a
small per-loop LoRA to *shrink* a model), needs uptraining too; the
vocabulary trim of section 8 removed 490 MB with no training at all.

Sources: [Popescu et al., Looped Language Models Improve Compositional Tool
Calling](https://arxiv.org/abs/2608.18171) ·
[Shapiro, Retrofitting Recurrent Depth into a Pretrained Language
Model](https://arxiv.org/html/2608.11233) ([code](https://github.com/mshapiro123/recurrent-qwen-svgd)) ·
[McLeish et al., Teaching Pretrained Language Models to Think Deeper with
Retrofitted Recurrence](https://arxiv.org/abs/2511.07384) ([code](https://github.com/mcleish7/retrofitting-recurrence)) ·
[Ouro: Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741) ·
[Mixture-of-Recursions](https://arxiv.org/abs/2507.10524) ·
[Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672) ·
[Looped Language Models: A Survey and Meta-Analysis](https://www.preprints.org/manuscript/202610.1404).

### The app mode in the TUI

`python -m mustachio install <bundle> --activate` registers the bundle as
`mustachio-app` and sets the agent mode `app` (`Settings.app_memory` turns
the memory block and the seven memory tools on or off).
`feast_ai/agent/appchat.py` plays the app's part on the contract's sample
neighbourhood at the real clock time: it writes the lines around the user's
text (friends by first name, "ikincisi", "orası", a venue it cannot find),
picks the tools, checks every call with the app's validator before running
it (one retry after a rejection, as the app allows, and at most three tools),
and checks the sentence. It repairs nothing: a problem is shown under the
reply and recorded in the session report, except the contract's own rule
that a card's `say` sentence replaces a reply that claims the action was
done.

**The tool selector decides what the model can do.** With memory on, the app
sends a keyword-chosen subset of the 16 tools, and a tool left out cannot be
called. The suite and training always add the tools a turn needs, so they
measure the model and never a selector miss. The TUI showed one: "geçen
hafta nereye gitmiştim" matched no keyword, `my_visits` was not offered, and
the model said, correctly, that it could not see the history.
`contract.SELECTOR_RULES` is this repository's reading of the app's rules,
not the app's Dart code: it offered the needed tools on 17 of the suite's 25
memory turns with a call. Past-tense stems ("gittim", "yemiştim",
"göndermiş", "önermiştin"), "bana göre" and a search alongside `get_menu`
bring it to 25 of 25; they were written after seeing those misses, so that
figure is not held out. Rerun with the widened selector (the subsets the TUI
now sends), the shipped bundle passes 93.4% of the suite (the same five misses; the offered subset changed on 6 turns) and the stock
model 40.8%, both as before. No retraining was needed: training already varies the
offered subset. The app's own rules should be checked against the suite's
memory sentences: on the phone, a miss there is an error no model can
recover from.

## 10. On the phone: the GPU, memory and the app's own loop

The feast app reported three problems with `mustachio-app` on phones: worse
answers than this README's numbers, a broken GPU mode, and crashes for
memory on several iPhones and Androids. Four parallel investigations
(2026-12-15/16) reproduced them on the desktop, with Python LiteRT-LM 0.19.1
and with the app's own build, 0.18.0-h. Their reports are in
`~/.feast-ai/mustachio/runs/fanout-2026-12-16/`. They found one cause in the
runtime, one in the app's defaults, one in the export and two small ones in
the app's code, and none in the trained weights.

**The GPU: float16 activations.** LiteRT-LM runs a GPU at float16 by
default. Gemma 4's decoder casts the INT32 position to float before RoPE, and
at float16 a position past ~2,048 is no longer exact, so the model miscopies
digits and names. The test: 25 of `appeval`'s prompts, asked after two earlier
conversations (1,772-2,658 tokens), greedy, WebGPU on an RTX 5070:

| | Identical to the CPU | Wrong call | A number the prompt never had |
| --- | --- | --- | --- |
| GPU float16 | 12 of 25 | 2 (`max_price:40` for 400) | 4 of 25 |
| GPU float32 | 24 of 25 | 0 | 0 of 25 |

- **Where it fails:** all eight wrong float16 outputs came from prompts over
  2,048 tokens.
- **Not our model:** Google's own bundle fails the same way, and the trimmed
  and untrimmed bundles give the same bytes. The fine-tune, the recipe and the
  trim are not the cause.
- **Upstream:** it is LiteRT-LM #3913, fixed by LiteRT #12954 (merged
  2026-12-10). Neither runtime has the fix.
- **Cost of the fix:** float32 takes +2.99-3.08 GB of GPU memory for this
  bundle, against +2.08-2.10 GB at float16.

**Memory: the GPU-first default.** The app tried the GPU first. On a phone,
GPU memory is app memory: iOS counts Metal buffers in `phys_footprint`.

| Backend | Counted memory |
| --- | --- |
| GPU, float16 | ~2.8 GB (485 MB private + 2,162 MB dedicated + 182 MB shared, on the desktop card) |
| GPU, float32 | ~3.7 GB |
| CPU | ~1.0 GB private: 989 MB warm, 1,141 MB on the load that builds the XNNPack cache |

A 4 GB iPhone allows an app about 2.1 GB. The GPU load alone is over that
limit, so the app would be ended before its CPU fallback could run. This is
inferred from the desktop measurements and the reported limits; no device log
shows it yet.

**What the bundle dirties, and the window edit.** On a 1,929-token prompt
the CPU holds 1,019 MB of private memory:

- 690 MB of `prefill_1024`'s activation buffers;
- 151 MB of fp32 KV cache for 4,096 positions.

Both sizes are fixed by the export (`export.py`: `CACHE_LENGTH = 4096`,
`--prefill_lengths=128,1024`). The app's `max_num_tokens=2048` changes neither
(measured). `python -m mustachio window` (`window.py`) re-shapes the decoder to
a 2,048-token cache and a 512-token prefill without touching a weight:

| CPU, 4 threads, 1,929-token prompt | Original | `--cache 2048 --prefill 512` |
| --- | ---: | ---: |
| Private memory, 0.19.1 | 1,018-1,021 MB | 425-432 MB |
| Working set, 0.19.1 | 2,443-2,446 MB | 1,850-1,857 MB |
| Private memory, the app's 0.18.0-h | 1,014-1,017 MB | 423-425 MB |
| Prefill / decode, paired runs | 1× | ~1.2× |
| App suite | 93.4% | 93.4%, 76 of 76 replies identical |
| Dev (380 targets) | 98.9% | 98.9%, 377 of 380 replies identical |

- **The 3 dev differences:** all are prompts at the 2,048-token edge. The
  original stops at the same place when it runs with the app's window.
- **Where it ships:** on Hugging Face as `mustachio-app-c2048.litertlm`. It
  is the file the app downloads since 2026-12-16.
- **Reproducible:** `window` rebuilt it from the installed bundle. The result
  matches the published file in every byte except 41 that `litert-lm pack`
  stamps (a fresh uuid and the time).

What it leaves:

- **The 1,247 MB XNNPack cache.** It is clean and file-backed. Google's is
  788 MB: its QAT decoder has int2 MLPs and output layer and no block scales.
  Only training can close that ~460 MB gap.
- **The per-layer embedding table.** It is only mapped: 6 MB resident.

**The app's loop.** The parts that match:

- **Input:** the first message reaches the model byte-identical to training
  (5 of 5 rendered prompts).
- **Sampling:** the app's sampler (T 0.4, top-k 40, top-p 0.95) and its
  always-on constrained decoding changed no call. Six full suite runs all
  scored 93.4%, with the same calls on 76 of 76 turns.

Two gaps in the app's code did matter, and both are fixed in the app:

- **The selector:** with memory on, it left out the needed tool on 3 of the
  suite's 25 memory turns ("geçen hafta nerede yedim", "bana göre bi yer
  öner"). It now covers 25 of 25. That figure is not held out: the stems were
  written after the misses.
- **`(Orası: …)`:** it followed the first restaurant the answer named.
  Training uses the restaurant the last tool ran on.

One part is untrained but measured harmless on the suite. When the app
reopens a conversation, it carries the last turns as one
`(Önceki konuşma: …)` block. With it, 24 of 25 follow-up turns pass, as in
the eval; without it, 23.

**What the app changed** (feast-mobile, branch `fanout/merged`):

- **Backend:** CPU by default. The GPU runs only when picked: one attempt, at
  float32, with no fallback.
- **Memory check:** before every load it reads the free memory (iOS
  `os_proc_available_memory`, Android `availMem − threshold`). If the model
  does not fit, it refuses and shows both figures, instead of being killed.
- **Release:** the model is released when the chat closes with under 600 MB
  free.
- **Caches:** LiteRT-LM's caches are deleted with the model.
- **Window:** fixed at 2,048 tokens.

**Checked end to end in the app's own loop.** The app's live harness ran
both bundles (`test/live/mustachio_live_test.dart` on the merged branch).
The setup:

- **The app's code:** its `AgentLoop`, tools, selector and validator.
- **Runtime:** LiteRT-LM 0.18.0-h on Windows, CPU, greedy, context 2,048.
- **Conversations:** the 17 in the app's own quality suite that follow up or
  end in a card, 43 messages. 38 of the 43 reopened the conversation; the
  longest prompt was 1,508 tokens.

The results:

- **Same answers:** all 43 answers were the same text with the same calls.
- **Same score:** both bundles passed 37 of 43 messages.
- **Speed:** the median message took 10.0 s on the original and 8.2 s on the
  2,048-token bundle (sequential runs, not paired).

The 6 misses are the model's, the same in both:

- asked the price of a dish at a restaurant that does not serve it, it
  listed the menu instead of saying so;
- a place search dropped the earlier "mantı", and the menu after it was the
  wrong place's;
- two drafts left out what the user added (the place, the time);
- after "Gönderdin mi?" it wrote the draft again.

## 11. Open items, in order

1. **Train on what the app sends now** (section 10). The app added things
   after the contract snapshot, and the model never saw them:
   - the `(Önceki konuşma: …)` block it carries into a reopened conversation;
   - hint lines and notes such as `(En yakını: …)`;
   - result keys such as `asked`, `cheapest` and `place`;
   - its memory-block wording;
   - the retry after a rejected call (no training conversation has one;
     nothing was rejected on the suite or dev, so it was never needed).

   They measured harmless or were not measured. The next data should contain
   them, and the 6 misses of the app's own quality suite (section 10): a dish
   carried across a follow-up, a draft edited after it was written.
2. **The app's tool selector** (sections 9 and 10). The app now offers the
   needed tool on 25 of the suite's 25 memory turns. That figure is not held
   out. `appeval` always adds the gold tools, so it never counts a selector
   miss. It should, and `contract.SELECTOR_RULES` should follow the app's
   Dart rules.
3. **The diet on menus** (section 9: 2 of 3 suite turns, 2 of 22 dev
   sentences). The app could drop the dishes a user's diet rules out from
   `get_menu`'s result before the model sees it: the result's shape stays
   the same, so no retraining. Or more menu-under-a-diet conversations in
   the next data.
4. **Close the speed and cache gap.** Path B: Google's bundle (their trained
   quantisation) plus the LoRA as a runtime adapter
   (`LoraRankConfig`/`LoraConfig` exist; the adapter file format and training
   against the mobile-QAT base are unverified). Or QAT with the converter's
   block-wise scheme. Either would also remove most of the 460 MB by which
   our XNNPack cache exceeds Google's (section 10).
5. **A phone.** Every number here is from a desktop, with pinned cores:
   - the window edit;
   - the app's memory check;
   - the GPU fix.

   The feast AI budget profiles (and its RAM ceiling) apply to this engine
   too, but no bundle has run on a device yet. The first phone run should
   record what the system counts at the first long turn: iOS
   `phys_footprint`, Android PSS.
6. **The GPU at float16 again.** Two routes would let `GpuSupport` drop
   float32, which costs ~0.9 GB and ~45% of prefill speed:
   - a LiteRT-LM release in the app's package that includes LiteRT #12954;
   - a re-export whose RoPE position is exact at float16.

   Before switching, rerun the long-prompt and copy tests at float16.
7. **`appeval`'s window.** It runs bundles at `max_num_tokens=4096`
   (`appeval.py:123`), while the app runs 2,048 tokens. It can therefore
   score a turn the app cannot run: 1 of 380 dev turns. Setting it to
   `contract.CONTEXT_TOKENS` would match the app.
8. **Real tools.** The TUI's tools are `mock.py`. Result shapes are a
   contract between the app and the model (`mock.*_item`): changing a key
   means regenerating the data.
9. **Trim further, on a phone's corpus.** Section 8 keeps every token seen
   once in 3.5 billion characters. Real typed messages from the app would
   allow a higher threshold to be measured, not guessed.
10. **Real user logs** for what templates and a teacher cannot write, and a
   suite nobody on the project wrote.
11. **Replay cost.** When the guard turns a call into text, or the window
   moves, the whole chat is read again. LiteRT-LM has no call to append
   history without generating; a saved KV state per conversation would
   remove it.

Sources: [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4),
[litert-community/gemma-4-E2B-it-litert-lm](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm),
[Gemma 4 on LiteRT-LM](https://developers.google.com/edge/litert-lm/models/gemma-4),
[LiteRT-LM file builder](https://developers.google.com/edge/litert-lm/file_builder),
[Gemma 4 QAT](https://blog.google/innovation-and-ai/technology/developers-tools/quantization-aware-training-gemma-4/),
[Google's LoRA example for this model](https://huggingface.co/litert-community/gemma-4-E2B-it-nepali-lora).
