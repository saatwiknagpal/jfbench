# BF16/BF16-KV native-streaming reference gate v4

This directory defines a fresh v4 50-case evidence gate for the clean BF16
weights, BF16 KV cache, FlashInfer-attention reference. It is a transport and
evidence integrity gate, not a benchmark score. It never modifies or reuses any
sealed predecessor live attempt.

V4 fixes the remaining pre-gate validation gap: its isolated one-call schema
canary is now a deterministic, dedicated boundary exercise rather than a short
JFBench generation that might never leave reasoning. It asks for at most one
short reasoning sentence followed by `CANARY_OK`, uses temperature `0`, top-p
`1`, and at most 512 new tokens. The canary fails unless the exact effective
output IDs contain token 163607 (`</think>`) with output tokens on both sides,
the response finishes with a native stop, the parsed public final is nonempty,
and native text exactly matches the pinned Kimi slow-tokenizer presentation.
It also requires generic special-token-spacing decode to differ, proving the
specific adjacent-boundary presentation path is actually exercised.

Canary sampling is isolated. It does not modify the 50 gate requests, which
remain temperature `0.6`, top-p `0.95`, thinking enabled, and 32,000 maximum new
tokens with no model seed or request ID. The runner refuses to start the 50-case
gate unless this same runner hash has a positive, locally verified canary seal.

V3 corrects one presentation-mode defect found by replaying sealed v2 case 1.
The deployed Kimi tokenizer is a slow tokenizer, so pinned SGLang routes it
through `decode_without_hf_kwargs`, which calls direct
`tokenizer.decode(token_ids)`. That output is equivalent to
`spaces_between_special_tokens=False`. The v2 runner instead reconstructed the
final native text with `spaces_between_special_tokens=True`, inserting spaces
around adjacent `</think>` and tool markers that the server did not emit.

The panel is byte-for-byte identical to the sealed predecessor panel: eight
historical cases, two duplicate request canaries, and ten hash-ranked cases from
each JFBench tier `n=1,2,4,8`. The runner locally renders the Kimi thinking chat
template, sends exact `input_ids` to native SGLang `POST /generate`, and requests
SSE with one-token stream intervals. The request still passes
`spaces_between_special_tokens=True`; changing it would alter the frozen request
contract. Each of the 50 gate calls is serial. There are no retries, endpoint
helper calls, model-list calls, or judge calls.

The runner retains raw SSE bytes and validates HTTP status/content type, every
prompt-ID echo, native output-ID stream semantics, one final finish reason,
terminal `[DONE]`, completion-token counts, and exact matched-stop handling. The
final native server text must match the pinned Kimi direct/no-spacing decode of
the effective output IDs. Any transport, SSE, schema, parser, or evidence
mismatch fails closed.

Kimi reasoning/content channels are reconstructed independently from token IDs
with the exact precedence of the pinned public nonstream reasoning parser. If a
`</think>` exists anywhere, it wins even when a tool marker appeared earlier:
reasoning is the prefix before the first `</think>` and public content is its
suffix. Only when `</think>` is absent does the first tool-section marker end
reasoning and itself begin public content. Without either transition, public
content is empty.

Transition ordering and positions are established from exact marker token IDs.
Exported channel strings are then sliced from the validated final native server
text, which is authoritative for presentation. Isolated token-slice decodes are
retained only as explicitly named diagnostics. This preserves adjacency such as
`reason</think>answer` instead of fabricating boundary spaces.

Offline self-tests cover adjacent `</think>` and tool boundaries. They also
read-only replay the exact sealed v2 case-1 request/SSE, bound by hashes and file
modes, and prove that its server text is accepted without changing benchmark
scoring semantics.

The compatibility contract is explicitly `separate_reasoning=true`,
`tool_choice=none`, and no tools. Under that contract pinned `serving_chat.py`
does not invoke its tool-call parser, so tool markers after `</think>` or in the
tool-interruption fallback remain raw public content. The official-compatible
export is named `OPENAI_TOOL_NONE_CONTENT_JUDGE_INPUTS.jsonl` to make that scope
unambiguous. A separately labeled, non-official diagnostic export falls back to
the public reasoning channel only when public content is empty.

Normal `stop` outputs missing `</think>`, empty public-content strings, `length`
finishes, and tool-marker model behavior are measured quality observations. They
do not, by themselves, invalidate complete transport/evidence. A successful
integrity gate exports all 50 pinned-public-parser content rows, including empty
responses and untransformed tool markers, plus the separate recovered-channel
diagnostic rows. This runner does not judge them.

Native `/generate` responses do not expose the served-model name. `--model` is
therefore recorded as an evidence label; deployment/checkpoint identity must be
established separately before the live run.

Offline workflow (all sockets are denied):

```bash
PY=/home/ec2-user/code/namazu_quality/jfbench/.venv/bin/python
$PY run_bf16_reference_streaming_gate.py --preflight
$PY run_bf16_reference_streaming_gate.py --self-test
$PY run_bf16_reference_streaming_gate.py --seal-offline
$PY run_bf16_reference_streaming_gate.py --verify-offline-seal
```

The required pre-gate schema canary makes exactly one deterministic native
request and seals it under `schema-canary-live/`. It is never reused as gate
evidence. A positive seal means the exact think-end token and pinned deployed
presentation boundary were exercised and the public final was nonempty:

```bash
$PY run_bf16_reference_streaming_gate.py \
  --schema-canary \
  --endpoint "$ENDPOINT" \
  --model SakanaAI/Namazu-BF16-BF16KV-Reference \
  --expected-runner-sha256 "$REVIEWED_SHA256"
```

Only after independent review of the sealed offline runner should the exact
reviewed hash be used for the 50-call gate:

```bash
$PY run_bf16_reference_streaming_gate.py \
  --run \
  --endpoint "$ENDPOINT" \
  --model SakanaAI/Namazu-BF16-BF16KV-Reference \
  --timeout 7200 \
  --expected-runner-sha256 "$REVIEWED_SHA256"
```

Live evidence is locally tamper-evident, made read-only, and bound to a write-once
anchor outside its run directory. It is not cryptographically immutable on a
host controlled by the same owner. Copy the printed anchor hash to an independent
append-only system to make the evidence externally anchored.
