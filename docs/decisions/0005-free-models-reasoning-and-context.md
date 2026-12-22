# 0005 — Free models, reasoning in the history, and context size

**Status:** accepted for free compute (owner chose Kaggle on 2026-12-22); the new error code* still
needs the owner's OK · 2026-12-22

## Decisions
1. **Models run on Kaggle** (2 x T4) and on the owner's laptop through Ollama. Groq's free plan is used
   only for a small comparison with a large model. The paid plan stays an option.
2. **The model gets its own earlier `reasoning` back** in the chat history. OpenAI's guide for gpt-oss
   says missing reasoning can hurt tool calling. Tested: Groq accepts the field `reasoning` and the
   prompt grows, so the model sees it. Ollama's source code reads the same field.
3. **A run on Ollama is refused below 8,192 tokens of context.** With less than 24 GB of GPU memory
   Ollama uses 4,096 by default and silently drops the oldest messages when a chat gets longer. Each run
   saves the real context size and the model digest, and lists episodes that came close to the limit.
4. **Ollama's HTTP 500 for a broken tool call counts as a model failure,** like Groq's HTTP 400.
5. **New error code `check_requested`*:** the result of a `done` that `verify` or `nudge` holds back.
   It is only an addition; old traces stay readable.
6. **A `done` is not held when fewer than 2 steps are left.** Otherwise a false claim would turn into
   "out of steps", and `verify` would look better than it is.

## Consequences
- Results are mostly about small models. The report must say so.
- LLM runs from before this change (2026-12-21, and the first two smoke runs of 2026-12-22) are not
  comparable with later ones.
- The random policy now rolls its own dice per episode, so parallel runs are repeatable. The two random
  baselines of 2026-12-22 can be repeated exactly only from commit c5ab6fc.
