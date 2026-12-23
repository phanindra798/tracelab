# Running models for free

| Where | Use it for |
|---|---|
| Kaggle, 2 x T4 GPU | the main experiments (4B and 9B models) |
| Your own laptop | tests and overnight runs with a small model |
| Groq free plan (100 requests a day per model) | a small comparison with a large model |

Always start with the speed test. It plays 5–10 episodes and prints how many hours 250, 300 and
4,850 episodes would take on that computer.

## Kaggle

1. New notebook. In the settings on the right: **Accelerator: GPU T4 x2**, **Internet: On**.
2. Paste this into a cell and run it:
   ```
   !git clone -q https://github.com/phanindra798/tracelab /tmp/tracelab || git -C /tmp/tracelab pull -q
   !cd /tmp/tracelab && python scripts/kaggle.py
   ```
   For the pilot, add `--plan pilot` (about 2 hours), `--plan pilot2` (about 1 hour), or `--plan main1` and `--plan main2`
   (about 7 hours each) at the end.
3. When it has finished, download `tracelab-<plan>.zip` from the **Output** panel.
4. Stop the session. Idle time also uses up the weekly GPU hours.

## Windows laptop

1. Install the tools once (PowerShell), then close PowerShell and open it again:
   ```powershell
   winget install --id Git.Git -e
   winget install --id astral-sh.uv -e
   winget install --id Ollama.Ollama -e
   ```
2. Open the Ollama app, go to its settings, and move **Context length** to **8k** or more. With the
   default (4k on small GPUs) Ollama silently drops old messages, so TraceLab refuses to run.
3. Get the code and a model:
   ```powershell
   git clone https://github.com/phanindra798/tracelab
   cd tracelab
   uv sync
   ollama pull qwen3.5:4b
   ```
4. Plug in the charger and run the speed test:
   ```powershell
   uv run tracelab run --config experiments/speed_test.yaml --model qwen3.5:4b --reasoning-effort none
   ```

`gpu_share` in the first line shows how much of the model fits on the graphics card. Below 1.0, the
rest runs on the processor, which is much slower. Then try `qwen3.5:2b`.

## Long runs

- `--max-minutes 600` starts no new episode after 10 hours.
- `--resume --run-id <id>` continues a stopped run and repeats only episodes that failed for
  technical reasons.
- `--workers 4` plays 4 episodes at the same time (only useful if the GPU has room).

After a run:

```bash
uv run tracelab label results/<run_id>
uv run tracelab compare results/<run_a> results/<run_b>
```
