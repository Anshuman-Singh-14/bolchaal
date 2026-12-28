# bolchaal

Teaches a small language model to understand Hinglish PC commands, on your own graphics card.

| You say | It answers |
|---|---|
| `yaar laptop off kar de, sone ja raha hu` | `shutdown` |
| `ye images chhoti karke zip kar de` | `resize_images files=images ; zip_files` |
| `yt pe kesariya laga` | `music_play what=kesariya where=yt` |
| `obs khol ke replay buffer chalu kar` | `open_app app=obs ; buffer_start` |
| `kya kill tha, clip kar le` | `clip_save` |
| `pc band mat karna` | `none` |
| `band karo` | `clarify` |

(The real output is JSON. This is the short way to write it.)

There is no phrase matching: the model learns the meaning. It **only predicts** actions. Nothing in
this project carries one out.

## Use the finished model

The model isn't published yet. Once it is, install [Ollama](https://ollama.com/download) and Python
3.12, then:

```powershell
uv venv --python 3.12 .venv
uv pip install -e .
.\bolchaal download
.\bolchaal try
```

## Train it yourself

You need Windows, an NVIDIA card with 4 GB or more, 30 GB of free disk space and Ollama.

```powershell
uv venv --python 3.12 .venv
uv pip install -e ".[train,dev]"
.\bolchaal setup      # downloads about 6 GB
.\bolchaal check
.\bolchaal train --practice   # optional: tests every stage in some minutes
.\bolchaal generate   # makes the training data
.\bolchaal review     # correct the exam, look at a sample
.\bolchaal train      # also continues after Ctrl+C, a crash or a restart
.\bolchaal report
.\bolchaal try
```

`generate --again` starts over with new data. The old run and data go to `runs\archive`, and the best
version to `models\saved`. `clean` deletes temporary files. `upload` publishes the model on Hugging Face, after asking.

**Or use the menu:** `.\bolchaal` without a command, or a double-click on `bolchaal.cmd`, shows everything
as numbers and marks the next step.

## How it works

1. `seeds/train.txt` has hand-made sentences with their answers. A local helper model rewrites them.
   Rewrites that lose a detail or change the meaning are thrown out. Slots and spelling changes make
   thousands of examples. The answer always comes from the seed.
2. Each round trains a LoRA on Qwen2.5-1.5B-Instruct and scores it on `seeds/validation.txt`. The next
   round gets extra examples for the weak types and the next settings from `config.toml`. Only a
   better version is kept.
3. The best version is compressed to about 1 GB for Ollama and scored again.
4. `seeds/exam.txt` is used only for the starting score and the final score.

A command counts as right only if every action and every detail is right. A wrong power, close or
clean-up action costs 5 times as much as another mistake.

**Add an action:** add a line in `src/bolchaal/actions.py`, then sentences in the three seed files.

**Limits:** run `.\bolchaal limits` to choose how much GPU memory and CPU it may use, and at which GPU
temperature it pauses. `.\bolchaal limits study` leaves room for a browser, `.\bolchaal limits full` is the
fastest. Stop the training with Ctrl+C and run it again to use the new limits: it continues.

**Watch it:** install the [Training Tracker](https://github.com/Anshuman-Singh-14/training-tracker/releases/latest)
app, then run `.\bolchaal window`. It shows the GPU, memory and temperature, and graphs of the training. It
only reads, so you can open and close it at any time.

**Progress files:** the trainer publishes its progress in `runs\current\`, see [docs/STATUS.md](docs/STATUS.md).

**What you try is remembered:** `try` saves your commands and the answers with
[logloom](https://github.com/Anshuman-Singh-14/logloom) in `personal\logs\`, on your PC only. Type `x` after a
wrong answer to mark it, and see them all with `.\bolchaal mistakes`.

**Make it sound like you:** export some WhatsApp chats without media, put the files in `personal\` and run
`.\bolchaal style`. It counts the spellings, fillers and endings in your own messages, and saves only those
counts in `personal\style.toml`. You can edit that list. The next `generate` uses it. Nothing leaves your PC.

**From kardo:** [kardo](https://github.com/Anshuman-Singh-14/kardo) carries the commands out. Its corrections land in
`personal\learned.txt`, and the next `generate` uses them. Sentences close to the exam are left out.

**Detailed logs** are in `runs\logs\`, one file for each purpose: every training step, score, rewrite, pause,
the PC's health and more. `.\bolchaal logs` lists them and `.\bolchaal logs training` reads one. All warnings
and errors are also in `problems.log`. They stay on your PC.

**Private commands** belong in `personal\`, which git ignores: `.\bolchaal try personal\mine.txt`

## Licences

The code is MIT. The base model [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
and the helper [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) are
Apache 2.0.
