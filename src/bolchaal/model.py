"""Loads the base model in 4-bit, trains a LoRA on it, and asks it questions.

This is the only file that needs a GPU.
"""

import gc
import logging
import math
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path

# Must be set before the next imports. Without these, transformers fetches and runs extra code
# from the internet while it loads a model.
os.environ["USE_HUB_KERNELS"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.utils import logging as transformers_logging

from bolchaal import logs
from bolchaal.actions import Step, from_json, to_json
from bolchaal.config import BASE
from bolchaal.data import Example, batches
from bolchaal.guard import Trouble
from bolchaal.prompt import END, SYSTEM, chat

log = logging.getLogger("bolchaal")
transformers_logging.disable_progress_bar()

BATCH = 16  # examples per update. Always the same, even when the GPU takes them in parts.
MAX_TOKENS = 320
SMALL_BASE = BASE.with_name("base-4bit")
PARTS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


memory_percent = 100  # of the whole card, from config.toml


def limit_memory() -> None:
    """Windows quietly spills into slow normal RAM. A limit gives a clear error instead."""
    free, total = torch.cuda.mem_get_info()
    available = max(0.5, (free - 150e6) / total)
    torch.cuda.set_per_process_memory_fraction(min(available, memory_percent / 100))


def load_base():
    free()
    limit_memory()
    if not SMALL_BASE.exists():  # made once, because it loads much faster than the full one
        four_bit = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            BASE, quantization_config=four_bit, dtype=torch.bfloat16, device_map={"": 0}
        )
        half = SMALL_BASE.with_name("base-4bit-new")
        shutil.rmtree(half, ignore_errors=True)
        model.save_pretrained(half)
        half.rename(SMALL_BASE)
        del model
        free()
    model = AutoModelForCausalLM.from_pretrained(SMALL_BASE, device_map={"": 0})
    model.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    tokenizer.padding_side = "left"
    return model, tokenizer


def free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def is_out_of_memory(error: BaseException) -> bool:
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()


# --- asking ---


def answer(
    model, tokenizer, texts: list[str], system: str, on_step: Callable[[int], None], batch: int = 16
) -> list[list[Step] | None]:
    model.eval()
    end = tokenizer.convert_tokens_to_ids(END)
    answers: list[list[Step] | None] = []
    while len(answers) < len(texts):
        part = [chat(text, system) for text in texts[len(answers) : len(answers) + batch]]
        try:
            inputs = tokenizer(part, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    max_new_tokens=160,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    eos_token_id=end,
                    pad_token_id=tokenizer.pad_token_id,
                )
        except RuntimeError as error:
            if not is_out_of_memory(error) or batch == 1:
                raise
            batch //= 2
            free()
            continue
        new = out[:, inputs["input_ids"].shape[1] :]
        answers += [from_json(t) for t in tokenizer.batch_decode(new, skip_special_tokens=True)]
        on_step(len(answers))
    return answers


def answer_with(adapter: Path | None, texts: list[str], system: str, on_step) -> list:
    model, tokenizer = load_base()
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    try:
        return answer(model, tokenizer, texts, system, on_step)
    finally:
        del model
        free()


# --- training ---


def encode(tokenizer, example: Example) -> tuple[list[int], int]:
    """The whole conversation as tokens, and where the answer starts."""
    question = tokenizer(chat(example.text, SYSTEM))["input_ids"]
    reply = tokenizer(to_json(example.steps) + END)["input_ids"]
    return question + reply, len(question)


def loss_of(model, rows: list[tuple[list[int], int]], answer_tokens: int) -> torch.Tensor:
    """The error on the answer tokens only. Word scores are made just for those, to save memory."""
    longest = max(len(tokens) for tokens, _ in rows)
    ids = torch.zeros((len(rows), longest), dtype=torch.long)
    real = torch.zeros_like(ids)
    learn = torch.zeros_like(ids, dtype=torch.bool)
    for row, (tokens, start) in enumerate(rows):
        ids[row, : len(tokens)] = torch.tensor(tokens)
        real[row, : len(tokens)] = 1
        learn[row, start : len(tokens)] = True
    ids, real, learn = ids.cuda(), real.cuda(), learn.cuda()
    qwen = model.get_base_model()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = qwen.model(input_ids=ids, attention_mask=real, use_cache=False).last_hidden_state
        logits = qwen.lm_head(hidden[:, :-1][learn[:, 1:]])
    wanted = ids[:, 1:][learn[:, 1:]]
    return (
        torch.nn.functional.cross_entropy(logits.float(), wanted, reduction="sum") / answer_tokens
    )


def train(
    examples: list[Example],
    settings: dict,
    memory: dict,
    folder: Path,
    progress,
    heat,
    out_of_time: Callable[[], bool],
    seed: int,
    save_every: float,
    save_state: Callable[[], None],
) -> None:
    """Trains one round and leaves the result in folder/adapter.

    memory is {"part": examples on the GPU at once}. It is lowered here when the GPU runs out of
    memory, and saved with save_state, so the next rounds start with what works.
    """
    torch.manual_seed(seed)
    model, tokenizer = load_base()
    rank = settings["rank"]
    lora = LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.05,
        target_modules=list(PARTS),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    weights = [p for p in model.parameters() if p.requires_grad]
    for weight in weights:
        weight.data = weight.data.float()
    optimizer = torch.optim.AdamW(weights, lr=settings["learning_rate"], weight_decay=0.01)
    # Recomputes some steps instead of storing them. On 4 GB this is also the fastest way, because
    # all 16 examples fit at once (measured: 1 second an update, against 3 in parts of 2).
    model.get_base_model().gradient_checkpointing_enable({"use_reentrant": False})
    model.enable_input_require_grads()

    rows = [encode(tokenizer, example) for example in examples]
    rows = [row for row in rows if len(row[0]) <= MAX_TOKENS]
    per_epoch = math.ceil(len(rows) / BATCH)
    total = per_epoch * settings["epochs"]
    warmup = max(1, total // 20)
    step = _load_checkpoint(folder, model, optimizer)
    progress.stage("train", "Training on the examples.", total)
    if step:
        progress.event("warning", name="resumed", value=step, message="Continuing this round.")
        print(f"  Continuing from step {step}.", flush=True)

    def save() -> None:
        _save_checkpoint(folder, model, optimizer, step)

    steps = logs.channel("training").bind(round=seed)
    steps.info("begins", settings=settings, examples=len(rows), from_step=step, total=total)
    groups: list[list[int]] = []
    groups_epoch = -1
    saved = time.monotonic()
    model.train()
    try:
        while step < total and not out_of_time():
            epoch = step // per_epoch
            if epoch != groups_epoch:
                groups = batches([len(tokens) for tokens, _ in rows], BATCH, f"{seed}-{epoch}")
                groups_epoch = epoch
            batch = [rows[i] for i in groups[step % per_epoch]]
            speed = min((step + 1) / warmup, max(0.05, (total - step) / max(1, total - warmup)))
            for group in optimizer.param_groups:
                group["lr"] = settings["learning_rate"] * min(1.0, speed)
            began = time.perf_counter()
            loss = _update(model, optimizer, weights, batch, memory, progress, save_state)
            step += 1
            steps.info(
                "step",
                step=step,
                epoch=epoch + 1,
                loss=round(loss, 5),
                learning_rate=optimizer.param_groups[0]["lr"],
                ms=round((time.perf_counter() - began) * 1000),
                tokens=sum(len(tokens) for tokens, _ in batch),
                part=memory["part"],
                gpu_peak_mb=torch.cuda.max_memory_allocated() // 2**20,
            )
            progress.step(step, f"loss {loss:.3f}")
            if step % 10 == 0 or step == total:
                progress.event("metric", name="train_loss", value=round(loss, 4))
            if time.monotonic() - saved > save_every:
                with steps.span("checkpoint", level="info", step=step):
                    save()
                saved = time.monotonic()
            heat.check()
    except KeyboardInterrupt:
        save()
        raise
    model.save_pretrained(folder / "adapter-new")
    (folder / "adapter-new").rename(folder / "adapter")
    for name in ("checkpoint", "checkpoint-old", "checkpoint-new"):
        shutil.rmtree(folder / name, ignore_errors=True)


def _update(model, optimizer, weights, batch, memory: dict, progress, save_state) -> float:
    """One update. If the GPU runs out of memory: smaller parts."""
    answer_tokens = sum(len(tokens) - start for tokens, start in batch)
    while True:
        try:
            optimizer.zero_grad(set_to_none=True)
            loss = 0.0
            for at in range(0, len(batch), memory["part"]):
                part = loss_of(model, batch[at : at + memory["part"]], answer_tokens)
                part.backward()
                loss += part.item()
            if not math.isfinite(loss):
                raise Trouble("Training became unstable. Try a lower learning_rate in config.toml.")
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            optimizer.step()
            return loss
        except RuntimeError as error:
            if not is_out_of_memory(error):
                raise
        # Outside the except block, so the failed attempt's memory is really given back.
        optimizer.zero_grad(set_to_none=True)
        free()
        if memory["part"] == 1:
            raise Trouble("The GPU has too little free memory. Close other apps and try again.")
        memory["part"] //= 2
        save_state()
        note = f"GPU memory was full. Now using {memory['part']} examples at a time."
        log.warning(note)
        progress.event("warning", name="gpu_memory", value=memory["part"], message=note)
        print(f"  {note}", flush=True)


def _save_checkpoint(folder: Path, model, optimizer, step: int) -> None:
    """The old checkpoint is only deleted once the new one is complete."""
    new, now, old = (folder / f"checkpoint{end}" for end in ("-new", "", "-old"))
    shutil.rmtree(new, ignore_errors=True)
    model.save_pretrained(new)
    torch.save({"optimizer": optimizer.state_dict(), "step": step}, new / "trainer.pt")
    shutil.rmtree(old, ignore_errors=True)
    if now.exists():
        now.rename(old)
    new.rename(now)
    shutil.rmtree(old, ignore_errors=True)


def _load_checkpoint(folder: Path, model, optimizer) -> int:
    for name in ("checkpoint", "checkpoint-old"):
        path = folder / name
        if not path.exists():
            continue
        try:
            saved = torch.load(path / "trainer.pt", map_location="cuda", weights_only=True)
            adapter = load_file(path / "adapter_model.safetensors", device="cuda")
            set_peft_model_state_dict(model, adapter)
            optimizer.load_state_dict(saved["optimizer"])
            return saved["step"]
        except Exception as error:  # damaged by a crash: this round starts over
            log.warning("Couldn't use %s: %s", name, error)
    return 0


def merge(adapter: Path, out: Path) -> None:
    """Puts the LoRA into the full-size base model. Done on the CPU, needs about 4 GB of RAM."""
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    merged.save_pretrained(out)
    AutoTokenizer.from_pretrained(BASE).save_pretrained(out)
    del base, merged
    gc.collect()
