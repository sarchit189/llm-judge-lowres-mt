
import os
# LRZ sets partial distributed-training env vars which make transformers try to
# init torch.distributed and crash on missing WORLD_SIZE. Clear them so it runs
# as a plain single-GPU job.
for var in ["RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
            "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE",
            "TORCHELASTIC_RESTART_COUNT", "TORCHELASTIC_MAX_RESTARTS",
            "TORCHELASTIC_RUN_ID", "OMP_NUM_THREADS"]:
    os.environ.pop(var, None)
os.environ["ACCELERATE_USE_CPU"] = "false"

import argparse, gc, json, random
import numpy as np
import sacrebleu
import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BASELINE_CHRF = 23.67
SEED = 42
VAL_SIZE = 500
N_EVAL = 200

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.expanduser("~/bhojpuri_synthetic_formal.json"))
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--output", default="results")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    return p.parse_args()

def fmt_prompt(src, tgt=""):
    return ("<|im_start|>user\nTranslate English to Bhojpuri:\n" + src +
            "<|im_end|>\n<|im_start|>assistant\n" + tgt + "<|im_end|>")

def load_model():
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    m = AutoModelForCausalLM.from_pretrained(MODEL_NAME,
        quantization_config=bnb, device_map={"": 0})
    m = prepare_model_for_kbit_training(m)
    lc = LoraConfig(r=16, lora_alpha=32,
        target_modules=["q_proj","k_proj","v_proj","o_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
    return get_peft_model(m, lc)

def translate(model, tok, src):
    prompt = ("<|im_start|>user\nTranslate English to Bhojpuri:\n" + src[:400] +
              "<|im_end|>\n<|im_start|>assistant\n")
    inp = tok(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=150, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def eval_flores(model, tok, flores, n=200):
    model.eval()
    scores = [sacrebleu.sentence_chrf(translate(model, tok, p["src"]), [p["tgt"]]).score
              for p in flores[:n]]
    return float(np.mean(scores))

def get_flores():
    tok_hf = os.environ.get("HF_TOKEN")
    for split in ["devtest", "dev"]:
        try:
            bho = load_dataset("openlanguagedata/flores_plus", "bho_Deva", split=split, token=tok_hf)
            eng = load_dataset("openlanguagedata/flores_plus", "eng_Latn", split=split, token=tok_hf)
            print("FLORES+ loaded (" + split + ", " + str(len(bho)) + ")")
            return [{"src": e["text"], "tgt": b["text"]} for e, b in zip(eng, bho)]
        except Exception as ex:
            print("  " + split + " failed: " + str(ex))
            continue
    raise RuntimeError("couldn't load FLORES+")

def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)
    random.seed(SEED)

    with open(args.data) as f:
        pairs = json.load(f)
    print(str(len(pairs)) + " total pairs")
    random.shuffle(pairs)
    val = pairs[:VAL_SIZE]
    pool = pairs[VAL_SIZE:]
    train = pool if args.subset == 0 else random.sample(pool, min(args.subset, len(pool)))
    print("train: " + str(len(train)) + ", val: " + str(len(val)))

    train_ds = Dataset.from_list([{"text": fmt_prompt(p["en"], p["bho"])} for p in train])
    val_ds = Dataset.from_list([{"text": fmt_prompt(p["en"], p["bho"])} for p in val])

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = load_model()
    model.print_trainable_parameters()

    sft = SFTConfig(output_dir=os.path.join(args.output, "checkpoints"),
        per_device_train_batch_size=2, gradient_accumulation_steps=4,
        num_train_epochs=args.epochs, learning_rate=args.lr,
        fp16=False, bf16=False, logging_steps=50, save_strategy="no",
        eval_strategy="epoch", warmup_ratio=0.03, report_to="none",
        dataset_text_field="text", ddp_backend=None,
        dataloader_num_workers=0)
    trainer = SFTTrainer(model=model, train_dataset=train_ds, eval_dataset=val_ds, args=sft)
    print("training on " + str(len(train)) + " pairs...")
    trainer.train()
    losses = [x["eval_loss"] for x in trainer.state.log_history if "eval_loss" in x]
    print("val losses: " + str(losses))

    adapter_dir = os.path.join(args.output, "adapter")
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    print("adapter saved: " + adapter_dir)

    print("evaluating on FLORES+...")
    flores = get_flores()
    chrf = eval_flores(model, tok, flores, n=N_EVAL)
    delta = chrf - BASELINE_CHRF
    print("\nsubset: " + str(len(train)) + " | baseline: " + str(BASELINE_CHRF) +
          " | result: " + str(round(chrf,2)) + " (delta " + str(round(delta,2)) + ")")

    out = {"subset_size": len(train), "flores_chrf": round(chrf,3),
           "delta": round(delta,3), "baseline": BASELINE_CHRF, "val_losses": losses}
    with open(os.path.join(args.output, "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("results saved")

if __name__ == "__main__":
    main()
