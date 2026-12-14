import os, re, torch, random, json
os.system("pip install peft trl transformers accelerate datasets sentencepiece sacrebleu --quiet")

from huggingface_hub import login
login(token=os.environ["HF_TOKEN"])

from datasets import load_dataset, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
import sacrebleu
import numpy as np

home = os.path.expanduser("~")
SUBSET_SIZE = int(os.environ.get("SUBSET_SIZE", "1000"))
print(f"=== Data-efficiency curve point: {SUBSET_SIZE} examples ===")

# Load + filter training data
data = load_dataset("nilayshenai/English-Bhojpuri_Translation_Dataset", split="train")

def is_clean(en, bho):
    if "(" in bho and re.search(r'[a-zA-Z]{4,}', bho): return False
    ratio = len(bho.split()) / max(len(en.split()), 1)
    if ratio < 0.3 or ratio > 3.0: return False
    if len(en.split()) < 2 or len(bho.split()) < 2: return False
    if len(re.findall(r'[a-zA-Z]', bho)) > len(bho) * 0.3: return False
    return True

pairs, seen = [], set()
for ex in data:
    en, bho = ex["translation"]["en"].strip(), ex["translation"]["bho"].strip()
    if is_clean(en, bho) and (en, bho) not in seen:
        pairs.append({"src": en, "tgt": bho}); seen.add((en, bho))

random.seed(42)
random.shuffle(pairs)
n = len(pairs)
train_pairs = pairs[:int(0.9*n)]   # 90% train pool
# test set is FLORES+, so we use more data for training
train_subset = train_pairs[:SUBSET_SIZE]
print(f"Clean pairs: {n}, training on {len(train_subset)}")

def make_prompt(src, tgt):
    return f"<s>[INST] Translate English to Bhojpuri:\n{src} [/INST] {tgt}</s>"

train_dataset = Dataset.from_list([{"text": make_prompt(p["src"], p["tgt"])} for p in train_subset])

# Load FLORES+ eval set
bho_flores = load_dataset("openlanguagedata/flores_plus", "bho_Deva", split="dev")
eng_flores = load_dataset("openlanguagedata/flores_plus", "eng_Latn", split="dev")
flores_pairs = [{"src": e["text"], "tgt": b["text"]} 
                for e, b in zip(eng_flores, bho_flores)]
print(f"FLORES+ eval pairs: {len(flores_pairs)}")

# Load model
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.3", use_fast=False)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    "mistralai/Mistral-7B-Instruct-v0.3", torch_dtype=torch.float16, device_map="auto")

lora_config = LoraConfig(r=16, lora_alpha=32,
    target_modules=["q_proj","k_proj","v_proj","o_proj"],
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
model = get_peft_model(model, lora_config)

# Evaluate function
def evaluate_chrf(model, n_eval=100):
    model.eval()
    scores = []
    for pair in flores_pairs[:n_eval]:
        prompt = f"<s>[INST] Translate English to Bhojpuri:\n{pair['src']} [/INST]"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=150, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        trans = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        scores.append(sacrebleu.sentence_chrf(trans, [pair["tgt"]]).score)
    return float(np.mean(scores))

# Baseline (before training)
print("Evaluating baseline on FLORES+...")
model.disable_adapter_layers()
baseline_chrf = evaluate_chrf(model)
model.enable_adapter_layers()
print(f"Baseline chrF++: {baseline_chrf:.2f}")

# Train
training_args = SFTConfig(
    output_dir=f"{home}/mistral-bho-{SUBSET_SIZE}",
    per_device_train_batch_size=1, gradient_accumulation_steps=8,
    num_train_epochs=3, learning_rate=2e-4, fp16=True,
    logging_steps=10, save_strategy="no", max_seq_length=512,
    warmup_ratio=0.03, report_to="none", dataset_text_field="text")

trainer = SFTTrainer(model=model, train_dataset=train_dataset, args=training_args)
print("Training...")
trainer.train()

# Evaluate after training
print("Evaluating fine-tuned model on FLORES+...")
tuned_chrf = evaluate_chrf(model)
print(f"Fine-tuned chrF++: {tuned_chrf:.2f}")

result = {
    "subset_size": SUBSET_SIZE,
    "baseline_chrf": baseline_chrf,
    "tuned_chrf": tuned_chrf,
    "improvement": tuned_chrf - baseline_chrf
}
with open(f"{home}/curve_result_{SUBSET_SIZE}.json", "w") as f:
    json.dump(result, f, indent=2)
print(f"RESULT: {result}")
