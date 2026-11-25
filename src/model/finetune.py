"""
CritiqueLab — QLoRA Fine-tuning Script
Run on Colab T4: python src/model/finetune.py
"""
import json, yaml, csv, sys
from pathlib import Path
from datetime import datetime

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

# ── Resolve PROJECT_ROOT ──────────────────────────────────────────────────────
def find_project_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / 'config.yaml').exists():
            return p
    raise FileNotFoundError('config.yaml not found')

PROJECT_ROOT = find_project_root(Path(__file__).resolve())
sys.path.insert(0, str(PROJECT_ROOT))

# ── Config ────────────────────────────────────────────────────────────────────
with open(PROJECT_ROOT / "config.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

FT = cfg["finetuning"]
DATA = cfg["data"]

def format_prompt(triple: dict) -> str:
    return (
        f"### Instruction:\n{triple['instruction']}\n\n"
        f"### Input:\n{triple['input']}\n\n"
        f"### Response:\n{triple['output']}"
    )

class InstructionDataset(Dataset):
    def __init__(self, triples, tokenizer):
        self.input_ids = []
        self.attn_masks = []
        self.labels = []
        
        response_marker = tokenizer("### Response:\n", add_special_tokens=False)["input_ids"]
        
        for t in triples:
            prompt = format_prompt(t)
            enc = tokenizer(
                prompt, 
                max_length=FT['max_seq_length'], 
                truncation=True
            )
            input_ids = enc['input_ids']
            
            # Create labels: mask the prompt with -100, keep the response
            labels = list(input_ids)
            
            # Find where the response starts
            idx = None
            for i in range(len(input_ids) - len(response_marker) + 1):
                if input_ids[i:i+len(response_marker)] == response_marker:
                    idx = i + len(response_marker)
                    break
            
            if idx is not None:
                # Mask everything before the response
                for i in range(idx):
                    labels[i] = -100
            else:
                # If marker not found (due to truncation), ignore this example
                labels = [-100] * len(input_ids)
                
            self.input_ids.append(torch.tensor(input_ids))
            self.attn_masks.append(torch.tensor(enc['attention_mask']))
            self.labels.append(torch.tensor(labels))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attn_masks[idx],
            "labels": self.labels[idx],
        }

def check_run_cap():
    log_path = PROJECT_ROOT / cfg["logging"]["experiment_log"]
    if not log_path.exists():
        return 0
    with open(log_path, newline='', encoding="utf-8") as f:
        runs = sum(1 for _ in csv.DictReader(f))
    if runs >= FT["max_runs"]:
        raise RuntimeError(f"Run cap of {FT['max_runs']} reached. Review experiment_log.csv first.")
    return runs

def log_run(run_number, metrics, trainer):
    log_path = PROJECT_ROOT / cfg["logging"]["experiment_log"]
    
    val_loss = ""
    for entry in trainer.state.log_history:
        if 'eval_loss' in entry:
            val_loss = round(entry['eval_loss'], 4)

    row = {
        "run_id": f"run_{run_number:02d}",
        "timestamp": datetime.now().isoformat(),
        "model": FT["base_model"],
        "phase": "finetune",
        "lora_rank": FT["lora_rank"],
        "lora_alpha": FT["lora_alpha"],
        "lora_dropout": FT["lora_dropout"],
        "learning_rate": FT["learning_rate"],
        "batch_size": FT["batch_size"],
        "grad_accum_steps": FT["gradient_accumulation_steps"],
        "epochs": FT["epochs"],
        "max_seq_length": FT["max_seq_length"],
        "train_loss": round(metrics.get("train_loss", 0), 4),
        "val_loss": val_loss,
        "bleu4": "",
        "rouge_l": "",
        "voice_fidelity_score": "",
        "hallucination_rate": "",
        "notes": "Script execution",
    }
    
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    print(f"Run {row['run_id']} logged.")

def main():
    existing_runs = check_run_cap()

    # Load canonical splits
    splits_path = PROJECT_ROOT / DATA["splits_file"]
    with open(splits_path, encoding="utf-8") as f:
        splits = json.load(f)

    # Load triples
    triples = []
    with open(PROJECT_ROOT / DATA["triples_file"], encoding="utf-8") as f:
        for line in f:
            if line.strip():
                triples.append(json.loads(line))

    train_triples = [t for t in triples if splits.get(t['id']) == 'train']
    val_triples   = [t for t in triples if splits.get(t['id']) == 'val']
    
    print(f"Loaded Train: {len(train_triples)} | Val: {len(val_triples)}")

    # Tokeniser + 4-bit model
    bnb = BitsAndBytesConfig(
        load_in_4bit=FT["load_in_4bit"],
        bnb_4bit_quant_type=FT["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, FT["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=True
    )
    tokenizer = AutoTokenizer.from_pretrained(FT["base_model"])
    tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        FT["base_model"], quantization_config=bnb, device_map="auto"
    )
    base = prepare_model_for_kbit_training(base) # CRITICAL FIX

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=FT["lora_rank"],
        lora_alpha=FT["lora_alpha"],
        lora_dropout=FT["lora_dropout"],
        target_modules=FT["lora_target_modules"],
        bias="none",
    )
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()

    out_dir = PROJECT_ROOT / FT["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=FT["epochs"],
        per_device_train_batch_size=FT["batch_size"],
        gradient_accumulation_steps=FT["gradient_accumulation_steps"],
        learning_rate=float(FT["learning_rate"]),
        warmup_steps=FT["warmup_steps"],
        fp16=True,
        logging_steps=10,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        gradient_checkpointing=FT.get("gradient_checkpointing", True),
        report_to="none",
        seed=DATA["random_seed"]
    )

    # Use Seq2Seq collator so it pads our masked labels correctly
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=InstructionDataset(train_triples, tokenizer),
        eval_dataset=InstructionDataset(val_triples, tokenizer),
        data_collator=data_collator,
    )

    result = trainer.train()
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    log_run(existing_runs + 1, result.metrics, trainer)

    # Gate the Hugging Face push
    if FT.get("push_to_hub", False):
        from huggingface_hub import login
        login()
        hf_repo = f"{cfg['project']['hf_username']}/{cfg['project']['hf_model_repo']}"
        model.push_to_hub(hf_repo)
        tokenizer.push_to_hub(hf_repo)
        print(f"Model live at: https://huggingface.co/{hf_repo}")
    else:
        print("push_to_hub disabled in config. Skipping Hugging Face upload.")

if __name__ == "__main__":
    main()