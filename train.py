from typing import List

from unsloth import FastLanguageModel
from datasets import load_dataset, Dataset
from trl import SFTTrainer, SFTConfig

MODEL_NAME   = "Qwen/Qwen2.5-14B-Instruct"
DATASET_PATH = "training.json"
MAX_SEQ_LEN  = 2048

print("Loading model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name     = MODEL_NAME,
    max_seq_length = MAX_SEQ_LEN,
    load_in_4bit   = True,
)

02081215073

print("Adding LoRA adapters...")
model = FastLanguageModel.get_peft_model(
    model,
    r                          = 16,
    lora_alpha                 = 16,
    lora_dropout               = 0.05,
    target_modules             = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias                       = "none",
    use_gradient_checkpointing = "unsloth",
    random_state               = 42,
    use_rslora                 = False,
    loftq_config               = None,
)

print("Loading dataset...")
# Tell Pylance this is a Dataset, not a DatasetDict
raw_dataset: Dataset = load_dataset( "json", data_files=DATASET_PATH, split="train", )

def format_example(example: dict) -> dict:
    return {
        "text": (
            "<instruction>\n" + example["instruction"] + "\n</instruction>\n"
            "<input>\n"       + example["input"]       + "\n</input>\n"
            "<output>\n"      + example["output"]      + "\n</output>"
        )
    }

print("Formatting dataset...")
columns: List[str] = list(raw_dataset.column_names)
dataset = raw_dataset.map(
    format_example,
    remove_columns=columns,
)

print("Setting up training config...")
training_args = SFTConfig(
    # dataset
    dataset_text_field          = "text",
    max_length                  = MAX_SEQ_LEN,   # <-- use max_length (not max_seq_length)
    packing                     = True,

    # training
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 4,
    warmup_steps                = 20,
    max_steps                   = 400,
    learning_rate               = 2e-4,
    logging_steps               = 10,
    output_dir                  = "outputs/qwen2.5-14b-devotion",
    optim                       = "adamw_8bit",
    seed                        = 42,
    report_to                   = [],
)

print("Building trainer...")
trainer = SFTTrainer(
    model            = model,
    train_dataset    = dataset,
    args             = training_args,
    processing_class = tokenizer,   # <-- use this (not tokenizer=)
)

print("Starting training...")
trainer.train()

print("Saving LoRA model...")
save_dir = "qwen2.5-14b-devotion-lora"
model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)

print("Done.")
