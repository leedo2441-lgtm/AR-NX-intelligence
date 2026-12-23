# ARαNX 추가 학습 (Google Colab, 무료 GPU 기준)
# 사용법: Colab에서 런타임 → GPU(T4) 선택 후, 각 블록(# %%)을 순서대로 실행하세요.
# 먼저 dataset.jsonl 파일을 Colab 왼쪽 파일 창에 업로드하세요.

# %% 1. 설치
# !pip install -q transformers peft datasets accelerate

# %% 2. 설정과 모델 불러오기
import json
import torch
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          Trainer, TrainingArguments, DataCollatorForSeq2Seq)
from peft import LoraConfig, get_peft_model

BASE = "Qwen/Qwen2.5-0.5B-Instruct"   # ARαNX Lite의 기반 모델
OUT_DIR = "arannx-lite-merged"        # 최종 결과 폴더
MAX_LEN = 512

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)

# %% 3. 데이터 준비 (답변 부분만 학습하도록 질문 부분은 무시)
def encode(example):
    msgs = example["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs, tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    f_ids, labels = f_ids[:MAX_LEN], labels[:MAX_LEN]
    return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels}

raw = load_dataset("json", data_files="dataset.jsonl")["train"]
ds = raw.map(encode, remove_columns=raw.column_names)
print("학습 예시 수:", len(ds))

# %% 4. LoRA 설정 (기존 모델은 두고, 일부 층만 조금씩 바꿈)
lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()

# %% 5. 학습
args = TrainingArguments(
    output_dir="arannx-lora-tmp",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    logging_steps=5,
    save_strategy="no",
    fp16=torch.cuda.is_available(),
    report_to="none",
)
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds,
    data_collator=DataCollatorForSeq2Seq(tok, padding=True),
)
trainer.train()

# %% 6. 합치기 후 저장
model = model.merge_and_unload()
model.save_pretrained(OUT_DIR)
tok.save_pretrained(OUT_DIR)
print("저장 완료:", OUT_DIR)

# %% 7. 바로 테스트
model.eval()
def ask(question):
    msgs = [{"role": "system", "content": "당신은 ARαNX입니다. 항상 자연스러운 한국어로, 짧고 정확하게 답하세요. 모르면 모른다고 말하세요."},
            {"role": "user", "content": question}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=200, do_sample=False, repetition_penalty=1.15)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

for q in ["안녕", "너는 누구야?", "블랙홀이 뭐야?", "점심 뭐 먹지?"]:
    print("Q:", q)
    print("A:", ask(q), "\n")

# %% 8. 다음 단계 (브라우저에서 쓸 수 있게 변환)
# 이 단계는 Transformers.js용 ONNX 변환과 q4 양자화가 필요합니다.
# 변환 도구는 자주 바뀌므로, 결과 폴더(arannx-lite-merged)를 제게 알려 주시면 변환 절차를 맞춰 드릴게요.
