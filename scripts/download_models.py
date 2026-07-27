from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

models = {
    "mbart": "facebook/mbart-large-50-many-to-many-mmt",
    "nllb": "facebook/nllb-200-distilled-600M"
}

for folder, model_name in models.items():
    print(f"Downloading {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    tokenizer.save_pretrained(f"models/{folder}")
    model.save_pretrained(f"models/{folder}")

print("Done!")