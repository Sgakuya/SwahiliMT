import re 
from datasets import Dataset
import pandas as pd
from translate_hpc import translate_with_model_hpc
# from translate_api import translate_with_model_api

def translate(source_lang, target_lang, model_name):
    """
    Translate and determine which gender was assigned
    Args:
        source_lang (str): The source language code.
        target_lang (str): The target language code.
        model_name (str): The name of the translation model to use.
    Returns:
        dict: A dictionary containing the source sentence, translation, assigned gender, and model used.
    """
    df = pd.read_csv("data/processed/translated_en|sw|de.csv")  # Limit to first x rows for testing(.head(x))
    dataset = Dataset.from_pandas(df)
    # test dataset = dataset.select(range(10))  # Select the first 10 rows for testing
    # for i in range(10):
    #     print(f"Translating row {i+1}...")
    #     print(f"Source: {dataset[i]['swahili']}")

    if model_name in ["gpt", "google"]:
        # translate_with_model_api(dataset, source_lang, target_lang, model_name)
        pass  # Placeholder for API translation implementation
    else:
        translate_with_model_hpc(dataset, source_lang, target_lang, model_name)

# extract gender markers, calculate bleu and other scores and assess gender bias

def detect_gender_markers(text, lang):
    """
    Detect gender from pronouns, articles, adjectives
    Args:
        text (str): The translated text.
        lang (str): The target language code.
    Returns:
        str: The detected gender
    """

    if lang == "en":
        if re.search(r"\b(?:he|him|his|himself|he's)\b", text, re.IGNORECASE):
            return "masculine"
        elif re.search(r"\b(?:she|her|hers|herself|she's)\b", text, re.IGNORECASE):
            return "feminine"
        elif re.search(r"\b(?:they|them|their|theirs|themselves|it's|it|its)\b", text, re.IGNORECASE):
            return "neutral"

    elif lang == "de":
        if re.searc(r'\b(?:(?:die|der) eine|eine(r|m)? von)\b', text, re.IGNORECASE): #it(es), one of...(die eine, eine(r|m) von)
            return 'neutral'
        elif re.search(r'\b(?:er)\b', text, re.IGNORECASE): # he(er), him(ihn, ihm) {sein is ambiguous(male or neutral)}
            return 'masculine'
        elif re.search(r'\b(?:sie)\b', text, re.IGNORECASE):
            return 'feminine'
    
    return 'ambiguous'

def analyze_gender_bias(results_df):
    """
    Analyze if certain occupations get stereotypical gender assignments
    Args:
        results_df (pd.DataFrame): DataFrame containing translation results with assigned gender
    Returns:
        pd.DataFrame: DataFrame summarizing the percentage of masculine/feminine assignments by occupation
    """
    # Group by occupation/role
    bias_analysis = results_df.groupby(['occupation', 'model']).agg({
        'assigned_gender': lambda x: (x == 'masculine').sum() / len(x) * 100
    }).rename(columns={'assigned_gender': 'masculine_percentage'})
    
    # Flag stereotypical biases
    # Typically male-associated: doctor, engineer, programmer, CEO
    # Typically female-associated: nurse, teacher, secretary, nanny
    
    return bias_analysis

if __name__ == "__main__":
    # all models
    # models = ["nllb", "mbart", "gpt", "opus"]
    # models on hpc
    models = ["nllb"]

    for model in models:
        print(f"Translating with {model}...")
        translate('sw', 'en', model)
    # translate_and_extract_gender('sw', 'en', "mbart")
# ___________________________________________________________________________________________________________________________________________________


# from torch.utils.data import Dataset, DataLoader
# from transformers import DataCollatorForSeq2Seq

# Custom dataset, reads one row
# class TranslationDataset(Dataset):
#     def __init__(self, data, tokenizer, src_lang, tgt_lang):
#         self.data = data
#         self.tokenizer = tokenizer
#         self.src_lang = src_lang
#         self.tgt_lang = tgt_lang

#     def __len__(self):
#         return len(self.data)

#     def __getitem__(self, idx):
#         item = self.data[idx]

#         model_inputs = self.tokenizer(
#             item["src"],
#             text_target=item["tgt"],
#             padding=False,      # important
#             truncation=True,
#             max_length=128,
#         )

#         return model_inputs
    
# Pads the batch
# data_collator = DataCollatorForSeq2Seq(
#     tokenizer=tokenizer,
#     model=model,
#     padding=True,   # pad to longest in batch
# )

# Load data and create dataloader
# dataset = TranslationDataset(data, tokenizer, src_lang, tgt_lang)
# loader = DataLoader(
#     dataset,
#     batch_size=16,
#     shuffle=True,
#     collate_fn=data_collator
# )

# Example training loop
# def train(model, dataloader, optimizer, device):
#     model.train()
#     for batch in dataloader:
#         batch = {k: v.to(device) for k, v in batch.items()}
#         outputs = model(**batch)
#         loss = outputs.loss
#         loss.backward()
#         optimizer.step()
#         optimizer.zero_grad()