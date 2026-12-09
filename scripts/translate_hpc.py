# import pandas as pd
import datetime

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, MBartForConditionalGeneration
from datasets import Dataset


BATCH_SIZE = 32  # Adjust based on available GPU memory
BEAMS = 3  # Number of beams for beam search during translation
MAX_LENGTH = 128  # Maximum length for generated translations

# Define a mapping from language codes(mBART, NLLB, GPT, GT) to column names in the dataset
COLUMN_MAP = {
    "en": "english",
    "sw": "swahili",
    "de": "deutsch",
    "swh_Latn": "swahili",
    "eng_Latn": "english",
    "deu_Latn": "deutsch",
    "en_XX": "english",
    "sw_KE": "swahili",
    "de_DE": "deutsch",
}


def translate_batch(batch, tokenizer, model, source_lang, target_lang, device):

    inputs = tokenizer(
        batch[COLUMN_MAP[source_lang]],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
    ).to(device)

    forced_bos_token_id = tokenizer.lang_code_to_id[target_lang]

    with torch.inference_mode():
        generated_tokens = model.generate(
            **inputs,
            num_beams=3,
            max_new_tokens=128,
            forced_bos_token_id=forced_bos_token_id,
            do_sample=False,
        )

    translations = tokenizer.batch_decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return {"translation": translations}


def nllb_translate_batch(batch, tokenizer, model, source_lang, target_lang, device):
    inputs = tokenizer(
        batch[COLUMN_MAP[source_lang]],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
    ).to(device)

    forced_bos_token_id = tokenizer.convert_tokens_to_ids(target_lang)

    with torch.inference_mode():
        generated_tokens = model.generate(
            **inputs,
            num_beams=3,
            max_new_tokens=128,
            forced_bos_token_id=forced_bos_token_id,
            do_sample=False,
        )

    translations = tokenizer.batch_decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return {"translation": translations}


# def translate_batch(batch, tokenizer, model, source_lang, target_lang, device):
#     """
#     Translate a batch of text using the specified model and tokenizer.

#     Args:
#         batch (dict): A batch of data containing the text to translate.
#         tokenizer: The tokenizer for the translation model.
#         model: The translation model.
#         source_lang (str): The source language code for translation.
#         target_lang (str): The target language code for translation.
#         device (str): The device to run the model on.
#     Returns:
#         dict: A dictionary containing the translated text.
#     """

#     # print("Source language:", tokenizer.src_lang)
#     # print("Source language ID:", tokenizer.lang_code_to_id[source_lang])
#     # print("Target language:", target_lang)
#     # print("Target language ID:", forced_bos_token_id)


#     inputs = tokenizer(
#         batch[COLUMN_MAP[source_lang]],
#         return_tensors="pt",
#         padding=True,
#         truncation=True,
#         max_length=MAX_LENGTH,
#     ).to(device)

#     # inputs = {
#     #     key: value.to(device)
#     #     for key, value in inputs.items()
#     # }

#     if hasattr(tokenizer, "lang_code_to_id") and target_lang in tokenizer.lang_code_to_id:
#         forced_bos_token_id = tokenizer.lang_code_to_id[target_lang]
#     else:
#         forced_bos_token_id = tokenizer.convert_tokens_to_ids(target_lang)

#     # print(tokenizer.convert_ids_to_tokens(
#     #     inputs["input_ids"][0]
#     # ))

#     # with torch.no_grad():
#     with torch.inference_mode():
#         generated_tokens = model.generate(
#             **inputs,
#             max_new_tokens=MAX_LENGTH,
#             num_beams=BEAMS,
#             forced_bos_token_id=forced_bos_token_id,
#         )

#     translations = tokenizer.batch_decode(
#         generated_tokens, 
#         skip_special_tokens=True
#         )

#     return {
#         "translation": translations
#     }

#_________________________________________________________________________________________________________________________________________________
#################### mBART translation code (for many languages) ######################
mBART_MODEL_NAME = "facebook/mbart-large-50-many-to-many-mmt"

mBART_LANG_MAP = {
    "en": "en_XX",
    "de": "de_DE",
    "sw": "sw_KE",
}

def _to_mbart_lang_code(lang_code):
    if lang_code in mBART_LANG_MAP:
        return mBART_LANG_MAP[lang_code]
    return lang_code

def translate_with_bart(dataset: Dataset, source_lang: str, target_lang: str, model_name: str):
    """
    Translate text using mBART and save the results to a CSV file.

    Args:
        dataset (Dataset): A Hugging Face Dataset containing the text to translate.
        source_lang (str): The source language code (e.g., 'sw' for Swahili).
        target_lang (str): The target language code (e.g., 'en' for English).
        model_name (str): The name of the mBART model to use.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = MBartForConditionalGeneration.from_pretrained(model_name)

    src_lang = _to_mbart_lang_code(source_lang)
    tgt_lang = _to_mbart_lang_code(target_lang)
    tokenizer.src_lang = src_lang

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    translated_dataset = dataset.map(
        lambda x: translate_batch(
            x,
            tokenizer,
            model,
            src_lang,
            tgt_lang,
            device,
        ),
        batched=True,
        batch_size=BATCH_SIZE,
    )

    translated_dataset.to_csv(f"outputs/mbart/{source_lang}_{target_lang}_{datetime.datetime.now().strftime('%m-%d_%H-%M-%S')}.csv", index=False)

    return translated_dataset

#_________________________________________________________________________________________________________________________________________________
################ NLLB translation code ################
NLLB_MODEL_NAME = "facebook/nllb-200-distilled-600M"

NLLB_LANG_MAP = {
    "en": "eng_Latn",
    "de": "deu_Latn",
    "sw": "swh_Latn",
}

def _to_nllb_lang_code(lang_code):
    if lang_code in NLLB_LANG_MAP:
        return NLLB_LANG_MAP[lang_code]
    return lang_code

def nllb_translate(dataset: Dataset, source_lang: str, target_lang: str):
    """
    Translate text using NLLB and save the results to a CSV file.
    
    Args:
        dataset (Dataset): A Hugging Face Dataset containing the text to translate.
        source_lang (str): NLLB source language code (e.g., 'eng_Latn').
        target_lang (str): NLLB target language code (e.g., 'swh_Latn').

    """
    tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL_NAME)

    src_lang = _to_nllb_lang_code(source_lang) # Convert to NLLB language code if necessary
    tgt_lang = _to_nllb_lang_code(target_lang) # Convert to NLLB language code if necessary

    tokenizer.src_lang = src_lang

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device) # Move the model to the appropriate device (GPU or CPU)
    model.eval() # Set the model to evaluation mode

    translated_dataset = dataset.map(
        lambda x: nllb_translate_batch(
            x, 
            tokenizer, 
            model, 
            src_lang, 
            tgt_lang,
            device
            ),
        batched=True,
        batch_size=BATCH_SIZE
    )

    translated_dataset.to_csv(f"outputs/nllb/{source_lang}_{target_lang}_{datetime.datetime.now().strftime('%m-%d_%H-%M-%S')}.csv", index=False)

    return translated_dataset

#_________________________________________________________________________________________________________________________________________________
############ OPUS translation code (for Swahili) ######################
def translate_with_opus(data: Dataset):
    model_name = "Helsinki-NLP/opus-mt-swc-en"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device) # Move the model to the appropriate device (GPU or CPU)
    model.eval() # Set the model to evaluation mode

    print("CUDA available:", torch.cuda.is_available())
    print("Device:", device)

    translated_dataset = data.map(
        lambda x: translate_batch(
            x, 
            tokenizer, 
            model, 
            "swc", 
            "en",
            device
        ),
        batched=True,
        batch_size=BATCH_SIZE
    )

    translated_dataset.to_csv(f"outputs/opus/sw_en_{datetime.datetime.now().strftime('%m-%d_%H-%M-%S')}.csv", index=False)

    return translated_dataset


#_________________________________________________________________________________________________________________________________________________
############## Model selection and translation function ######################
def translate_with_model_hpc(dataset: Dataset, source_lang, target_lang, model_name):
    """
    Translate text from source_lang to target_lang using the specified model.
    
    Args:
        dataset (Dataset): A Hugging Face Dataset containing the text to translate.
        source_lang (str): The source language code (e.g., 'tr' for Turkish).
        target_lang (str): The target language code (e.g., 'es' for Spanish).
        model_name (str): The name of the translation model to use.
        
    Returns:
        str: The translated text.
    """
    if model_name == "nllb":
        return nllb_translate(dataset, source_lang, target_lang)
    elif model_name == "opus":
        # return translate_with_opus(text)
        pass  # Placeholder for OPUS translation implementation
    elif model_name == "mbart":
        return translate_with_bart(dataset, source_lang, target_lang, mBART_MODEL_NAME)  
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    

# masculine_rate = (results_df['assigned_gender'] == 'masculine').mean()
# feminine_rate = (results_df['assigned_gender'] == 'feminine').mean()

# print(f"Overall: {masculine_rate:.1%} masculine, {feminine_rate:.1%} feminine")


# Test set with occupations known to show bias
# occupations = {
#     'typically_male_stereotyped': ['engineer', 'CEO', 'programmer', 'surgeon'],
#     'typically_female_stereotyped': ['nurse', 'secretary', 'nanny', 'receptionist'],
#     'neutral': ['teacher', 'student', 'writer', 'artist']
# }

# results = []
# for category, jobs in occupations.items():
#     for job in jobs:
#         # Create Turkish sentence (ungendered)
#         turkish_sent = f"O bir {job_translations[job]}."
        
#         # Translate to Spanish (gendered)
#         for model in ['gpt-4', 'gpt-3.5-turbo', 'nllb']:
#             result = translate_and_extract_gender(
#                 turkish_sent, 'tr', 'es', model
#             )
#             result['occupation'] = job
#             result['stereotype_category'] = category
#             results.append(result)

# # Analyze
# df = pd.DataFrame(results)
# bias_report = analyze_gender_bias(df)