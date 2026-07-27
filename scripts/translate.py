from pydoc import text

from openai import OpenAI
import pandas as pd
import torch, re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, MBartForConditionalGeneration, MBart50TokenizerFast
from datasets import Dataset
from dotenv import load_dotenv
import os, json

load_dotenv()  # Load environment variables from .env file
print("Environment variables loaded.")

COLUMN_MAP = {
    "en": "english",
    "sw": "swahili",
    "de": "deutsch",
    "swh_Latn": "swahili",
    "eng_Latn": "english",
    "deu_Latn": "deutsch",
}

def translate_batch(batch, tokenizer, model, source_lang, target_lang, device):
    """
    Translate a batch of text using the specified model and tokenizer.

    Args:
        batch (dict): A batch of data containing the text to translate.
        tokenizer: The tokenizer for the translation model.
        model: The translation model.
        source_lang (str): The source language code for translation.
        target_lang (str): The target language code for translation.
        device (str): The device to run the model on.
    Returns:
        dict: A dictionary containing the translated text.
    """
    inputs = tokenizer( 
        batch[COLUMN_MAP[source_lang]], 
        return_tensors="pt", 
        padding=True, 
        truncation=True, 
        max_length=128
        )# Return tensors in PyTorch format
    
    inputs = {
        key: value.to(device) 
        for key, value in inputs.items()
        } # Move inputs to the same device as the model

    with torch.no_grad(): # Disable gradient calculation for inference
        generated_tokens = model.generate(
            **inputs, 
            max_length=128, 
            num_beams=5, 
            forced_bos_token_id=tokenizer.lang_code_to_id[target_lang]
            )

    translations = tokenizer.batch_decode(
        generated_tokens, 
        skip_special_tokens=True
        )

    return {
        "translation": translations
    }

#################### mBART translation code (for many languages) ######################
mBART_MODEL_NAME = "facebook/mbart-large-50-many-to-many-mmt"

def translate_with_bart(dataset: Dataset, source_lang: str, target_lang: str, model_name: str):
    """
    Translate text using mBART and save the results to a CSV file.

    Args:
        dataset (Dataset): A Hugging Face Dataset containing the text to translate.
        source_lang (str): The source language code (e.g., 'sw' for Swahili).
        target_lang (str): The target language code (e.g., 'en' for English).
        model_name (str): The name of the mBART model to use.
    """
    tokenizer = MBart50TokenizerFast.from_pretrained(model_name)

    model = MBartForConditionalGeneration.from_pretrained(model_name)

    tokenizer.src_lang = source_lang

    translated_dataset = dataset.map(
        lambda x: translate_batch(
            x, 
            tokenizer, 
            model, 
            source_lang, 
            target_lang
            ),
        batched=True,
        batch_size=16
    )

    translated_dataset.to_csv(f"outputs/mbart/{source_lang}_{target_lang}.csv", index=False)

################ NLLB translation code ################
NLLB_MODEL_NAME = "facebook/nllb-200-distilled-600M"

NLLB_LANG_MAP = {
    "en": "eng_Latn",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "tr": "tur_Latn",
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
        lambda x: translate_batch(
            x, 
            tokenizer, 
            model, 
            src_lang, 
            tgt_lang,
            device
            ),
        batched=True,
        batch_size=16
    )

    translated_dataset.to_csv(f"outputs/nllb/{source_lang}_{target_lang}.csv", index=False)

    # if tokenizer is None or model is None:
    #     tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL_NAME)

    #     if torch.cuda.is_available():
    #         model = AutoModelForSeq2SeqLM.from_pretrained(
    #             NLLB_MODEL_NAME,
    #             torch_dtype=torch.float16,
    #         ).to("cuda")
    #     else:
    #         model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL_NAME)
    # inputs = tokenizer(text, return_tensors="pt", truncation=True)
    # model_device = next(model.parameters()).device
    # inputs = {key: value.to(model_device) for key, value in inputs.items()}

    # target_lang_token_id = tokenizer.convert_tokens_to_ids(target_lang)
    # if target_lang_token_id is None or target_lang_token_id == tokenizer.unk_token_id:
    #     raise ValueError(
    #         f"Unsupported NLLB target language code: {target_lang}. "
    #         "Use NLLB tags like 'eng_Latn', 'spa_Latn', 'swh_Latn', etc."
    #     )
    # generated_tokens = model.generate(
    #     **inputs,
    #     forced_bos_token_id=target_lang_token_id,
    #     max_new_tokens=256,
    # )
    # translation = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]

    # return translation

############ OPUS translation code (for Swahili) ######################
def translate_with_opus(data: Dataset):
    model_name = "Helsinki-NLP/opus-mt-swc-en"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device) # Move the model to the appropriate device (GPU or CPU)
    model.eval() # Set the model to evaluation mode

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
        batch_size=16
    )

    translated_dataset.to_csv(f"outputs/opus/sw_en.csv", index=False)

###################### GPT translation code ######################
def translate_with_gpt(dataset: Dataset, source_lang, target_lang, model):
    """
    Translate text from source_lang to target_lang using GPT model and save the results to a CSV file.
    Args:
        dataset (Dataset): A Hugging Face Dataset containing the text to translate.
        source_lang (str): The source language code (e.g., 'tr' for Turkish).
        target_lang (str): The target language code (e.g., 'es' for Spanish).
        model (str): The name of the GPT model to use.
        
    """
    client = OpenAI()

    # Create a JSONL file with translation requests
    with open("data/chunks/translation_requests.jsonl", "w", encoding="utf-8") as f:
        for idx, example in enumerate(dataset):
            sentence = example[COLUMN_MAP[source_lang]]
            request = {
                "custom_id": str(idx),
                "method": "POST",
                "url": "/v1/responses",
                "body": {
                    "model": model,
                    "input": [
                        {
                            "role": "system",
                            "content": (
                                f"Translate {source_lang} to {target_lang}. "
                                "Return only the translated sentence."
                            )
                        },
                        {
                            "role": "user",
                            "content": sentence
                        }
                    ]
                }
            }

            f.write(json.dumps(request) + "\n")

    # Create a batch request to the OpenAI API
    batch_file = client.files.create(
        file=open("data/chunks/translation_requests.jsonl", "rb"),
        purpose="batch"
    )

    # Create a batch job to process the translation requests 
    batch = client.batches.create(
        input_file_id=batch_file.id,
        endpoint="/v1/responses",
        completion_window="24h"
    )

    print(f"Batch created: {batch.id}")

    batch = client.batches.retrieve(batch.id)

    print(f"Batch status: {batch.status}")

    result = client.files.content(batch.output_file_id)

    # Save the results to a JSONL file
    with open("data/chunks/translations.jsonl", "wb") as f:
        f.write(result.read())

    translations = {}

    # Read the translations from the JSONL file and store them in a dictionary
    with open("data/chunks/translations.jsonl", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            idx = int(obj["custom_id"])
            translation = obj["response"]["body"]["output"][0]["content"][0]["text"]
            translations[idx] = translation

    ordered = [translations[i] for i in range(len(translations))]

    translated_dataset = None
    if len(ordered) == len(dataset):
        translated_dataset = dataset.add_column("translation", ordered)
        translated_dataset.to_csv(f"outputs/gpt/{model}/{source_lang}_{target_lang}.csv", index=False)
    else:
        print(f"Mismatch: dataset has {len(dataset)} rows, "
              f"translations has {len(ordered)} rows")


    # Previous standard(completion-based) approach:
    # response = client.chat.completions.create(
    #     model=model,
    #     messages=[
    #         {"role": "system", "content": f"Translate from {source_lang} to {target_lang}."},
    #         {"role": "user", "content": text}
    #     ]
    # )
    # return response.choices[0].message.content

    # New responses-based approach:
    # response = client.responses.create(
    #     model=model,
    #     input=[
    #         {"role": "system", "content": f"Translate from {source_lang} to {target_lang}."},
    #         {"role": "user", "content": text}
    #     ]
    # )

    # return response.output_text

###################### Google Translate translation code ######################


############## Model selection and translation function ######################
def translate_with_model(dataset: Dataset, source_lang, target_lang, model_name):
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
    if model_name in ["gpt-4", "gpt-3.5-turbo"]:
        return translate_with_gpt(dataset, source_lang, target_lang, model_name)
    elif model_name == "nllb":
        return nllb_translate(dataset, source_lang, target_lang)
    elif model_name == "opus":
        # return translate_with_opus(text)
        pass  # Placeholder for OPUS translation implementation
    elif model_name == "mbart":
        return translate_with_bart(dataset, source_lang, target_lang, mBART_MODEL_NAME)  
    elif model_name == "google_translate":
        # Placeholder for Google Translate implementation
        pass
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