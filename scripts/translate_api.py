# from pydoc import text

from openai import OpenAI
from google.cloud import translate

import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
import os, json

load_dotenv()  # Load environment variables from .env file

# print("Environment variables loaded.")
# print(f"OPENAI_API_KEY: {os.getenv('OPENAI_API_KEY')}")

# Define a mapping from language codes(mBART, NLLB, GPT, GT) to column names in the dataset
COLUMN_MAP = {
    "en": "english",
    "sw": "swahili",
    "de": "deutsch",
    "swh_Latn": "swahili",
    "eng_Latn": "english",
    "deu_Latn": "deutsch",
}

#_________________________________________________________________________________________________________________________________________________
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
        
#_________________________________________________________________________________________________________________________________________________
###################### Google Translate translation code ######################
def translate_with_google_translate(dataset: Dataset, source_lang, target_lang, chunk_size=100, checkpoint_file=None):
    client = translate.TranslationServiceClient()

    load_dotenv()

    location = "global"
    project_id = os.getenv("GOOGLE_CLOUD_PROJECT_ID")

    if not project_id:
        raise ValueError("GOOGLE_CLOUD_PROJECT_ID environment variable not set.")

    parent = f"projects/{project_id}/locations/{location}"

    column_name = f"{target_lang}_translation"

    if checkpoint_file is None:
        checkpoint_file = f"checkpoint_{source_lang}_{target_lang}.csv"

    sentences = dataset[COLUMN_MAP[source_lang]]

    # Load existing checkpoint
    if os.path.exists(checkpoint_file):
        completed = pd.read_csv(checkpoint_file)

        if column_name not in completed.columns:
            raise ValueError(
                f"Checkpoint is missing expected column: {column_name}"
            )

        translations = completed[column_name].tolist()
    else:
        translations = []

    if len(translations) > len(sentences):
        raise ValueError("Checkpoint has more translations than dataset.")

    resume_at = len(translations)

    # Translate remaining sentences
    for i in range(resume_at, len(sentences), chunk_size):
        end = min(i + chunk_size, len(sentences))
        chunk = sentences[i:end]

        response = client.translate_text(
            request={
                "parent": parent,
                "contents": chunk,
                "mime_type": "text/plain",
                "source_language_code": source_lang,
                "target_language_code": target_lang,
            }
        )

        if len(response.translations) != len(chunk):
            raise RuntimeError(
                f"Expected {len(chunk)} translations, "
                f"got {len(response.translations)}"
            )

        chunk_translations = [
            t.translated_text for t in response.translations
        ]

        translations.extend(chunk_translations)

        # Save checkpoint after each chunk
        pd.DataFrame({
            column_name: translations
        }).to_csv(checkpoint_file, index=False)

        print(f"Translated {len(translations)}/{len(sentences)} sentences.")

    assert len(translations) == len(dataset)

    # Add translations to dataset
    translated_dataset = dataset.add_column(column_name, translations)

    # Save final dataset
    output_dir = "outputs/gt"
    os.makedirs(output_dir, exist_ok=True)

    output_path = f"{output_dir}/{source_lang}_{target_lang}_{datetime.datetime.now().strftime('%m-%d_%H-%M-%S')}.csv"

    translated_dataset.to_csv(output_path, index=False)

    print(f"Saved translated dataset to {output_path}")

#_________________________________________________________________________________________________________________________________________________
############## Model selection and translation function ######################
def translate_with_model_api(dataset: Dataset, source_lang, target_lang, model_name):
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
    elif model_name == "google_translate":
        return translate_with_google_translate(dataset, source_lang, target_lang)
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