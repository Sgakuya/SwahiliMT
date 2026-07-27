# from pdfminer.high_level import extract_text
import re
import pandas as pd
# from googletrans import Translator

# def extract_text_from_pdf(pdf_list):
#     """
#     Extracts text from a list of PDF files.
    
#     Args:
#         pdf_list (list): List of PDF file paths.
        
#     Returns:
#         list: List of extracted text from each PDF file.
#     """
#     # Extract text from PDF files and save it to a text file

#     for doc in pdf_list:
#         try:
#             text = clean_text(extract_text(doc))
#             # Clean up the text
#             out = "data/raw/"+ doc[19:-4] + ".txt"
#             with open(out, "w", encoding="utf-8") as f:
#                 f.write(text)
#         except Exception as e:
#             print(f"Error extracting text from {doc}: {e}")


def clean_text(text):
    """
    Cleans the extracted text by removing unwanted characters.
    """

    # Remove unwanted characters and clean up the text
    # text = text.replace("\n", " ") # no new linesx
    text = text.replace("\r", "") # no carriage returns
    text = text.replace("\t", "") # no tabs
    text = text.replace("\f", " ") # no form feed
    text = text.replace("\v", " ") # no vertical tab
    text = text.replace(" +", " ") # no multiple spaces
    text = text.replace("", "") # no form feed
    text = re.sub(r'([a-zA-Z0-9]*)—([a-zA-Z0-9]*)', r'\1 — \2', text)  # space before and after dash
    return text

def extract_from_csv(csv_file):
    """
    Extracts english sentences, pronouns, challenge type, sub-challenge, antecedent type, 
    and sentence source from a CSV file and saves it to another csv file with addition 
    columns for German and Swahili translations.
    
    Args:
        csv_file (str): Path to the CSV file.
    Returns:
        output_file (str): Path to the output csv file.
    """

    # Read the CSV file
    try:
        df = pd.read_csv(csv_file, usecols=['English statement', 'english pronoun', 'Type', 'Sub Bias', 'Antecedent Type', 'Source'])
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return None
    # Initialize the translator
    # translator = Translator()

    # Create new columns for German and Swahili translations
    # df['German statement'] = df['English statement'].apply(lambda x: translator.translate(x, dest='de').text)
    # df['Swahili statement'] = df['English statement'].apply(lambda x: translator.translate(x, dest='sw').text)

    # Save the updated DataFrame to a new CSV file
    output_file = "data/processed/pre-translated_sentences.csv"
    df.to_csv(output_file, index=False)
    
    return output_file


if __name__ == "__main__":
    # List of PDF files to extract text from
    pdf_list = [
        "data/original-docs/katiba-ya-kenya.pdf",
        "data/original-docs/katiba-ya-tanzania.pdf",
        "data/original-docs/kenyan-constitution.pdf",
    ]
    
    # Extract text from the PDF files
    # extract_text_from_pdf(pdf_list)

    # Extract data from the CSV file and save it to a new CSV file
    csv_file = "data/TWC_Dataset.csv"
    output_file = extract_from_csv(csv_file)
    print(f"Data extracted and saved to {output_file}")
