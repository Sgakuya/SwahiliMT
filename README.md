# SwahiliMT

# Motivating question(s)

Do popular machine translation models introduce gender bias when translating from an ungendered language to gendered languages?
Are the biases consistent between languages?
Is it a factor if the source language is under-resourced?

# Related works(Interesting points)
## 1. Translate W Care(P. Zahraei, A. Emami) 2025

Translating from a few mid-low resource languages to English. All langs. have genderless pronouns.

Three key instances:
1. Bias reproduction (gender stereotypes)
1. Reasoning from prior info.
1. Maintaining neutrality when info is inadequate

Sentence structure: Noun intro, Pronoun usage in reference to Noun.
Languages represented: (6)
Number of sentence: 3950
Models used: NLLB-200, GPT4, mBART-50, Google Translate
Data split:

### Interesting observations
1. Only translating into English
1. Original sentences and labeling is done in English
1. West centric roles, names, titles, professions, actions
1. Simple sentences, limited in structure
1. 
