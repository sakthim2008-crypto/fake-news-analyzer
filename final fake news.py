import nltk
import string
import requests
import matplotlib.pyplot as plt
import spacy

from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer, util

# -------------------------------
# SETUP
# -------------------------------
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

nlp = spacy.load("en_core_web_sm")
model = SentenceTransformer('all-MiniLM-L6-v2')


# -------------------------------
# NLP PREPROCESSING
# -------------------------------
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)


# -------------------------------
# ENTITY EXTRACTION (AI)
# -------------------------------
def extract_entities(text):
    doc = nlp(text)

    persons = []
    orgs = []

    for ent in doc.ents:
        if ent.label_ == "PERSON":
            persons.append(ent.text)

        elif ent.label_ == "ORG":
            orgs.append(ent.text)

    return persons, orgs


# -------------------------------
# FETCH LIVE NEWS
# -------------------------------
def fetch_news(query):

    url = "https://news.google.com/search?q=" + query.replace(" ", "+")
    headers = {"User-Agent": "Mozilla/5.0"}

    try:
        res = requests.get(url, headers=headers)
        soup = BeautifulSoup(res.text, "html.parser")

        headlines = []

        for a in soup.find_all("a"):
            text = a.text.strip()
            if len(text) > 40:
                headlines.append(text)

        return headlines[:5]

    except:
        return []


# -------------------------------
# SIMILARITY (TRANSFORMER AI)
# -------------------------------
def get_similarity(user_text, headlines):

    if not headlines:
        return 0

    user_emb = model.encode(user_text, convert_to_tensor=True)

    scores = []

    for h in headlines:
        h_emb = model.encode(h, convert_to_tensor=True)
        score = util.cos_sim(user_emb, h_emb).item()
        scores.append(score)

    return max(scores)


# -------------------------------
# FACT CHECK (DYNAMIC AI)
# -------------------------------
def fact_score(news):

    persons, orgs = extract_entities(news)

    if not persons or not orgs:
        return 0.5  # neutral

    query = persons[0] + " " + orgs[0]

    try:
        url = "https://www.google.com/search?q=" + query.replace(" ", "+")
        headers = {"User-Agent": "Mozilla/5.0"}

        res = requests.get(url, headers=headers)
        text = res.text.lower()

        if persons[0].lower() in text and orgs[0].lower() in text:
            return 1
        else:
            return 0

    except:
        return 0.5


# -------------------------------
# TIME CHECK
# -------------------------------
def is_time_sensitive(text):

    keywords = ["today", "tomorrow", "now", "currently"]

    for k in keywords:
        if k in text.lower():
            return True

    return False


# -------------------------------
# EVIDENCE SCORE
# -------------------------------
def evidence_score(headlines):

    if not headlines:
        return 0

    return min(len(headlines) / 5, 1)


# -------------------------------
# FINAL AI DECISION ⭐
# -------------------------------
def final_decision(sim, fact, time_flag, evidence):

    if time_flag:
        time_score = 0.3
    else:
        time_score = 1

    final_score = (
        sim * 0.4 +
        fact * 0.3 +
        time_score * 0.2 +
        evidence * 0.1
    )

    if final_score > 0.65:
        return "REAL NEWS", final_score

    elif final_score < 0.35:
        return "FAKE NEWS", final_score

    else:
        return "NOT VERIFIED", final_score


# -------------------------------
# MAIN SYSTEM
# -------------------------------
print("\n======================================")
print("  AI FAKE NEWS DETECTION SYSTEM 🔥")
print("======================================")

while True:

    news = input("\n👉 Enter the news to predict (or exit): ")

    if news.lower() == "exit":
        print("\nExiting system...")
        break


    # Step 1: NLP
    clean_text = preprocess(news)


    # Step 2: Time check
    time_flag = is_time_sensitive(news)


    # Step 3: Web news
    headlines = fetch_news(clean_text)

    print("\n🔍 Related News:")

    if headlines:
        for h in headlines:
            print("•", h)
    else:
        print("No related news found")


    # Step 4: Scores
    sim = get_similarity(clean_text, headlines)
    fact = fact_score(news)
    evidence = evidence_score(headlines)


    # Step 5: Final AI Decision
    result, final_score = final_decision(sim, fact, time_flag, evidence)


    # Step 6: Output
    print("\n📢 Prediction:", result)
    print("Final Confidence:", round(final_score*100,2), "%")

    print("\n🔎 Breakdown:")
    print("Similarity:", round(sim*100,2), "%")
    print("Fact Score:", fact)
    print("Evidence Score:", round(evidence*100,2), "%")


    # -------------------------------
    # GRAPH
    # -------------------------------
    fake_val = (1 - final_score) * 100
    real_val = final_score * 100

    labels = ["Fake", "Real"]
    values = [fake_val, real_val]

    plt.figure(figsize=(6,4))
    plt.bar(labels, values)

    plt.title("AI Fake vs Real Analysis")
    plt.ylabel("Confidence %")

    for i,v in enumerate(values):
        plt.text(i, v+1, str(round(v,2))+"%", ha='center')

    plt.show()
