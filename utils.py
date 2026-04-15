import nltk
import string
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download stopwords (only runs first time)
try:
    stopwords.words('english')
except:
    nltk.download('stopwords')

# -------------------------------
# 🔹 Text Preprocessing Function
# -------------------------------
def preprocess(text):
    stop_words = set(stopwords.words('english'))
    
    # Lowercase
    text = text.lower()
    
    # Remove punctuation
    text = ''.join([char for char in text if char not in string.punctuation])
    
    # Tokenization
    words = text.split()
    
    # Remove stopwords
    words = [word for word in words if word not in stop_words]
    
    return ' '.join(words)

# -------------------------------
# 🔹 Plagiarism Check (2 docs)
# -------------------------------
def check_plagiarism(doc1, doc2):
    documents = [doc1, doc2]
    
    tfidf = TfidfVectorizer()
    vectors = tfidf.fit_transform(documents)
    
    similarity = cosine_similarity(vectors[0:1], vectors[1:2])
    
    return similarity[0][0]

# -------------------------------
# 🔹 Multiple Document Comparison
# -------------------------------
def compare_multiple(docs):
    tfidf = TfidfVectorizer()
    vectors = tfidf.fit_transform(docs)
    
    similarity_matrix = cosine_similarity(vectors)
    return similarity_matrix

# -------------------------------
# 🔹 Highlight Common Words
# -------------------------------
def highlight_common_words(doc1, doc2):
    words1 = set(doc1.split())
    words2 = set(doc2.split())
    
    common_words = words1.intersection(words2)
    
    highlighted_doc1 = []
    highlighted_doc2 = []
    
    for word in doc1.split():
        if word in common_words:
            highlighted_doc1.append(f"**{word}**")
        else:
            highlighted_doc1.append(word)
    
    for word in doc2.split():
        if word in common_words:
            highlighted_doc2.append(f"**{word}**")
        else:
            highlighted_doc2.append(word)
    
    return ' '.join(highlighted_doc1), ' '.join(highlighted_doc2)

# -------------------------------
# 🔹 Similarity Level Label
# -------------------------------
def get_similarity_level(score):
    percentage = score * 100
    
    if percentage < 30:
        return "Low Similarity ⚪"
    elif 30 <= percentage < 70:
        return "Moderate Similarity 🟡"
    else:
        return "High Similarity 🔴"

# -------------------------------
# 🔹 Full Pipeline Function
# -------------------------------
def analyze_documents(doc1, doc2):
    # Preprocess
    clean1 = preprocess(doc1)
    clean2 = preprocess(doc2)
    
    # Similarity
    score = check_plagiarism(clean1, clean2)
    
    # Highlight
    h1, h2 = highlight_common_words(clean1, clean2)
    
    # Level
    level = get_similarity_level(score)
    
    return {
        "similarity_score": score,
        "similarity_percentage": score * 100,
        "level": level,
        "highlighted_doc1": h1,
        "highlighted_doc2": h2
    }