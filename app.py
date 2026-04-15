import streamlit as st
from utils import check_plagiarism, preprocess

st.title("Plagiarism Checker")

doc1 = st.text_area("Enter Document 1")
doc2 = st.text_area("Enter Document 2")

if st.button("Check"):
    doc1_clean = preprocess(doc1)
    doc2_clean = preprocess(doc2)
    
    score = check_plagiarism(doc1_clean, doc2_clean)
    
    st.write(f"Similarity: {score*100:.2f}%")

from utils import analyze_documents

result = analyze_documents(doc1, doc2)

print(result["similarity_percentage"])
print(result["level"])
print(result["highlighted_doc1"])    