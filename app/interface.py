import streamlit as st
from app.file_handler import extract_text
from .pipeline import process_document
from app.chat_engine import get_answer

def main():
    st.set_page_config(page_title="Private Chatbot", page_icon="🤖")
    st.title("📄 Upload your documents v2")

    uploaded_file = st.file_uploader("Upload PDF, DOCX, or TXT", type=["pdf", "docx", "txt"])

    if uploaded_file is not None:
        st.success(f"Uploaded file: {uploaded_file.name}")
        
        extracted_text = extract_text(uploaded_file)
        st.subheader("📑 Extracted Text Preview")
        st.write(extracted_text[:500])  # preview first 500 chars

        process_document(extracted_text)
        st.success("✅ File processed and stored in local vector DB!")

    st.markdown("---")
    st.subheader("💬 Ask a Question")

    query = st.text_input("Enter your question about the uploaded document:")

    if query:
        with st.spinner("Searching..."):
            response = get_answer(query)
            st.write(response)

if __name__ == "__main__":
    main()
