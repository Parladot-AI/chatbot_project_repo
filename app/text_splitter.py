from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
#data comes into this splitter as list of strings
def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return splitter.split_text(text)



"""from langchain.text_splitter import RecursiveCharacterTextSplitter

def token_like_chunks(text: str, chunk_size: int = 400, chunk_overlap: int = 80):
    # With some LangChain versions you can pass a length function that counts tokens.
    # Here’s a character-based fallback signature that still uses recursive behavior.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return splitter.split_text(text)


    '''!pip uninstall -y langchain
!pip install langchain==0.0.296'''
"""