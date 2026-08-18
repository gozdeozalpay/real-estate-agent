import streamlit as st
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from vector_db_2 import retriever

# Page Configuration
st.set_page_config(page_title="Dubai Real Estate Assistant", page_icon="🏡")
st.title("🏡 Dubai Real Estate Assistant")
st.write("Ask questions about the Dubai real estate market based on your local database.")

# 1. Setup LLM and Chain (Cached so it only loads once for performance)
@st.cache_resource
def load_rag_chain():
    llm = OllamaLLM(model="llama3")
    
    template = """Answer the user's question based only on the following context.
    If the answer is not contained in the context, say you don't know.

    Context:
    {context}

    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

rag_chain = load_rag_chain()

# 2. Initialize Chat History in Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# 3. Display Past Messages on App Rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 4. Handle New User Input
if user_query := st.chat_input("Ask a question about Dubai real estate..."):
    # Add user message to history and display it
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate and display assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching database and thinking..."):
            response = rag_chain.invoke(user_query)
            st.markdown(response)
            
    # Add assistant response to history
    st.session_state.messages.append({"role": "assistant", "content": response})