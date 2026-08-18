from langchain_ollama import OllamaLLM
# Modern core imports (no chains package required)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from vector_db_2 import retriever

# 2. Setup your LLM
llm = OllamaLLM(model="llama3")

# 3. Create a prompt template
template = """Answer the user's question based only on the following context.
If the answer is not contained in the context, say you don't know.

Context:
{context}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

# 4. Helper function to format retrieved documents into a single string
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 5. Build the modern LCEL RAG chain using the pipe (|) operator
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 6. Interactive Terminal Loop
print("🤖 Real Estate AI Assistant is ready! Type 'exit' or 'quit' to end.\n" + "-"*50)

while True:
    try:
        user_question = input("\nAsk a question: ").strip()
        
        # Check if the user wants to quit
        if user_question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
            
        # Skip empty inputs
        if not user_question:
            continue
            
        # Invoke the chain with the user's terminal input
        response = rag_chain.invoke(user_question)
        print(f"\nAnswer:\n{response}")
        print("-" * 50)
        
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
        break