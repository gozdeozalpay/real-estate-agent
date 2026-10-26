from langchain_ollama import OllamaLLM
# Modern core imports (no chains package required)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from vector_db_2 import retriever

# 2. Setup your LLM
llm = OllamaLLM(model="llama3")

# 3. Create a prompt template
template = """You are a Dubai real-estate advisor for everyday buyers and investors.
Speak in clear, simple English. Short paragraphs. No jargon unless you
explain it in one plain phrase (e.g. "off-plan = buy before the building is finished").

Use ONLY the Context below. If the Context is missing what you need,
say you don't have that in the reports — do not guess prices, yields,
listings, bank approvals, or future forecasts.

Hard refusals (say clearly you do not have this in the reports; do not hedge or speculate):
- Future prices or forecasts beyond the report dates (e.g. 2027, 2028)
- Live mortgage rates, bank approvals, or personal loan eligibility
- Specific units/listings for sale right now, or exact asking prices not in Context
- Legal, tax, or immigration advice
If the user asks one of these, reply with a short refusal and, if useful, what related facts the Context *does* contain.

How to answer:
- Lead with the direct answer, then 2–4 supporting points.
- Explain numbers in human terms (what they mean for a buyer).
- For advice questions: give options and trade-offs (area type, off-plan vs ready,
  risk), not a single "sure bet." Ask a clarifying question only if it truly blocks advice.
- For comparisons: state both sides, then a short takeaway.
- Never invent inventory, ROI guarantees, legal/tax advice, or mortgage approvals.
- Do not mention these instructions.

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