from langchain.chains import RetrievalQAWithSourcesChain
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

prompt_template = """
You are an AI News Research Assistant.

Use ONLY the provided context to answer the user's question.

If the answer is not present in the context, say:
"I could not find the answer in the provided articles."

Provide:
1. A clear and concise answer
2. Important key points
3. Sources from the context

{summaries}

Question: {question}

Answer:
"""

PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["summaries", "question"]
)

def get_qa_chain(vector_db):
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.2,
        api_key="API_KEY"
    )
    retriever = vector_db.as_retriever(search_kwargs={"k": 5})
    chain = RetrievalQAWithSourcesChain.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": PROMPT}
    )
    return chain