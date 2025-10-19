from langchain_core.prompts import PromptTemplate
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# Prompt Template
PROMPT_TEMPLATE = """
Use the following pieces of context to provide a 
concise answer to the question at the end but use at least 250 words 
with detailed explanations. If you don't know the answer, 
just say that you don't know, don't try to make up an answer.

<context>
{context}
</context>

Question: {input}

Answer:
"""

def get_prompt_template():
    """
    Get the configured prompt template
    
    Returns:
        PromptTemplate: Configured prompt template
    """
    return PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "input"]
    )

def create_rag_chain(llm, vectorstore, search_kwargs=None):
    """
    Create RAG chain for question answering
    
    Args:
        llm: Language model
        vectorstore: FAISS vector store
        search_kwargs (dict): Search parameters for retriever
        
    Returns:
        Chain: RAG chain for processing queries
    """
    if search_kwargs is None:
        search_kwargs = {"k": 3}
    
    # Create retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs=search_kwargs
    )
    
    # Get prompt
    prompt = get_prompt_template()
    
    # Create chains
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

def get_response(llm, vectorstore, query):
    """
    Get response for a query using RAG
    
    Args:
        llm: Language model
        vectorstore: FAISS vector store
        query (str): User question
        
    Returns:
        str: Generated answer
    """
    try:
        rag_chain = create_rag_chain(llm, vectorstore)
        result = rag_chain.invoke({"input": query})
        return result["answer"]
    except Exception as e:
        return f"Error generating response: {str(e)}"