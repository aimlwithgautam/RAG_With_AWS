import streamlit as st
from bedrock_config import get_bedrock_embeddings, get_titan_llm, get_llama3_llm
from data_processing import process_pdf_data, load_vector_store
from rag_chain import get_response

# Page Configuration
st.set_page_config(
    page_title="Chat with PDF - AWS Bedrock",
    page_icon="💁",
    layout="wide"
)

def main():
    """Main Streamlit application"""
    
    # Header
    st.header("🤖Build an Intelligent PDF Chatbot with AWS Bedrock")
    st.markdown("---")
    
    # Initialize embeddings
    try:
        embeddings = get_bedrock_embeddings()
    except Exception as e:
        st.error(f"Error initializing embeddings: {e}")
        st.stop()
    
    # Sidebar for Vector Store Management
    with st.sidebar:
        st.title("📚 Vector Store Management")
        st.markdown("Upload your PDF files to the `data/` folder, then click the button below.")
        
        if st.button("🔄 Update Vector Store", use_container_width=True):
            with st.spinner("Processing PDF files..."):
                success = process_pdf_data(data_directory="data", embeddings=embeddings)
                if success:
                    st.success("✅ Vector store updated successfully!")
                else:
                    st.error("❌ Failed to process PDF files. Check the console for errors.")
        
        st.markdown("---")
        st.markdown("### ℹ️ Instructions")
        st.markdown("""
        1. Place PDF files in the `data/` folder
        2. Click 'Update Vector Store'
        3. Ask questions about your PDFs
        4. Choose between Titan or Llama3 models
        """)
    
    # Main content area
    col1, col2 = st.columns([3, 1])
    
    with col1:
        user_question = st.text_input(
            "Ask a question from your PDF files:",
            placeholder="e.g., What is the main topic discussed in the document?"
        )
    
    with col2:
        st.write("")  # Spacing
    
    # Model selection and output
    st.markdown("---")
    st.subheader("🧠 Select AI Model")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🚀 Titan Output", use_container_width=True, type="primary"):
            if not user_question:
                st.warning("⚠️ Please enter a question first!")
            else:
                with st.spinner("Generating response with Titan..."):
                    try:
                        faiss_index = load_vector_store(embeddings)
                        llm = get_titan_llm()
                        response = get_response(llm, faiss_index, user_question)
                        
                        st.markdown("### Amazon Titan Response:")
                        st.write(response)
                        st.success("✅ Done")
                    except Exception as e:
                        st.error(f"❌ Error: {e}")
    
    with col2:
        if st.button("🦙 Llama3 Output", use_container_width=True, type="secondary"):
            if not user_question:
                st.warning("⚠️ Please enter a question first!")
            else:
                with st.spinner("Generating response with Llama3..."):
                    try:
                        faiss_index = load_vector_store(embeddings)
                        llm = get_llama3_llm()
                        response = get_response(llm, faiss_index, user_question)
                        
                        st.markdown("### 📝 Llama3 Response:")
                        st.write(response)
                        st.success("✅ Done")
                    except Exception as e:
                        st.error(f"❌ Error: {e}")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: gray;'>Powered by AWS Bedrock | LangChain | Streamlit</p>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()

