import streamlit as st
from langchain_helper import create_vector_db, get_qa_chain

st.set_page_config(
    page_title="Codebasics Q&A",
    page_icon="🌱",
    layout="centered",
)

st.title("Codebasics Q&A 🌱")
st.write("Ask questions about Codebasics courses and bootcamps.")

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if st.button("Create Knowledgebase"):
    with st.spinner("Reading FAQs and creating the FAISS knowledgebase..."):
        try:
            message = create_vector_db()
            st.session_state.qa_chain = None
            st.success(message)
        except Exception as exc:
            st.error(f"Could not create knowledgebase: {exc}")

with st.form("question_form"):
    question = st.text_input(
        "Question:",
        placeholder="What is the duration of this bootcamp? Do you provide a job guarantee?",
    )
    submitted = st.form_submit_button("Get Answer")

if submitted:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            if st.session_state.qa_chain is None:
                with st.spinner("Loading knowledgebase..."):
                    st.session_state.qa_chain = get_qa_chain()

            with st.spinner("Finding your answer..."):
                response = st.session_state.qa_chain.invoke({"query": question})

            st.header("Answer")
            st.write(response["result"])

            with st.expander("View source FAQs"):
                for index, doc in enumerate(response["source_documents"], start=1):
                    st.markdown(f"**Source {index}**")
                    st.write(doc.page_content)
                    st.divider()

        except Exception as exc:
            st.error(f"Could not answer the question: {exc}")






