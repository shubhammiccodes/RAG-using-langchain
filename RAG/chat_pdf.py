# install required pkgs
# pip3 install langchain langchain_ollama langchain_chroma pymupdf langchain-community

def load_pdf_and_create_vector_store():
    from langchain_community.document_loaders import PyMuPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_chroma import Chroma
    from langchain_ollama import OllamaEmbeddings

    # create a loader for the PDF file
    loader = PyMuPDFLoader(file_path="./Shubham_AI_5YOE_02_2026_ServingNotice.pdf")

    # load the PDF file
    documents = loader.load()

    # create a text splitter to split the documents into smaller chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    # create the chunks by splitting the documents
    chunks = text_splitter.split_documents(documents) 

    # create an embedding model using Ollama
    embedding_model = OllamaEmbeddings(model="llama3.1")

    # create chroma vector store from the chunks and the embedding model
    chroma_db  = Chroma(
        persist_directory="./rag_db",
        collection_name="resume_pdf_chunks",
        embedding_function=embedding_model
    )

    # add the chunks to the chroma vector store
    chroma_db.add_documents(chunks)

# load_pdf_and_create_vector_store()


# load_pdf_and_create_vector_store()    
def retrieve_docs_and_generate_response():
    from langchain_chroma import Chroma
    from langchain_ollama import OllamaEmbeddings
    from langchain_ollama import ChatOllama
    from langchain_core.prompts import ChatPromptTemplate


    # create an embedding model using Ollama
    embedding_model = OllamaEmbeddings(model="llama3.1")

    # create chroma vector store from the chunks and the embedding model
    chroma_db  = Chroma(
        persist_directory="./rag_db",
        collection_name="resume_pdf_chunks",
        embedding_function=embedding_model
    )

    # get the retriever from the chroma vector store
    retriever = chroma_db.as_retriever()

    # create an LLM model using Ollama
    llm = ChatOllama(model="llama3.1")

    # create the RAG prompt template
    rag_prompt_template = """
        You are an assistant who will answer users questions.
        Use the context provided to answer the questions.
        If you can not answer the question, please do not create any fake answer.
        Instead say you can not answer the question.
        Try answering the question in details.

        Question:
        {question}

        Context:
        {context}

        Answer:
    """

    # create a chat prompt template from the RAG prompt template
    chat_prompt_template = ChatPromptTemplate.from_template(rag_prompt_template)


    while True:
        # get the user query
        question = input("Enter your question: ")

        # terminate the loop if the user wants to exit
        if (question == "exit") or (question == "quit"):
            print("Exiting the program.")
            break

        # find the relevant documents from the chroma vector store using the retriever
        relevant_docs = retriever.invoke(question)

        #create the context by joining the content of the relevant documents
        context = "\n\n".join([doc.page_content for doc in relevant_docs])

        # create the prompt by formatting the chat prompt template with the user query and the context
        prompt = chat_prompt_template.invoke({
            "question": question,
            "context": context
            })

        # get the response from the LLM model by passing the prompt
        response = llm.invoke(prompt)
        print(response.content)
        print("-" * 80)
        print()

retrieve_docs_and_generate_response()    

        


