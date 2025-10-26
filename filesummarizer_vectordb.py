from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain.agents import create_react_agent, AgentExecutor
from langchain.prompts import PromptTemplate
from langchain.tools import Tool
from langchain.docstore.document import Document
import os


loaded_files = set()

def load_store_text_file(query: str) -> str:
    try:
        abs_path = os.path.abspath(query)
        if not abs_path.lower().endswith(".txt"):
            return "Error: enter a text file"
        with open(abs_path, 'r', encoding="UTF-8") as f:
            content = f.read()
        if not content:
            return "File is empty"

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_text(content)
        documents = [Document(page_content=chunk, metadata={"source": abs_path}) for chunk in chunks]

        embeddings = OllamaEmbeddings(model="nomic-embed-text")

        vector_stores = Chroma.from_documents(
            documents,
            embedding=embeddings,
            collection_name="file_content",
            persist_directory="./chroma_db"
        )
        return f"{query} file loaded and stored successfully."
    except Exception as e:
        return f"Error processing the text file: {str(e)}"

def summary_file(query: str) -> str:
    try:
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        vector_stores = Chroma(
            collection_name="file_content",
            embedding_function=embeddings,
            persist_directory="./chroma_db"
        )
        result = vector_stores.similarity_search(query, k=3)
        context = "\n".join([doc.page_content for doc in result])
        llm = ChatOllama(model="qwen2.5:3b", base_url="https://ollamaserver.dealwallet.com/")
        prompt = f"Summarize the following content in 2-3 sentences:\n{context}"
        summarizer = llm.invoke(prompt).content
        return f"Summary: {summarizer}"
    except Exception as e:
        return f"Error summarizing file: {str(e)}"


load_file_tool = Tool(
    name="LoadTextFile",
    func=load_store_text_file,
    description="Load and store a text file (.txt) into the vector database. Input should be the full file path."
)

summary_tool = Tool(
    name="SummaryFile", 
    func=summary_file,
    description="Generate a summary of the loaded text files. Can be called with 'summary', 'summarize' or specific questions about the content."
)

llm = ChatOllama(model="qwen2.5:3b", base_url="https://ollamaserver.dealwallet.com/")
custom_prompt = PromptTemplate.from_template("""
You are an assistant that processes and summarizes text files using the available tools. 
Follow this format exactly:

Question: {input}
Thought: [your reasoning]
Action: [tool name]
Action Input: [input to the tool]
Observation: [output from the tool]
Thought: [next reasoning step]
Final Answer: [final answer]

Tools available: {tool_names}
Tool descriptions: {tools}

If the input is a file path, use the LoadTextFile tool to load and store the file.
If the input is a summarization or analysis request, use the SummaryFile tool.

{agent_scratchpad}

Begin!

Question: {input}
Thought: Let me analyze what the user is asking for.
""")


agent = create_react_agent(
    tools=[load_file_tool, summary_tool],
    llm=llm,
    prompt=custom_prompt
)

agent_executor = AgentExecutor(
    tools=[load_file_tool, summary_tool],
    agent=agent,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=5
)

print("Welcome! First, enter a .txt file path to load.")
print("After loading, you can ask things like 'Summarize the file' or 'Give me key points'. Type 'exit' to quit.\n")

while True:
    query = input("Enter your query: ").strip()
    if query.lower() in ["exit", "quit"]:
        print("Goodbye 👋")
        break
    response = agent_executor.invoke({"input": query})
    print(response, "\n")