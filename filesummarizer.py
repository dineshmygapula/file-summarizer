from langchain_ollama import ChatOllama
from langchain.agents import create_react_agent,AgentExecutor
from langchain import hub
from langchain.tools import Tool
def read_file(Query:str)->str:
    with open(Query,'r',encoding="UTF-8") as f:
        content=f.read(500)
    return content

file_tool=Tool(
    name="ReadFile",
    func=read_file,
    description="Read a local text file and return a summary"
)
llm=ChatOllama(model="llama2",temperature=0)
prompt=hub.pull("hwchase17/react")
agent=create_react_agent(
    tools=[file_tool],
    prompt=prompt,
    llm=llm
)
agent_executor=AgentExecutor(
    agent=agent,
    tools=[file_tool],
    verbose=True,
    handle_parsing_errors=True
)
Query= input("enter the path of the file:")
response=agent_executor.invoke({"input":Query})
print(response)