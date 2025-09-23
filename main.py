import json
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool

load_dotenv()

llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model = "llama-3.1-8b-instant",
    temperature=0.0,
    max_retries=2

)


class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]



parser = PydanticOutputParser(pydantic_object = ResearchResponse)
prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system",
    """
        You are a research assistant that will help generate a research paper.
        You are also an expert in searching resources from the web, regarding the topic given by the user.
        Answer the user query and use any necessary tools and make sure to think step by step for complex/reasoning problems.
        Wrap the output in this format and provide no other text {format_instructions}
    """
),

("human","{query}"),
("placeholder","{chat_history}"),
("placeholder", "{agent_scratchpad}"),
]).partial(format_instructions=parser.get_format_instructions())

tools = [search_tool]
agent = create_tool_calling_agent(
    llm = llm,
    prompt = prompt_template,
    tools=tools
)

agent_executor = AgentExecutor(agent = agent, verbose=True, tools = tools)

query=input("What can i help you research?")
raw_response = agent_executor.invoke({"query":query})

try:
    structured_data = parser.parse(raw_response.get("output"))
    print("\nStructured Data : ", structured_data)


except Exception as e:
    print("Error parsing the response", e, "Raw Response = ", raw_response)




