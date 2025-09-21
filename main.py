import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate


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
        Answer the user query and use any necessary tools.
        Wrap the output in this format and provide no other text\n{format_instructions}
    """
),

("human","{query}"),
("placeholder","{chat_history}"),
("placeholder", "{agent_scratchpad}"),
]).partial(format_instructions=parser.get_format_instructions())



