# When running, you might get the following warning: WARNING - Unknown model 'gemini-3.5-flash-lite': context window size not defined. Defaulting to 999_999_999.
# Feel free to ignore it, it's still requesting the correct model.

# to setup the api key, just copy your .env from exercises but rename HI_API_KEY to GEMINI_API_KEY

import os

from dotenv import load_dotenv

load_dotenv()

from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.toolkits import SearchToolkit
from camel.types import ModelPlatformType

if not os.getenv("GEMINI_API_KEY"):
    raise RuntimeError(
        "Set GEMINI_API_KEY to a Google AI Studio API key in your environment or .env file."
    )

model = ModelFactory.create(
    model_platform=ModelPlatformType.GEMINI,
    model_type="gemini-3.5-flash-lite",
    model_config_dict={},
)

search_tool = SearchToolkit().search_duckduckgo
agent = ChatAgent(model=model, tools=[search_tool])

questions = (
    "How many days are there in a year?",
    "What are the first 10 digits of pi?",
)

for question in questions:
    response = agent.step(question)
    print(f"\nQuestion: {question}\n{response.msgs[0].content}")
