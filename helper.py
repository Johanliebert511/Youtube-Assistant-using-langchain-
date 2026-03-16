from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain.agents import load_tools
from langchain.agents import initialize_agent
from langchain.agents import AgentType

def generate_pet_name(animal_type, pet_color):
    llm = OllamaLLM(model = "qwen3:4b", temperature = 0.7)
    prompt_template = PromptTemplate(
        input_variables = ['animal_type', 'pet_color'],
        template = "i have a {animal_type} and its color is {pet_color} just suggest me 5 names dont need any reason"
    )
    chain = prompt_template | llm | StrOutputParser()
    response = chain.invoke({'animal_type' : animal_type, 'pet_color' : pet_color})
    return response

def langchain_agent():
    llm = OllamaLLM(model = "qwen3:4b", temperature = 0.7)
    tools = load_tools(["wikipedia", "llm-match"], llm = llm)
    agent = initialize_agent(tools, llm, agent = AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose = True)
    result = agent.run("what is the average age of a dog? multiply age by 3")
    print(result)

if __name__ == "__main__":
    print(generate_pet_name("cat", "black"))
