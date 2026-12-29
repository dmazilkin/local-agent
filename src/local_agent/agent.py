import os

from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic import BaseModel, FilePath, HttpUrl


class Config(BaseModel):
    base_url: HttpUrl 
    model_name: str 
    system_prompt_path: FilePath 

    
def get_config()->Config:
    load_dotenv()
    
    base_url=os.getenv('LLM_BASE_URL')
    model_name=os.getenv('MODEL_NAME')
    system_prompt_path=os.getenv('SYSTEM_PROMPT_PATH')
    
    return Config.model_validate({"base_url":  base_url, "model_name": model_name, "system_prompt_path": system_prompt_path})

def get_system_prompt(config: Config)->str:
    content = ''
    with open(config.system_prompt_path) as f:
        content = f.read()
    
    return content
    
def config_model(config: Config)->OpenAIChatModel:
    provider = OpenAIProvider(
        base_url=str(config.base_url),
        api_key="dummy",
    )
    
    model = OpenAIChatModel(
        model_name=config.model_name, 
        provider=provider,
    )

    return model
    
def initialize_agent()->Agent:
    config = get_config()
    system_prompt=get_system_prompt(config)
    model = config_model(config)
    agent = Agent(model=model, system_prompt=system_prompt)

    return agent

def main():
    agent = initialize_agent()
    
    while True:
        user_input = input('> ')
        result = agent.run_sync(user_prompt=user_input)
        print(result.output)
     
     
if __name__ == '__main__':
    main()