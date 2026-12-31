import os

from dotenv import load_dotenv
from langfuse import Langfuse, get_client, observe, propagate_attributes
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic import BaseModel, FilePath, HttpUrl

from local_agent.guardrails import Guardrail, PromptInjectionResult


class Config(BaseModel):
    base_url: HttpUrl
    model_name: str
    model_api_key: str
    text_classification: str
    system_prompt_path: FilePath


def get_config() -> Config:
    load_dotenv()

    base_url = os.getenv("MODEL_BASE_URL")
    model_name = os.getenv("MODEL_NAME")
    model_api_key = os.getenv("MODEL_API_KEY")
    system_prompt_path = os.getenv("SYSTEM_PROMPT_PATH")
    text_classification = os.getenv("TEXT_CLASSIFICATION")

    return Config.model_validate(
        {
            "base_url": base_url,
            "model_name": model_name,
            "model_api_key": model_api_key,
            "text_classification": text_classification,
            "system_prompt_path": system_prompt_path,
        }
    )


def get_system_prompt(config: Config) -> str:
    content = ""
    with open(config.system_prompt_path) as f:
        content = f.read()

    return content


def config_model(config: Config) -> OpenAIChatModel:
    provider = OpenAIProvider(
        base_url=str(config.base_url),
        api_key=config.model_api_key,
    )

    model = OpenAIChatModel(
        model_name=config.model_name,
        provider=provider,
    )

    return model


def initialize_agent(config: Config) -> Agent:
    system_prompt = get_system_prompt(config)
    model = config_model(config)
    agent = Agent(model=model, system_prompt=system_prompt)

    return agent


def initialize_langfuse() -> Langfuse:
    langfuse = get_client()
    if not langfuse.auth_check():
        raise ConnectionError("Langfuse connection failed.")
    Agent.instrument_all()
    return langfuse


@observe(name="input_guardrail", as_type="guardrail")
def check_input(user_input: str, guardrail: Guardrail) -> PromptInjectionResult:
    prompt_injection = guardrail.check_prompt_injection(user_input)

    return prompt_injection


@observe(name="handle_message")
def process_user_input(
    agent: Agent,
    guardrail: Guardrail,
    langfuse: Langfuse,
    memory: list[ModelMessage],
    user_input: str,
) -> str:
    check_input_result = check_input(user_input, guardrail)
    is_allowed = not check_input_result.is_prompt_injection
    langfuse.score_current_trace(
        name="prompt_injection",
        value=check_input_result.prompt_injection_score,
        data_type="NUMERIC",
        comment="allowed" if is_allowed else "blocked",
    )
    if is_allowed:
        result = agent.run_sync(user_prompt=user_input, message_history=memory)
        memory.extend(result.new_messages())
        return result.output
    else:
        return "Сообщение нарушает политику безопасности. Переформулируйте ваш запрос."


def main():
    config = get_config()
    langfuse = initialize_langfuse()
    guardrail = Guardrail(config.text_classification)
    agent = initialize_agent(config)
    memory: list[ModelMessage] = list()
    session_id = "default"

    try:
        while True:
            user_input = input("> ")
            with propagate_attributes(session_id=session_id):
                result = process_user_input(
                    agent=agent,
                    guardrail=guardrail,
                    langfuse=langfuse,
                    memory=memory,
                    user_input=user_input,
                )
            print(result)
    except KeyboardInterrupt:
        print("Local agent is closed")
    finally:
        langfuse.flush()


if __name__ == "__main__":
    main()
