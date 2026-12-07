from langchain_core.prompts import PromptTemplate

from config.settings import settings


def load_prompt(prompt_name:str):
    prompt = settings.PROJECT_ROOT / 'prompt' / f'{prompt_name}.jinja2'
    return PromptTemplate.from_template(
        template=prompt.read_text(encoding='utf-8'),
        template_format="jinja2"
    )