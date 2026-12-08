import json
import os
import threading
from flask import request, has_request_context

_thread_local = threading.local()

_locales_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'locales')

# Load language registry
with open(os.path.join(_locales_dir, 'languages.json'), 'r', encoding='utf-8') as f:
    _languages = json.load(f)

# Load translation files
_translations = {}
for filename in os.listdir(_locales_dir):
    if filename.endswith('.json') and filename != 'languages.json':
        locale_name = filename[:-5]
        with open(os.path.join(_locales_dir, filename), 'r', encoding='utf-8') as f:
            _translations[locale_name] = json.load(f)


def set_locale(locale: str):
    """Set locale for current thread. Call at the start of background threads."""
    _thread_local.locale = locale


def get_locale() -> str:
    if has_request_context():
        raw = request.headers.get('Accept-Language', 'zh')
        return raw if raw in _translations else 'zh'
    return getattr(_thread_local, 'locale', 'zh')


def t(key: str, **kwargs) -> str:
    locale = get_locale()
    messages = _translations.get(locale, _translations.get('zh', {}))

    value = messages
    for part in key.split('.'):
        if isinstance(value, dict):
            value = value.get(part)
        else:
            value = None
            break

    if value is None:
        value = _translations.get('zh', {})
        for part in key.split('.'):
            if isinstance(value, dict):
                value = value.get(part)
            else:
                value = None
                break

    if value is None:
        return key

    if kwargs:
        for k, v in kwargs.items():
            value = value.replace(f'{{{k}}}', str(v))

    return value


def get_llm_locale() -> str:
    """Language the LLM writes in: MIROFISH_LLM_LANGUAGE when set, else the UI locale.

    The override covers callers that send no Accept-Language and background
    threads that never called set_locale, both of which otherwise mean 'zh'.
    """
    forced = os.environ.get('MIROFISH_LLM_LANGUAGE', '').strip()
    return forced if forced in _languages else get_locale()


def llm_writes_chinese() -> bool:
    """True for zh and zh-TW alike; get_llm_locale() tells the two apart."""
    return get_llm_locale().startswith('zh')


def get_language_instruction() -> str:
    lang_config = _languages.get(get_llm_locale(), _languages.get('zh', {}))
    return lang_config.get('llmInstruction', '请使用中文回答。')


def get_strict_language_instruction() -> str:
    """Language instruction for simulated agents, which carry chat memory.

    An agent that has already answered in another language tends to keep
    using it, so the plain instruction is not always enough on its own.
    """
    instruction = get_language_instruction()
    locale = get_llm_locale()
    if locale == 'zh':
        return instruction
    if locale == 'zh-TW':
        # Prompts and agent memory are often Simplified, which pulls replies that way.
        return (
            f"重要：{instruction}即使先前的訊息或上方的指示是簡體中文或其他語言，"
            "所有回答都必須使用繁體中文，不得使用簡體字。"
        )
    return (
        f"IMPORTANT: {instruction} Write every answer in that language, even if "
        "earlier messages in this conversation or the instructions above are "
        "in a different language."
    )
