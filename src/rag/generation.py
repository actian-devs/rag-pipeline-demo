GENERATORS = {}

# Which env var each provider's client reads when no api_key param is given. Callers
# gate on this (the HTTP API refuses an answer with no key rather than 500ing).
API_KEY_ENV = {
    "gemini": "GOOGLE_API_KEY",
    "ollama": None,
}


def missing_api_key(provider):
    import os

    env = API_KEY_ENV.get(provider)
    return env if env and not os.getenv(env) else None


def generator(name):
    def register(fn):
        GENERATORS[name] = fn
        return fn
    return register


def build_generator(spec):
    return build_chat(spec.name, **spec.params)


def build_chat(name, **params):
    try:
        factory = GENERATORS[name]
    except KeyError:
        raise ValueError(f"unknown generator {name!r}; "
                         f"registered: {', '.join(sorted(GENERATORS))}") from None
    return factory(**params)


def _lazy(make):
    client = None

    def invoke(messages):
        nonlocal client
        if client is None:
            client = make()
        return str(client.invoke(messages).content).strip()

    return invoke


@generator("gemini")
def _gemini(model, temperature=0.2, api_key=None, **client_kwargs):
    def make():
        from langchain_google_genai import ChatGoogleGenerativeAI
        kwargs = {"google_api_key": api_key} if api_key else {}  # else GOOGLE_API_KEY
        return ChatGoogleGenerativeAI(model=model, temperature=temperature,
                                      **kwargs, **client_kwargs)

    return _lazy(make)


@generator("ollama")
def _ollama(model, temperature=0.0, base_url=None, **client_kwargs):
    def make():
        from langchain_ollama import ChatOllama
        kwargs = {"base_url": base_url} if base_url else {}
        return ChatOllama(model=model, temperature=temperature, **kwargs, **client_kwargs)

    return _lazy(make)
