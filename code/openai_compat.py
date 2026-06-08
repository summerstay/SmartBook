from openai import OpenAI


DEFAULT_OPENAI_COMPAT_API_KEY = "dummy"


def has_openai_compat(args):
    return bool(getattr(args, "openai_api_key", "") or getattr(args, "openai_base_url", ""))


def build_openai_client(api_key="", base_url=""):
    kwargs = {"api_key": api_key or DEFAULT_OPENAI_COMPAT_API_KEY}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def describe_openai_endpoint(model_name, base_url=""):
    if base_url:
        return f"OpenAI-compatible {model_name} via {base_url}"
    return f"OpenAI {model_name}"
