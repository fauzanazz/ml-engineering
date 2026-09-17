import logfire

_configured = False


def init_observability() -> None:
    global _configured
    if _configured:
        return
    logfire.configure(
        send_to_logfire="if-token-present", service_name="gepa-feedback-loop"
    )
    logfire.instrument_openai()
    _configured = True
