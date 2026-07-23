from runners.model_settings import get_model_settings


def test_deepseek_v4_flash_forces_non_thinking_mode() -> None:
    settings = get_model_settings("deepseek-v4-flash")

    assert settings.include_usage is True
    assert settings.extra_body == {"thinking": {"type": "disabled"}}


def test_deepseek_v4_pro_forces_non_thinking_mode() -> None:
    settings = get_model_settings("deepseek-v4-pro")

    assert settings.include_usage is True
    assert settings.extra_body == {"thinking": {"type": "disabled"}}


def test_other_models_do_not_receive_deepseek_thinking_override() -> None:
    settings = get_model_settings("deepseek-chat")

    assert settings.include_usage is True
    assert settings.extra_body is None


def test_qwen36_plus_disables_dashscope_thinking() -> None:
    settings = get_model_settings("qwen3.6-plus")

    assert settings.include_usage is True
    assert settings.extra_body == {"enable_thinking": False}


def test_qwen36_flash_snapshot_disables_dashscope_thinking() -> None:
    settings = get_model_settings("qwen3.6-flash-2026-04-16")

    assert settings.include_usage is True
    assert settings.extra_body == {"enable_thinking": False}
