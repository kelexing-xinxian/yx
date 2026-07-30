"""Import boundary tests."""


def test_assistant_package_import_is_lightweight():
    import src.assistant as assistant

    assert "HardwareAssistant" in assistant.__all__
    assert "auto" in assistant.PARADIGM_LABELS


def test_services_package_import_is_lightweight():
    import src.services as services

    assert "invalidate_caches" in services.__all__
