"""Supported language definitions for PLaMo Translate."""

from __future__ import annotations

from app.schemas.translate import LanguageItem

SUPPORTED_LANGUAGES: list[LanguageItem] = [
    LanguageItem(code="ja", name="Japanese", native_name="日本語", plamo2_name="Japanese"),
    LanguageItem(code="en", name="English", native_name="English", plamo2_name="English"),
    LanguageItem(code="zh", name="Chinese", native_name="中文", plamo2_name="Chinese"),
    LanguageItem(code="ko", name="Korean", native_name="한국어", plamo2_name="Korean"),
    LanguageItem(code="fr", name="French", native_name="Français", plamo2_name="French"),
    LanguageItem(code="de", name="German", native_name="Deutsch", plamo2_name="German"),
    LanguageItem(code="es", name="Spanish", native_name="Español", plamo2_name="Spanish"),
    LanguageItem(code="it", name="Italian", native_name="Italiano", plamo2_name="Italian"),
    LanguageItem(code="pt", name="Portuguese", native_name="Português", plamo2_name="Portuguese"),
    LanguageItem(code="ru", name="Russian", native_name="Русский", plamo2_name="Russian"),
]

LANGUAGE_BY_CODE: dict[str, LanguageItem] = {lang.code: lang for lang in SUPPORTED_LANGUAGES}


def resolve_plamo2_language_name(code: str) -> str:
    """Resolve an ISO language code to PLaMo-2 language label."""
    item = LANGUAGE_BY_CODE.get(code.lower())
    if item:
        return item.plamo2_name
    return code
