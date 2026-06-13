import os

# ============================================================
# Конфигурация
# ============================================================

# --- API Telegram (получите на https://my.telegram.org) ---
API_ID = 2040  # дефолт из Telegram Desktop; свой ключ: https://my.telegram.org/apps
API_HASH = "b18441a1ff607e10a989891a5462e627"
PHONE = ""  # укажите номер в settings.env или TG_PHONE
SESSION_NAME = "ai_session"


# --- Канал/чат для логов ---
LOG_CHANNEL = ""

# --- Режим ответов ---
REPLY_IN_PRIVATE = True
REPLY_IN_GROUPS = False
REPLY_DELAY_SEC = (10, 50)

# --- Обучение ---
HISTORY_FILE = "chat_history.txt"
MODEL_PATH = "model.pt"
TRAIN_EPOCHS = 1000
ONLINE_LEARN = True
ONLINE_EVERY = 25

# --- Бэкенд инференса ---
# MODEL_BACKEND: auto (автоматически) | gguf | minigpt
MODEL_BACKEND = "auto"
GGUF_MODEL_PATH = ""
# Необязательная мультимодальная проекция для визуальных GGUF-моделей (LLaVA/Qwen2.5-VL и т. д.).
# Оставьте пустым для текстовых моделей.
GGUF_MMPROJ_PATH = ""
# Настройки контекста GGUF:
# - GGUF_N_CTX: окно контекста промпта в токенах (больше = лучше память, выше расход RAM/VRAM)
# - GGUF_CONTEXT_TURNS: сколько последних обменов репликами хранить в памяти чата
GGUF_N_CTX = 102400
GGUF_CONTEXT_TURNS = 12
# Легкий профиль квантизации для слабых ПК.
# По умолчанию False: не переквантизировать GGUF автоматически в TurboQuant, если это явно не включено.
ENABLE_TURBOQUANT = False

# --- Наборы данных для обучения ---
DATASETS = [
    {
        "path": "chat_history.txt",
        "weight": 3.0,
        "name": "Переписка",
    }
]

# --- Модель ---
VOCAB_SIZE = 50000
D_MODEL = 512
N_HEADS = 8
N_LAYERS = 8
D_FF = 1024
MAX_SEQ_LEN = 512
DROPOUT = 0.1

# --- Генерация ---
MAX_NEW_TOKENS = 800
TEMPERATURE = 0.7
TOP_K = 50
TOP_P = 0.92

# --- Логирование ---
LOG_INTERVAL_MINUTES = 1
LOG_INTERVAL_HOURS = LOG_INTERVAL_MINUTES / 60


def _strip_numeric_suffix(value: str) -> str:
    stripped = value.strip()
    if len(stripped) > 1 and stripped[-1].lower() == "m":
        return stripped[:-1].strip()
    return stripped


def _is_valid_phone(phone: str) -> bool:
    digits = "".join(ch for ch in phone if ch.isdigit())
    return len(digits) >= 7


def validate_telegram_config() -> None:
    missing = []
    if API_ID <= 0:
        missing.append("API_ID/TG_API_ID")
    if not API_HASH:
        missing.append("API_HASH/TG_API_HASH")
    if not _is_valid_phone(PHONE):
        missing.append("PHONE/TG_PHONE")

    if missing:
        raise RuntimeError(
            "Telegram user login requires your own API credentials from "
            "https://my.telegram.org/apps. "
            "Missing: " + ", ".join(missing)
        )


def _load_gui_env(path: str) -> dict:
    values = {}
    if not os.path.exists(path):
        return values

    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                line = line.lstrip("\ufeff")
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                if key:
                    values[key] = value.strip()
    except OSError:
        return {}

    return values


def _to_bool(value: str, default: bool) -> bool:
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    return default


def _to_int(value: str, default: int) -> int:
    try:
        return int(_strip_numeric_suffix(value))
    except (TypeError, ValueError, AttributeError):
        return default


def _to_positive_int(value: str, default: int) -> int:
    parsed = _to_int(value, default)
    return parsed if parsed > 0 else default


def _to_positive_float(value: str, default: float) -> float:
    parsed = _to_float(value, default)
    return parsed if parsed > 0 else default


def _non_empty(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _to_float(value: str, default: float) -> float:
    try:
        return float(_strip_numeric_suffix(value))
    except (TypeError, ValueError, AttributeError):
        return default


def _resolve_gui_settings_path() -> str:
    root = os.path.dirname(__file__)
    candidates = [
        os.path.join(root, "config_ui_py", "settings.env"),
        os.path.join(root, "config_ui_cpp", "settings.env"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def _apply_gui_overrides() -> None:
    global API_ID, API_HASH, PHONE, SESSION_NAME
    global LOG_CHANNEL, REPLY_IN_PRIVATE, REPLY_IN_GROUPS, REPLY_DELAY_SEC
    global HISTORY_FILE, MODEL_PATH, TRAIN_EPOCHS, ONLINE_LEARN, ONLINE_EVERY
    global MODEL_BACKEND, GGUF_MODEL_PATH, GGUF_MMPROJ_PATH, GGUF_N_CTX, GGUF_CONTEXT_TURNS, ENABLE_TURBOQUANT
    global D_MODEL, N_HEADS, N_LAYERS, D_FF, MAX_SEQ_LEN, DROPOUT
    global MAX_NEW_TOKENS, TEMPERATURE, TOP_K, TOP_P
    global LOG_INTERVAL_HOURS, LOG_INTERVAL_MINUTES

    settings_path = _resolve_gui_settings_path()
    overrides = _load_gui_env(settings_path)
    if not overrides:
        return

    if "API_ID" in overrides:
        API_ID = _to_positive_int(overrides["API_ID"], API_ID)
    api_hash = _non_empty(overrides.get("API_HASH"))
    if api_hash is not None:
        API_HASH = api_hash
    phone = _non_empty(overrides.get("PHONE"))
    if phone is not None:
        PHONE = phone
    session_name = _non_empty(overrides.get("SESSION_NAME"))
    if session_name is not None:
        SESSION_NAME = session_name
    log_channel = _non_empty(overrides.get("LOG_CHANNEL"))
    if log_channel is not None:
        LOG_CHANNEL = log_channel

    if "REPLY_IN_PRIVATE" in overrides:
        REPLY_IN_PRIVATE = _to_bool(overrides["REPLY_IN_PRIVATE"], REPLY_IN_PRIVATE)
    if "REPLY_IN_GROUPS" in overrides:
        REPLY_IN_GROUPS = _to_bool(overrides["REPLY_IN_GROUPS"], REPLY_IN_GROUPS)

    delay_min = REPLY_DELAY_SEC[0]
    delay_max = REPLY_DELAY_SEC[1]
    if "REPLY_DELAY_MIN" in overrides:
        delay_min = _to_int(overrides["REPLY_DELAY_MIN"], delay_min)
    if "REPLY_DELAY_MAX" in overrides:
        delay_max = _to_int(overrides["REPLY_DELAY_MAX"], delay_max)
    if "REPLY_DELAY_SEC" in overrides:
        raw_parts = [p.strip() for p in overrides["REPLY_DELAY_SEC"].split(",")]
        if len(raw_parts) == 2:
            delay_min = _to_int(raw_parts[0], delay_min)
            delay_max = _to_int(raw_parts[1], delay_max)
    if delay_min > delay_max:
        delay_min, delay_max = delay_max, delay_min
    REPLY_DELAY_SEC = (delay_min, delay_max)

    if "HISTORY_FILE" in overrides:
        HISTORY_FILE = overrides["HISTORY_FILE"]
    if "MODEL_PATH" in overrides:
        MODEL_PATH = overrides["MODEL_PATH"]
    if "TRAIN_EPOCHS" in overrides:
        TRAIN_EPOCHS = _to_int(overrides["TRAIN_EPOCHS"], TRAIN_EPOCHS)
    if "ONLINE_LEARN" in overrides:
        ONLINE_LEARN = _to_bool(overrides["ONLINE_LEARN"], ONLINE_LEARN)
    if "ONLINE_EVERY" in overrides:
        ONLINE_EVERY = _to_int(overrides["ONLINE_EVERY"], ONLINE_EVERY)

    if "MODEL_BACKEND" in overrides:
        MODEL_BACKEND = overrides["MODEL_BACKEND"].strip().lower()
    if "GGUF_MODEL_PATH" in overrides:
        GGUF_MODEL_PATH = overrides["GGUF_MODEL_PATH"]
    if "GGUF_MMPROJ_PATH" in overrides:
        GGUF_MMPROJ_PATH = overrides["GGUF_MMPROJ_PATH"]
    if "GGUF_N_CTX" in overrides:
        GGUF_N_CTX = _to_positive_int(overrides["GGUF_N_CTX"], GGUF_N_CTX)
    if "GGUF_CONTEXT_TURNS" in overrides:
        GGUF_CONTEXT_TURNS = _to_positive_int(overrides["GGUF_CONTEXT_TURNS"], GGUF_CONTEXT_TURNS)
    if "ENABLE_TURBOQUANT" in overrides:
        ENABLE_TURBOQUANT = _to_bool(overrides["ENABLE_TURBOQUANT"], ENABLE_TURBOQUANT)

    if "D_MODEL" in overrides:
        D_MODEL = _to_int(overrides["D_MODEL"], D_MODEL)
    if "N_HEADS" in overrides:
        N_HEADS = _to_int(overrides["N_HEADS"], N_HEADS)
    if "N_LAYERS" in overrides:
        N_LAYERS = _to_int(overrides["N_LAYERS"], N_LAYERS)
    if "D_FF" in overrides:
        D_FF = _to_int(overrides["D_FF"], D_FF)
    if "MAX_SEQ_LEN" in overrides:
        MAX_SEQ_LEN = _to_int(overrides["MAX_SEQ_LEN"], MAX_SEQ_LEN)
    if "DROPOUT" in overrides:
        DROPOUT = _to_float(overrides["DROPOUT"], DROPOUT)

    if "MAX_NEW_TOKENS" in overrides:
        MAX_NEW_TOKENS = _to_int(overrides["MAX_NEW_TOKENS"], MAX_NEW_TOKENS)
    if "TEMPERATURE" in overrides:
        TEMPERATURE = _to_float(overrides["TEMPERATURE"], TEMPERATURE)
    if "TOP_K" in overrides:
        TOP_K = _to_int(overrides["TOP_K"], TOP_K)
    if "TOP_P" in overrides:
        TOP_P = _to_float(overrides["TOP_P"], TOP_P)

    if "LOG_INTERVAL_HOURS" in overrides:
        LOG_INTERVAL_HOURS = _to_positive_float(overrides["LOG_INTERVAL_HOURS"], LOG_INTERVAL_HOURS)
        LOG_INTERVAL_MINUTES = LOG_INTERVAL_HOURS * 60
    if "LOG_INTERVAL_MINUTES" in overrides:
        LOG_INTERVAL_MINUTES = _to_positive_float(overrides["LOG_INTERVAL_MINUTES"], LOG_INTERVAL_MINUTES)
        LOG_INTERVAL_HOURS = LOG_INTERVAL_MINUTES / 60


def _apply_runtime_env_overrides() -> None:
    global API_ID, API_HASH, PHONE, SESSION_NAME
    global MODEL_BACKEND, GGUF_MODEL_PATH, GGUF_MMPROJ_PATH, GGUF_N_CTX, GGUF_CONTEXT_TURNS, ENABLE_TURBOQUANT
    global LOG_INTERVAL_HOURS, LOG_INTERVAL_MINUTES
    global LOG_CHANNEL

    api_id_env = _non_empty(os.getenv("TG_API_ID"))
    if api_id_env is not None:
        API_ID = _to_positive_int(api_id_env, API_ID)

    api_hash_env = _non_empty(os.getenv("TG_API_HASH"))
    if api_hash_env is not None:
        API_HASH = api_hash_env

    phone_env = _non_empty(os.getenv("TG_PHONE"))
    if phone_env is not None:
        PHONE = phone_env

    session_name_env = _non_empty(os.getenv("TG_SESSION_NAME"))
    if session_name_env is not None:
        SESSION_NAME = session_name_env

    log_channel_env = _non_empty(os.getenv("LOG_CHANNEL"))
    if log_channel_env is not None:
        LOG_CHANNEL = log_channel_env

    model_backend_env = _non_empty(os.getenv("MODEL_BACKEND"))
    if model_backend_env is not None:
        MODEL_BACKEND = model_backend_env.lower()

    gguf_model_env = os.getenv("GGUF_MODEL_PATH")
    if gguf_model_env is not None:
        GGUF_MODEL_PATH = gguf_model_env.strip()

    gguf_mmproj_env = os.getenv("GGUF_MMPROJ_PATH")
    if gguf_mmproj_env is not None:
        GGUF_MMPROJ_PATH = gguf_mmproj_env.strip()

    gguf_n_ctx_env = _non_empty(os.getenv("GGUF_N_CTX"))
    if gguf_n_ctx_env is not None:
        GGUF_N_CTX = _to_positive_int(gguf_n_ctx_env, GGUF_N_CTX)

    gguf_context_turns_env = _non_empty(os.getenv("GGUF_CONTEXT_TURNS"))
    if gguf_context_turns_env is not None:
        GGUF_CONTEXT_TURNS = _to_positive_int(gguf_context_turns_env, GGUF_CONTEXT_TURNS)

    ENABLE_TURBOQUANT = _to_bool(
        os.getenv("ENABLE_TURBOQUANT", str(ENABLE_TURBOQUANT)),
        ENABLE_TURBOQUANT,
    )

    log_interval_minutes_env = _non_empty(os.getenv("LOG_INTERVAL_MINUTES"))
    if log_interval_minutes_env is not None:
        LOG_INTERVAL_MINUTES = _to_positive_float(log_interval_minutes_env, LOG_INTERVAL_MINUTES)
        LOG_INTERVAL_HOURS = LOG_INTERVAL_MINUTES / 60
    else:
        log_interval_hours_env = _non_empty(os.getenv("LOG_INTERVAL_HOURS"))
        if log_interval_hours_env is not None:
            LOG_INTERVAL_HOURS = _to_positive_float(log_interval_hours_env, LOG_INTERVAL_HOURS)
            LOG_INTERVAL_MINUTES = LOG_INTERVAL_HOURS * 60


_apply_gui_overrides()
_apply_runtime_env_overrides()
