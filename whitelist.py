"""
Настройки whitelist/blacklist для Telegram-бота.

Модуль хранит персональные параметры для пользователей:
- можно разрешить или запретить ответы;
- можно добавлять префикс и суффикс к ответам;
- можно переопределять параметры генерации.

Быстрое добавление пользователя:
    wl.add_user(123456789, prefix="& ")

Как узнать Telegram ID:
    перешли сообщение пользователя боту @userinfobot
"""

import json
import os
from dataclasses import asdict, dataclass


@dataclass
class UserConfig:
    user_id: int
    name: str = "unknown"  # имя для удобства, на логику не влияет

    # Поведение ответов
    prefix: str = ""  # добавляется в начало каждого ответа
    suffix: str = ""  # добавляется в конец каждого ответа
    enabled: bool = True  # можно быстро отключить пользователя без удаления

    # Переопределение параметров генерации
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    max_tokens: int | None = None

    # Индивидуальная задержка ответа в секундах
    reply_delay: tuple[int, int] | None = None

    # Дополнительные флаги
    ignore: bool = False  # полностью игнорировать пользователя
    always_reply: bool = False  # отвечать даже если REPLY_IN_GROUPS=False

    def apply_prefix_suffix(self, text: str) -> str:
        if self.prefix:
            text = self.prefix + text
        if self.suffix:
            text = text + self.suffix
        return text


class Whitelist:
    def __init__(self, path: str = "whitelist.json"):
        self._path = path
        self._users: dict[int, UserConfig] = {}
        self._mode = "blacklist"

        if os.path.exists(path):
            self.load()

    def add_user(self, user_id: int, **kwargs) -> UserConfig:
        cfg = UserConfig(user_id=user_id, **kwargs)
        self._users[user_id] = cfg
        self.save()
        print(f"[Whitelist] added: {user_id} ({cfg.name})")
        return cfg

    def remove_user(self, user_id: int):
        if user_id in self._users:
            del self._users[user_id]
            self.save()
            print(f"[Whitelist] removed: {user_id}")

    def get(self, user_id: int) -> UserConfig | None:
        return self._users.get(user_id)

    def set_mode(self, mode: str):
        if mode not in ("whitelist", "blacklist"):
            raise ValueError("mode must be 'whitelist' or 'blacklist'")

        self._mode = mode
        self.save()

    def should_reply(self, user_id: int) -> bool:
        cfg = self._users.get(user_id)

        if cfg and cfg.ignore:
            return False

        if self._mode == "whitelist":
            return cfg is not None and cfg.enabled

        return True

    def process_reply(self, user_id: int, text: str) -> str:
        """Применяет prefix/suffix, если для пользователя они включены."""
        cfg = self._users.get(user_id)
        if cfg and cfg.enabled:
            return cfg.apply_prefix_suffix(text)
        return text

    def get_gen_params(self, user_id: int) -> dict:
        """
        Возвращает параметры генерации для пользователя.

        Если параметр у пользователя не задан, берётся значение из config.py.
        """
        from config import TEMPERATURE, TOP_K, TOP_P, MAX_NEW_TOKENS, REPLY_DELAY_SEC

        cfg = self._users.get(user_id)
        return {
            "temperature": cfg.temperature if cfg and cfg.temperature is not None else TEMPERATURE,
            "top_k": cfg.top_k if cfg and cfg.top_k is not None else TOP_K,
            "top_p": cfg.top_p if cfg and cfg.top_p is not None else TOP_P,
            "max_tokens": cfg.max_tokens if cfg and cfg.max_tokens is not None else MAX_NEW_TOKENS,
            "delay": cfg.reply_delay if cfg and cfg.reply_delay is not None else REPLY_DELAY_SEC,
        }

    def save(self):
        data = {
            "mode": self._mode,
            "users": {str(user_id): asdict(cfg) for user_id, cfg in self._users.items()},
        }
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self):
        with open(self._path, encoding="utf-8") as f:
            data = json.load(f)

        self._mode = data.get("mode", "blacklist")
        self._users.clear()

        for uid_str, cfg_data in data.get("users", {}).items():
            cfg_data["user_id"] = int(uid_str)
            if isinstance(cfg_data.get("reply_delay"), list):
                cfg_data["reply_delay"] = tuple(cfg_data["reply_delay"])
            self._users[int(uid_str)] = UserConfig(**cfg_data)

        print(f"[Whitelist] loaded {len(self._users)} users, mode={self._mode}")

    def __len__(self):
        return len(self._users)

    def __repr__(self):
        lines = [f"[Whitelist] mode={self._mode}, users={len(self._users)}"]
        for uid, cfg in self._users.items():
            status = "enabled" if cfg.enabled else "disabled"
            lines.append(
                f"  {status} {cfg.name} ({uid}) | "
                f"prefix={repr(cfg.prefix)} suffix={repr(cfg.suffix)} | "
                f"ignore={cfg.ignore}"
            )
        return "\n".join(lines)


# Глобальный экземпляр, который использует бот.
wl = Whitelist()


if __name__ == "__main__":
    # Пример настройки. Отредактируй под себя и запусти один раз.
    wl.set_mode("whitelist")

    wl.add_user(
        123456789,
        name="Лёха",
        prefix="& ",
    )
    wl.add_user(
        987654321,
        name="Катя",
        prefix="& ",
        suffix=" 🙂",
        temperature=0.7,
    )
    wl.add_user(
        111222333,
        name="Дима",
        prefix="",
        temperature=0.95,
        max_tokens=120,
    )
    wl.add_user(
        555666777,
        name="Спамер",
        ignore=True,
    )

    print(wl)
    print("\nwhitelist.json created")
