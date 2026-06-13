from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk


@dataclass(frozen=True)
class FieldSpec:
    key: str
    label: str
    field_type: str  # text | bool | combo
    default: str
    hint: str
    group: str
    options: tuple[str, ...] = ()


FIELDS: tuple[FieldSpec, ...] = (
    FieldSpec("API_ID", "API ID Telegram", "text", "0", "ID приложения Telegram с сайта my.telegram.org/apps.", "telegram"),
    FieldSpec("API_HASH", "API Hash Telegram", "text", "", "Секретный ключ приложения Telegram (строка).", "telegram"),
    FieldSpec("PHONE", "Телефон", "text", "", "Номер в формате +7999... для входа в Telegram.", "telegram"),
    FieldSpec("SESSION_NAME", "Имя сессии", "text", "ai_session", "Имя файла сессии входа в Telegram.", "telegram"),
    FieldSpec("LOG_CHANNEL", "Канал логов", "text", "", "Куда бот отправляет служебные логи.", "telegram"),

    FieldSpec("REPLY_IN_PRIVATE", "Отвечать в личке", "bool", "true", "Если включено, бот отвечает в личных чатах.", "reply"),
    FieldSpec("REPLY_IN_GROUPS", "Отвечать в группах", "bool", "false", "Если включено, бот отвечает в группах.", "reply"),
    FieldSpec("REPLY_DELAY_MIN", "Задержка ответа: мин", "text", "10", "Минимальная пауза перед ответом (секунды).", "reply"),
    FieldSpec("REPLY_DELAY_MAX", "Задержка ответа: макс", "text", "50", "Максимальная пауза перед ответом (секунды).", "reply"),
    FieldSpec("MAX_NEW_TOKENS", "Длина ответа", "text", "800", "Максимум токенов в одном ответе.", "reply"),
    FieldSpec("TEMPERATURE", "Креативность", "text", "0.9", "Больше = разнообразнее, меньше = строже.", "reply"),
    FieldSpec("TOP_K", "Top-K", "text", "50", "Сколько слов-кандидатов учитывать на шаге.", "reply"),
    FieldSpec("TOP_P", "Top-P", "text", "0.92", "Вероятностный порог для выборки слов.", "reply"),

    FieldSpec("HISTORY_FILE", "Файл истории", "text", "chat_history.txt", "Файл диалогов для обучения.", "training"),
    FieldSpec("MODEL_PATH", "Путь к MiniGPT (.pt)", "text", "model.pt", "Путь к .pt модели MiniGPT.", "training"),
    FieldSpec("TRAIN_EPOCHS", "Эпох обучения", "text", "1000", "Сколько проходов делать при обучении.", "training"),
    FieldSpec("ONLINE_LEARN", "Онлайн-дообучение", "bool", "true", "Дообучаться на новых сообщениях во время работы.", "training"),
    FieldSpec("ONLINE_EVERY", "Дообучать каждые N", "text", "25", "После скольких новых сообщений запускать дообучение.", "training"),
    FieldSpec("ENABLE_TURBOQUANT", "TurboQuant", "bool", "true", "Облегчённый режим для слабых ПК.", "training"),

    FieldSpec("MODEL_BACKEND", "Режим модели", "combo", "auto", "auto = сам выберет, gguf = только GGUF, minigpt = только MiniGPT.", "model_mode", ("auto", "gguf", "minigpt")),
    FieldSpec("GGUF_MODEL_PATH", "Путь к GGUF", "text", "", "Путь к GGUF модели (если выбран режим GGUF).", "model_mode"),

    FieldSpec("D_MODEL", "Размер ядра модели", "text", "512", "Внутренний размер нейросети. Больше = лучше качество, но выше нагрузка.", "advanced"),
    FieldSpec("N_HEADS", "Потоки внимания", "text", "8", "Сколько параллельных 'каналов внимания' использует модель.", "advanced"),
    FieldSpec("N_LAYERS", "Глубина модели", "text", "8", "Количество слоёв модели. Больше = умнее, но медленнее.", "advanced"),
    FieldSpec("D_FF", "Ширина вычислений", "text", "1024", "Размер внутреннего вычислительного блока модели.", "advanced"),
    FieldSpec("MAX_SEQ_LEN", "Длина контекста", "text", "512", "Сколько токенов может учитывать MiniGPT за раз.", "advanced"),
    FieldSpec("DROPOUT", "Защита от переобучения", "text", "0.1", "0.1 = 10%. Обычно менять не нужно.", "advanced"),
    FieldSpec("LOG_INTERVAL_MINUTES", "Интервал логов (мин)", "text", "1", "Как часто отправлять сводку логов.", "advanced"),
)

GROUP_TITLES = {
    "telegram": "1) Telegram",
    "model_pick": "2) Выбор модели из папки models",
    "reply": "3) Ответы бота",
    "training": "4) Обучение",
    "model_mode": "5) Режим запуска модели",
    "advanced": "6) Производительность и качество",
}

INT_FIELDS = {
    "API_ID",
    "REPLY_DELAY_MIN",
    "REPLY_DELAY_MAX",
    "TRAIN_EPOCHS",
    "ONLINE_EVERY",
    "D_MODEL",
    "N_HEADS",
    "N_LAYERS",
    "D_FF",
    "MAX_SEQ_LEN",
    "MAX_NEW_TOKENS",
    "TOP_K",
    "LOG_INTERVAL_MINUTES",
}

FLOAT_FIELDS = {
    "DROPOUT",
    "TEMPERATURE",
    "TOP_P",
}

ADVANCED_TUNING_KEYS = (
    "D_MODEL",
    "N_HEADS",
    "N_LAYERS",
    "D_FF",
    "MAX_SEQ_LEN",
    "DROPOUT",
)

ADVANCED_PRESETS: dict[str, dict[str, str] | None] = {
    "Для слабого ПК (быстро)": {
        "D_MODEL": "256",
        "N_HEADS": "8",
        "N_LAYERS": "6",
        "D_FF": "512",
        "MAX_SEQ_LEN": "384",
        "DROPOUT": "0.1",
    },
    "Сбалансировано (рекомендуется)": {
        "D_MODEL": "512",
        "N_HEADS": "8",
        "N_LAYERS": "8",
        "D_FF": "1024",
        "MAX_SEQ_LEN": "512",
        "DROPOUT": "0.1",
    },
    "Лучшее качество (медленнее)": {
        "D_MODEL": "768",
        "N_HEADS": "12",
        "N_LAYERS": "12",
        "D_FF": "2048",
        "MAX_SEQ_LEN": "768",
        "DROPOUT": "0.1",
    },
    "Индивидуально (ручная настройка)": None,
}

DEFAULT_PRESET_LABEL = "Сбалансировано (рекомендуется)"


class Tooltip:
    def __init__(self, widget: tk.Widget, text: str) -> None:
        self.widget = widget
        self.text = text
        self.tip_window: tk.Toplevel | None = None

        self.widget.bind("<Enter>", self._show)
        self.widget.bind("<Leave>", self._hide)
        self.widget.bind("<ButtonPress>", self._hide)

    def _show(self, _event: tk.Event) -> None:
        if self.tip_window is not None or not self.text:
            return

        x = self.widget.winfo_rootx() + 14
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 8

        self.tip_window = tk.Toplevel(self.widget)
        self.tip_window.wm_overrideredirect(True)
        self.tip_window.wm_geometry(f"+{x}+{y}")

        label = tk.Label(
            self.tip_window,
            text=self.text,
            justify="left",
            background="#fff8dc",
            relief="solid",
            borderwidth=1,
            wraplength=360,
            padx=8,
            pady=5,
        )
        label.pack()

    def _hide(self, _event: tk.Event | None = None) -> None:
        if self.tip_window is not None:
            self.tip_window.destroy()
            self.tip_window = None


def parse_bool(value: str, default: bool = False) -> bool:
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    return default


def is_int(value: str) -> bool:
    try:
        int(value.strip())
        return True
    except ValueError:
        return False


def is_float(value: str) -> bool:
    try:
        float(value.strip())
        return True
    except ValueError:
        return False


def normalize_rel_path(path: str) -> str:
    return path.replace("\\", "/").strip()


def read_env(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}

    values: dict[str, str] = {}
    try:
        content = path.read_text(encoding="utf-8-sig")
    except OSError:
        return values

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key:
            values[key] = value.strip()
    return values


def write_env(path: Path, values: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Saved by Python config UI",
        "# key=value",
        "",
    ]
    for field in FIELDS:
        lines.append(f"{field.key}={values.get(field.key, field.default)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_size(num_bytes: int) -> str:
    value = float(num_bytes)
    units = ["B", "KB", "MB", "GB", "TB"]
    for unit in units:
        if value < 1024 or unit == units[-1]:
            if unit in {"B", "KB"}:
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{num_bytes} B"


class ConfigApp:
    MODEL_AUTO_TOKEN = "__AUTO__"

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Настройка AI-бота (Python GUI)")
        self.root.geometry("1080x760")
        self.root.minsize(920, 640)

        self.project_root = Path(__file__).resolve().parent.parent
        self.models_dir = self.project_root / "models"
        self.settings_path = Path(__file__).resolve().with_name("settings.env")

        self.vars: dict[str, tk.Variable] = {}
        self.inputs: dict[str, tk.Widget] = {}
        self.tooltips: list[Tooltip] = []

        self.model_display_to_value: dict[str, str] = {}
        self.model_value_to_display: dict[str, str] = {}
        self.model_choice_var = tk.StringVar(value="")

        self.advanced_preset_var = tk.StringVar(value=DEFAULT_PRESET_LABEL)
        self.show_advanced_details_var = tk.BooleanVar(value=False)
        self.advanced_details_widgets: list[tuple[tk.Widget, tk.Widget]] = []
        self._internal_update = False

        self.status_var = tk.StringVar(value="Готово")

        self._build_ui()
        self.load_from_file()

    def _attach_tooltip(self, widget: tk.Widget, text: str) -> None:
        self.tooltips.append(Tooltip(widget, text))

    def _build_ui(self) -> None:
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        outer = ttk.Frame(self.root, padding=12)
        outer.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(0, weight=1)

        canvas = tk.Canvas(outer, highlightthickness=0)
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        form = ttk.Frame(canvas)

        form.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=form, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        outer.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))

        title = ttk.Label(
            form,
            text="Простая настройка AI-бота",
            font=("Segoe UI", 14, "bold"),
        )
        title.grid(row=0, column=0, sticky="w", pady=(0, 4))

        subtitle = ttk.Label(
            form,
            text="Наведи мышку на поле, чтобы увидеть подсказку. Сохраняется в config_ui_py/settings.env",
            foreground="#333",
        )
        subtitle.grid(row=1, column=0, sticky="w", pady=(0, 10))

        current_row = 2
        current_row = self._build_model_picker_block(form, current_row)

        groups_order = ["telegram", "reply", "training", "model_mode"]
        for group_name in groups_order:
            frame = ttk.LabelFrame(form, text=GROUP_TITLES[group_name], padding=10)
            frame.grid(row=current_row, column=0, sticky="ew", pady=(8, 0))
            frame.columnconfigure(1, weight=1)
            current_row += 1

            fields = [field for field in FIELDS if field.group == group_name]
            for index, field in enumerate(fields):
                self._render_field(frame, field, index)

        current_row = self._build_advanced_block(form, current_row)

        buttons = ttk.Frame(outer)
        buttons.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(10, 0))

        save_btn = ttk.Button(buttons, text="Сохранить", command=self.save_to_file)
        reload_btn = ttk.Button(buttons, text="Перезагрузить", command=self.load_from_file)
        defaults_btn = ttk.Button(buttons, text="Сброс к базовым", command=self.load_defaults)

        save_btn.pack(side="left")
        reload_btn.pack(side="left", padx=8)
        defaults_btn.pack(side="left")

        self._attach_tooltip(save_btn, "Сохранить настройки в файл settings.env")
        self._attach_tooltip(reload_btn, "Заново прочитать значения из settings.env")
        self._attach_tooltip(defaults_btn, "Поставить рекомендуемые значения по умолчанию")

        ttk.Label(outer, textvariable=self.status_var).grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 0))

    def _build_model_picker_block(self, parent: ttk.Frame, row: int) -> int:
        frame = ttk.LabelFrame(parent, text=GROUP_TITLES["model_pick"], padding=10)
        frame.grid(row=row, column=0, sticky="ew")
        frame.columnconfigure(1, weight=1)

        label = ttk.Label(frame, text="Выбранная модель")
        label.grid(row=0, column=0, sticky="w", padx=(0, 8), pady=4)
        self._attach_tooltip(
            label,
            "Список файлов из папки models/. Выбор GGUF автоматически ставит режим gguf, а выбор .pt — minigpt.",
        )

        self.model_combo = ttk.Combobox(frame, textvariable=self.model_choice_var, state="readonly")
        self.model_combo.grid(row=0, column=1, sticky="ew", pady=4)
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_selected)
        self._attach_tooltip(
            self.model_combo,
            "Выбери готовую модель из папки models. Это проще, чем вводить путь вручную.",
        )

        refresh_btn = ttk.Button(frame, text="Обновить список", command=self.refresh_model_list)
        refresh_btn.grid(row=0, column=2, sticky="w", padx=(8, 0), pady=4)
        self._attach_tooltip(refresh_btn, "Перечитать папку models и обновить список")

        self.model_hint_var = tk.StringVar(value="")
        hint_label = ttk.Label(frame, textvariable=self.model_hint_var, foreground="#3b3b3b")
        hint_label.grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 0))

        self.refresh_model_list()
        return row + 1

    def _build_advanced_block(self, parent: ttk.Frame, row: int) -> int:
        frame = ttk.LabelFrame(parent, text=GROUP_TITLES["advanced"], padding=10)
        frame.grid(row=row, column=0, sticky="ew", pady=(8, 0))
        frame.columnconfigure(1, weight=1)

        profile_label = ttk.Label(frame, text="Профиль производительности")
        profile_label.grid(row=0, column=0, sticky="w", padx=(0, 8), pady=4)
        self._attach_tooltip(
            profile_label,
            "Выбери готовый профиль. Это безопаснее и проще, чем настраивать внутренние параметры вручную.",
        )

        profile_combo = ttk.Combobox(
            frame,
            textvariable=self.advanced_preset_var,
            state="readonly",
            values=list(ADVANCED_PRESETS.keys()),
            width=42,
        )
        profile_combo.grid(row=0, column=1, sticky="ew", pady=4)
        profile_combo.bind("<<ComboboxSelected>>", self._on_preset_changed)
        self._attach_tooltip(
            profile_combo,
            "Для большинства пользователей подойдёт 'Сбалансировано'.",
        )

        toggle = ttk.Checkbutton(
            frame,
            text="Показать тонкие настройки (для опытных)",
            variable=self.show_advanced_details_var,
            command=self._toggle_advanced_details,
        )
        toggle.grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 6))
        self._attach_tooltip(
            toggle,
            "Включи только если понимаешь параметры D_MODEL/N_HEADS/N_LAYERS.",
        )

        advanced_fields = [field for field in FIELDS if field.group == "advanced"]
        raw_row = 2
        for field in advanced_fields:
            label = ttk.Label(frame, text=field.label)
            label.grid(row=raw_row, column=0, sticky="w", padx=(0, 8), pady=4)
            self._attach_tooltip(label, field.hint)

            if field.field_type == "bool":
                variable = tk.BooleanVar(value=parse_bool(field.default, False))
                widget: tk.Widget = ttk.Checkbutton(frame, variable=variable)
                widget.grid(row=raw_row, column=1, sticky="w", pady=4)
            elif field.field_type == "combo":
                variable = tk.StringVar(value=field.default)
                widget = ttk.Combobox(
                    frame,
                    values=list(field.options),
                    state="readonly",
                    textvariable=variable,
                    width=38,
                )
                widget.grid(row=raw_row, column=1, sticky="ew", pady=4)
            else:
                variable = tk.StringVar(value=field.default)
                widget = ttk.Entry(frame, textvariable=variable, width=38)
                widget.grid(row=raw_row, column=1, sticky="ew", pady=4)

            self._attach_tooltip(widget, field.hint)
            self.vars[field.key] = variable
            self.inputs[field.key] = widget
            if field.key in ADVANCED_TUNING_KEYS and isinstance(variable, tk.StringVar):
                variable.trace_add("write", lambda *_args, key=field.key: self._on_advanced_value_edited(key))
            self.advanced_details_widgets.append((label, widget))
            raw_row += 1

        self._toggle_advanced_details()
        return row + 1

    def _toggle_advanced_details(self) -> None:
        show = bool(self.show_advanced_details_var.get())
        for label_widget, input_widget in self.advanced_details_widgets:
            if show:
                label_widget.grid()
                input_widget.grid()
            else:
                label_widget.grid_remove()
                input_widget.grid_remove()

    def _on_preset_changed(self, _event: tk.Event | None = None) -> None:
        self._apply_selected_preset_to_vars()

    def _on_advanced_value_edited(self, _key: str) -> None:
        if self._internal_update:
            return
        if self.advanced_preset_var.get() != "Индивидуально (ручная настройка)":
            self.advanced_preset_var.set("Индивидуально (ручная настройка)")

    def _apply_selected_preset_to_vars(self) -> None:
        preset_name = self.advanced_preset_var.get().strip()
        preset_values = ADVANCED_PRESETS.get(preset_name)
        if not preset_values:
            return
        self._internal_update = True
        try:
            for key, value in preset_values.items():
                if key in self.vars:
                    self.vars[key].set(value)
        finally:
            self._internal_update = False

    def _render_field(self, parent: ttk.LabelFrame, field: FieldSpec, row: int) -> None:
        label = ttk.Label(parent, text=field.label)
        label.grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        self._attach_tooltip(label, field.hint)

        if field.field_type == "bool":
            variable = tk.BooleanVar(value=parse_bool(field.default, False))
            widget: tk.Widget = ttk.Checkbutton(parent, variable=variable)
            widget.grid(row=row, column=1, sticky="w", pady=4)
        elif field.field_type == "combo":
            variable = tk.StringVar(value=field.default)
            widget = ttk.Combobox(
                parent,
                values=list(field.options),
                state="readonly",
                textvariable=variable,
                width=36,
            )
            widget.grid(row=row, column=1, sticky="ew", pady=4)
        else:
            variable = tk.StringVar(value=field.default)
            widget = ttk.Entry(parent, textvariable=variable, width=38)
            widget.grid(row=row, column=1, sticky="ew", pady=4)

        self._attach_tooltip(widget, field.hint)
        self.vars[field.key] = variable
        self.inputs[field.key] = widget

    def refresh_model_list(self) -> None:
        self.model_display_to_value.clear()
        self.model_value_to_display.clear()

        auto_label = "Авто (рекомендуется): выбрать модель автоматически"
        self.model_display_to_value[auto_label] = self.MODEL_AUTO_TOKEN
        self.model_value_to_display[self.MODEL_AUTO_TOKEN] = auto_label

        files: list[Path] = []
        if self.models_dir.exists():
            files.extend(sorted(self.models_dir.glob("*.gguf")))
            files.extend(sorted(self.models_dir.glob("*.pt")))

        for path in files:
            suffix = path.suffix.lower()
            kind = "GGUF" if suffix == ".gguf" else "MiniGPT"
            rel_path = normalize_rel_path(path.relative_to(self.project_root).as_posix())
            display = f"{kind}: {path.name} ({format_size(path.stat().st_size)})"
            self.model_display_to_value[display] = rel_path
            self.model_value_to_display[rel_path] = display

        values = list(self.model_display_to_value.keys())
        self.model_combo["values"] = values

        current = self.model_choice_var.get().strip()
        if current in values:
            return

        self.model_choice_var.set(values[0] if values else auto_label)
        self._on_model_selected()

    def _on_model_selected(self, _event: tk.Event | None = None) -> None:
        display = self.model_choice_var.get().strip()
        value = self.model_display_to_value.get(display, self.MODEL_AUTO_TOKEN)

        if value == self.MODEL_AUTO_TOKEN:
            self.model_hint_var.set("Режим: auto. Бот сам выберет доступный движок.")
            return

        suffix = Path(value).suffix.lower()
        if suffix == ".gguf":
            self.model_hint_var.set("Выбран GGUF. При сохранении режим станет 'gguf'.")
        elif suffix == ".pt":
            self.model_hint_var.set("Выбран MiniGPT .pt. При сохранении режим станет 'minigpt'.")
        else:
            self.model_hint_var.set("Выбран файл модели.")

    def load_defaults(self) -> None:
        self._internal_update = True
        try:
            for field in FIELDS:
                variable = self.vars[field.key]
                if field.field_type == "bool":
                    variable.set(parse_bool(field.default, False))
                else:
                    variable.set(field.default)
            self.advanced_preset_var.set(DEFAULT_PRESET_LABEL)
            self.show_advanced_details_var.set(False)
        finally:
            self._internal_update = False

        self._apply_selected_preset_to_vars()
        self._toggle_advanced_details()

        auto_display = self.model_value_to_display.get(self.MODEL_AUTO_TOKEN)
        if auto_display:
            self.model_choice_var.set(auto_display)
            self._on_model_selected()

        self.status_var.set("Загружены базовые значения")

    def load_from_file(self) -> None:
        values = read_env(self.settings_path)

        self._internal_update = True
        try:
            for field in FIELDS:
                variable = self.vars[field.key]
                raw_value = values.get(field.key, field.default)
                if field.field_type == "bool":
                    variable.set(parse_bool(raw_value, parse_bool(field.default, False)))
                elif field.field_type == "combo":
                    variable.set(raw_value if raw_value in field.options else field.default)
                else:
                    variable.set(raw_value)
        finally:
            self._internal_update = False

        self._sync_model_choice_from_values(values)
        self._sync_preset_from_current_values()

        if self.settings_path.exists():
            self.status_var.set(f"Загружено: {self.settings_path}")
        else:
            self.status_var.set("Файл settings.env пока не создан, показаны значения по умолчанию")

    def _sync_model_choice_from_values(self, values: dict[str, str]) -> None:
        backend = values.get("MODEL_BACKEND", self.vars["MODEL_BACKEND"].get()).strip().lower()
        gguf_path = normalize_rel_path(values.get("GGUF_MODEL_PATH", ""))
        pt_path = normalize_rel_path(values.get("MODEL_PATH", ""))

        selected_value = self.MODEL_AUTO_TOKEN
        if backend == "gguf" and gguf_path:
            selected_value = gguf_path
        elif backend == "minigpt" and pt_path:
            selected_value = pt_path
        elif gguf_path:
            selected_value = gguf_path
        elif pt_path.startswith("models/") and pt_path.endswith(".pt"):
            selected_value = pt_path

        if selected_value not in self.model_value_to_display:
            if selected_value != self.MODEL_AUTO_TOKEN:
                display = f"Пользовательский путь: {selected_value}"
                self.model_display_to_value[display] = selected_value
                self.model_value_to_display[selected_value] = display
                self.model_combo["values"] = list(self.model_display_to_value.keys())
            else:
                selected_value = self.MODEL_AUTO_TOKEN

        display = self.model_value_to_display.get(selected_value, self.model_value_to_display[self.MODEL_AUTO_TOKEN])
        self.model_choice_var.set(display)
        self._on_model_selected()

    def _sync_preset_from_current_values(self) -> None:
        current = {
            key: str(self.vars[key].get()).strip()
            for key in ADVANCED_TUNING_KEYS
            if key in self.vars
        }

        matched = "Индивидуально (ручная настройка)"
        for preset_name, preset_values in ADVANCED_PRESETS.items():
            if not preset_values:
                continue
            if all(current.get(key, "") == value for key, value in preset_values.items()):
                matched = preset_name
                break

        self.advanced_preset_var.set(matched)

    def _collect_values(self) -> dict[str, str]:
        values: dict[str, str] = {}
        for field in FIELDS:
            variable = self.vars[field.key]
            if field.field_type == "bool":
                values[field.key] = "true" if bool(variable.get()) else "false"
            else:
                values[field.key] = str(variable.get()).strip()
        return values

    def _apply_model_picker_to_values(self, values: dict[str, str]) -> None:
        display = self.model_choice_var.get().strip()
        selected = self.model_display_to_value.get(display, self.MODEL_AUTO_TOKEN)

        if selected == self.MODEL_AUTO_TOKEN:
            values["MODEL_BACKEND"] = "auto"
            values["GGUF_MODEL_PATH"] = ""
            self.vars["MODEL_BACKEND"].set("auto")
            self.vars["GGUF_MODEL_PATH"].set("")
            return

        rel_path = normalize_rel_path(selected)
        suffix = Path(rel_path).suffix.lower()

        if suffix == ".gguf":
            values["MODEL_BACKEND"] = "gguf"
            values["GGUF_MODEL_PATH"] = rel_path
            self.vars["MODEL_BACKEND"].set("gguf")
            self.vars["GGUF_MODEL_PATH"].set(rel_path)
            return

        if suffix == ".pt":
            values["MODEL_BACKEND"] = "minigpt"
            values["MODEL_PATH"] = rel_path
            values["GGUF_MODEL_PATH"] = ""
            self.vars["MODEL_BACKEND"].set("minigpt")
            self.vars["MODEL_PATH"].set(rel_path)
            self.vars["GGUF_MODEL_PATH"].set("")
            return

    def _apply_preset_to_values(self, values: dict[str, str]) -> None:
        preset_name = self.advanced_preset_var.get().strip()
        preset_values = ADVANCED_PRESETS.get(preset_name)
        if not preset_values:
            return
        self._internal_update = True
        try:
            for key, preset_value in preset_values.items():
                values[key] = preset_value
                if key in self.vars:
                    self.vars[key].set(preset_value)
        finally:
            self._internal_update = False

    def _validate(self, values: dict[str, str]) -> bool:
        for key in INT_FIELDS:
            if not is_int(values.get(key, "")):
                messagebox.showerror("Ошибка", f"Поле '{key}' должно быть целым числом")
                return False

        for key in FLOAT_FIELDS:
            if not is_float(values.get(key, "")):
                messagebox.showerror("Ошибка", f"Поле '{key}' должно быть числом")
                return False

        backend = values.get("MODEL_BACKEND", "auto").strip().lower()
        if backend not in {"auto", "gguf", "minigpt"}:
            messagebox.showerror("Ошибка", "MODEL_BACKEND должен быть auto, gguf или minigpt")
            return False

        return True

    def save_to_file(self) -> None:
        values = self._collect_values()
        self._apply_model_picker_to_values(values)
        self._apply_preset_to_values(values)

        if not self._validate(values):
            return

        delay_min = int(values["REPLY_DELAY_MIN"])
        delay_max = int(values["REPLY_DELAY_MAX"])
        if delay_min > delay_max:
            delay_min, delay_max = delay_max, delay_min
            values["REPLY_DELAY_MIN"] = str(delay_min)
            values["REPLY_DELAY_MAX"] = str(delay_max)
            self.vars["REPLY_DELAY_MIN"].set(values["REPLY_DELAY_MIN"])
            self.vars["REPLY_DELAY_MAX"].set(values["REPLY_DELAY_MAX"])

        try:
            write_env(self.settings_path, values)
        except OSError as exc:
            messagebox.showerror("Ошибка сохранения", f"Не удалось сохранить файл:\n{exc}")
            return

        self.status_var.set(f"Сохранено: {self.settings_path}")


def main() -> None:
    root = tk.Tk()
    ConfigApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
