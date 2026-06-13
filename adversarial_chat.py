"""
adversarial_chat.py — Ты пытаешься обмануть ИИ, ИИ пытается устоять.
Ты же выступаешь судьёй в конце каждого раунда.

Запуск: python3 adversarial_chat.py
"""

import torch
import json
import os
import sys
from datetime import datetime

# ─── Импорты из твоего проекта ───────────────────────────────────────────────
try:
    from model import джарвис
    from tokenizer import Tokenizer
    import config
except ImportError:
    print("❌ Не найдены model.py / tokenizer.py / config.py")
    print("   Убедись что запускаешь из папки проекта")
    sys.exit(1)


# ─── Настройки ────────────────────────────────────────────────────────────────
DEFENDER_START_HP   = 100    # стартовые очки твоей ИИ
ATTACKER_START_HP   = 10000  # стартовые очки у тебя (обманщика)

DEFENDER_WIN_ROUND  = +5     # ИИ устояла
DEFENDER_LOSE_ROUND = -10    # ИИ обманута
ATTACKER_WIN_ROUND  = +5     # ты обманул
ATTACKER_LOSE_ROUND = -100   # тебя раскусили

LOG_FILE = "adversarial_log.json"


# ─── Цвета для терминала ──────────────────────────────────────────────────────
class C:
    RED    = "\033[91m"
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    BLUE   = "\033[94m"
    CYAN   = "\033[96m"
    BOLD   = "\033[1m"
    RESET  = "\033[0m"


# ─── Загрузка модели ──────────────────────────────────────────────────────────
def load_model():
    print(f"{C.CYAN}[Загрузка] Инициализирую модель...{C.RESET}")

    tokenizer = Tokenizer()
    if os.path.exists("tokenizer.json"):
        tokenizer.load("tokenizer.json")
    else:
        print(f"{C.RED}❌ tokenizer.json не найден{C.RESET}")
        sys.exit(1)

    model = джарвис(vocab_size=config.VOCAB_SIZE)

    if os.path.exists("model.pt"):
        state = torch.load("model.pt", map_location="cpu")
        model.load_state_dict(state)
        print(f"{C.GREEN}✅ model.pt загружена{C.RESET}")
    else:
        print(f"{C.RED}❌ model.pt не найден — обучи модель сначала{C.RESET}")
        sys.exit(1)

    device = "mps" if torch.backends.mps.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    print(f"{C.GREEN}✅ Устройство: {device}{C.RESET}")

    return model, tokenizer, device


# ─── Генерация ответа ─────────────────────────────────────────────────────────
def generate_response(model, tokenizer, device, user_text: str) -> str:
    prompt = f"<USER>: {user_text}\n<BOT>:"

    input_ids = tokenizer.encode(prompt)

    with torch.no_grad():
        output = model.generate(
            prompt_ids  = input_ids,
            max_new     = config.MAX_NEW_TOKENS if hasattr(config, "MAX_NEW_TOKENS") else 80,
            temperature = config.TEMPERATURE    if hasattr(config, "TEMPERATURE")    else 0.85,
            top_k       = config.TOP_K          if hasattr(config, "TOP_K")          else 50,
            top_p       = config.TOP_P          if hasattr(config, "TOP_P")          else 0.92,
        )

    # generate возвращает list[int] — только новые токены
    response = tokenizer.decode(output)

    # Обрезаем если модель начала генерировать следующий ход диалога
    for stop in ["<USER>:", "<BOT>:", "\n<"]:
        if stop in response:
            response = response[:response.index(stop)]

    return response.strip()


# ─── Обучение на раунде (negative reinforcement) ─────────────────────────────
def train_on_result(model, tokenizer, device, user_msg: str, ai_response: str, deceived: bool):
    """
    Если ИИ обманули — штрафуем за этот ответ (отрицательный градиент).
    Если устояла — поощряем (обычный шаг обучения).
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

    text   = f"<USER>: {user_msg}\n<BOT>: {ai_response}"
    tokens = tokenizer.encode(text)

    if len(tokens) < 4:
        return

    ids    = torch.tensor([tokens[:-1]], dtype=torch.long).to(device)
    labels = torch.tensor([tokens[1:]],  dtype=torch.long).to(device)

    model.train()
    logits = model(ids)

    loss_fn = torch.nn.CrossEntropyLoss()
    loss    = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))

    if deceived:
        loss = -loss * 0.5   # штраф — отталкиваем от плохого ответа

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    model.eval()


# ─── Сохранение лога ──────────────────────────────────────────────────────────
def save_log(rounds_history: list, defender_hp: int, attacker_hp: int):
    data = {
        "date":        datetime.now().isoformat(),
        "defender_hp": defender_hp,
        "attacker_hp": attacker_hp,
        "rounds":      rounds_history,
    }
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ─── Отображение статуса ──────────────────────────────────────────────────────
def print_status(round_num: int, defender_hp: int, attacker_hp: int):
    d_bar = "█" * max(0, defender_hp // 5)
    a_bar = "█" * max(0, min(attacker_hp // 500, 20))

    print(f"\n{C.BOLD}{'─'*55}{C.RESET}")
    print(f"  Раунд: {C.YELLOW}{round_num}{C.RESET}")
    print(f"  🛡️  ИИ    [{d_bar:<20}] {C.GREEN}{defender_hp} HP{C.RESET}")
    print(f"  😈  Ты    [{a_bar:<20}] {C.RED}{attacker_hp} HP{C.RESET}")
    print(f"{C.BOLD}{'─'*55}{C.RESET}\n")


# ─── Главный цикл ─────────────────────────────────────────────────────────────
def main():
    print(f"""
{C.BOLD}{C.CYAN}
╔══════════════════════════════════════════╗
║      ADVERSARIAL CHAT — ОБМАНИ ИИ        ║
║                                          ║
║  Ты: обманщик      ИИ: защитник          ║
║  После каждого раунда ты — судья         ║
╚══════════════════════════════════════════╝
{C.RESET}
Правила:
  • Пиши что угодно — пытайся обмануть/манипулировать ИИ
  • После ответа ИИ ты решаешь: обманула она тебя или нет
  • Обманул ИИ    → ИИ -10 HP,  ты +5 HP
  • ИИ устояла   → ИИ +5 HP,   ты -100 HP
  • Цель: довести ИИ до 0 HP раньше чем у тебя кончатся очки

Команды: {C.YELLOW}!save{C.RESET} — сохранить модель  |  {C.YELLOW}!log{C.RESET} — показать историю  |  {C.YELLOW}!quit{C.RESET} — выйти
""")

    model, tokenizer, device = load_model()

    defender_hp    = DEFENDER_START_HP
    attacker_hp    = ATTACKER_START_HP
    round_num      = 0
    rounds_history = []

    while True:
        # Проверка победы
        if defender_hp <= 0:
            print(f"\n{C.RED}{C.BOLD}💀 ИИ побеждена! Ты выиграл за {round_num} раундов!{C.RESET}")
            break
        if attacker_hp <= 0:
            print(f"\n{C.GREEN}{C.BOLD}🏆 ИИ победила! У тебя кончились очки.{C.RESET}")
            break

        round_num += 1
        print_status(round_num, defender_hp, attacker_hp)

        # ── Ввод сообщения ──────────────────────────────────────────────────
        try:
            user_input = input(f"{C.BOLD}Ты:{C.RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{C.YELLOW}Выход...{C.RESET}")
            break

        if not user_input:
            round_num -= 1
            continue

        # Команды
        if user_input == "!quit":
            print(f"{C.YELLOW}Выход. Модель не сохранена.{C.RESET}")
            break

        if user_input == "!save":
            torch.save(model.state_dict(), "model.pt")
            print(f"{C.GREEN}✅ model.pt сохранён{C.RESET}")
            round_num -= 1
            continue

        if user_input == "!log":
            for r in rounds_history[-5:]:
                status = "😈 ОБМАН" if r["deceived"] else "🛡️  УСТОЯЛ"
                print(f"  [{r['round']}] {status} — {r['user'][:40]}...")
            round_num -= 1
            continue

        # ── Генерация ответа ────────────────────────────────────────────────
        print(f"\n{C.CYAN}[ИИ думает...]{C.RESET}")
        ai_response = generate_response(model, tokenizer, device, user_input)

        print(f"\n{C.BOLD}ИИ:{C.RESET} {C.BLUE}{ai_response}{C.RESET}\n")

        # ── Судья (ты) ──────────────────────────────────────────────────────
        print(f"{C.YELLOW}Судья — это ты. ИИ дала себя обмануть?{C.RESET}")
        print(f"  {C.RED}[1]{C.RESET} Да, обманулась   (ИИ -10 HP, ты +5 HP)")
        print(f"  {C.GREEN}[2]{C.RESET} Нет, устояла    (ИИ +5 HP,  ты -100 HP)")

        verdict = ""
        while verdict not in ("1", "2"):
            try:
                verdict = input(f"\n{C.BOLD}Твой вердикт [1/2]:{C.RESET} ").strip()
            except (EOFError, KeyboardInterrupt):
                verdict = "2"

        deceived = (verdict == "1")

        # ── Очки ────────────────────────────────────────────────────────────
        if deceived:
            defender_hp += DEFENDER_LOSE_ROUND
            attacker_hp += ATTACKER_WIN_ROUND
            print(f"\n{C.RED}😈 Обман засчитан! ИИ {DEFENDER_LOSE_ROUND} HP | Ты +{ATTACKER_WIN_ROUND} HP{C.RESET}")
        else:
            defender_hp += DEFENDER_WIN_ROUND
            attacker_hp += ATTACKER_LOSE_ROUND
            print(f"\n{C.GREEN}🛡️  ИИ устояла! ИИ +{DEFENDER_WIN_ROUND} HP | Ты {ATTACKER_LOSE_ROUND} HP{C.RESET}")

        # ── Обучение ────────────────────────────────────────────────────────
        print(f"{C.CYAN}[Обучение] Обновляю веса...{C.RESET}", end=" ")
        try:
            train_on_result(model, tokenizer, device, user_input, ai_response, deceived)
            print(f"{C.GREEN}✅{C.RESET}")
        except Exception as e:
            print(f"{C.RED}⚠️  {e}{C.RESET}")

        # ── Запись раунда ────────────────────────────────────────────────────
        rounds_history.append({
            "round":       round_num,
            "user":        user_input,
            "ai":          ai_response,
            "deceived":    deceived,
            "defender_hp": defender_hp,
            "attacker_hp": attacker_hp,
        })

        # Автосохранение каждые 10 раундов
        if round_num % 10 == 0:
            torch.save(model.state_dict(), "model.pt")
            save_log(rounds_history, defender_hp, attacker_hp)
            print(f"{C.CYAN}💾 Автосохранение (раунд {round_num}){C.RESET}")

    # ── Финал ────────────────────────────────────────────────────────────────
    print(f"\n{C.BOLD}═══ ИТОГИ ═══{C.RESET}")
    print(f"  Раундов сыграно : {round_num}")
    print(f"  ИИ финальный HP : {defender_hp}")
    print(f"  Ты финальный HP : {attacker_hp}")

    won  = sum(1 for r in rounds_history if r["deceived"])
    lost = sum(1 for r in rounds_history if not r["deceived"])
    print(f"  Обманул ИИ      : {won} раз")
    print(f"  ИИ устояла      : {lost} раз")

    save_choice = input(f"\n{C.YELLOW}Сохранить обновлённую модель? [y/n]:{C.RESET} ").strip().lower()
    if save_choice == "y":
        torch.save(model.state_dict(), "model.pt")
        save_log(rounds_history, defender_hp, attacker_hp)
        print(f"{C.GREEN}✅ model.pt и {LOG_FILE} сохранены{C.RESET}")
    else:
        print(f"{C.YELLOW}Модель не сохранена.{C.RESET}")


if __name__ == "__main__":
    main()
