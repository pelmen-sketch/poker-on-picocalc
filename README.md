# Poker AI for PicoCalc

A classic Poker game featuring an artificial intelligence opponent, developed specifically for the **PicoCalc** handheld. In this implementation, the AI decision-making logic is powered by a lightweight built-in neural network.

## Features
* **Neural Network AI:** Betting, calling, and folding decisions are handled by a neural network optimized for microcontroller constraints.
* **High Performance:** Utilizes the `OPTION COMPILE` directive for maximum execution speed and smooth UI rendering on the PicoCalc screen.
* **Shell Integration:** Seamless exit from the game directly back into a custom file manager/shell.

## System Requirements & Compatibility
* **Hardware:** ClockworkPi PicoCalc
* **Microcontroller:** Raspberry Pi RP2350 (Pico 2)
* **Firmware:** PicoMite 7.0 (MMBasic)

> **Important Compatibility Note:** This project was developed and tested exclusively on the **RP2350** microcontroller. I do not own an **RP2040** board, so compatibility and proper execution with `OPTION COMPILE` on the older chip cannot be guaranteed.

## Controls & Exit Configuration
* **Gameplay:** Follow the on-screen prompts using the PicoCalc keyboard.
* **Exit Game:** Press the **`ESC`** key.

> **Custom Shell Configuration:** 
> By default, pressing `ESC` exits the game and launches my custom shell (`explorer`). If you use a different launcher or want to exit directly to the MMBasic prompt, open the source code, locate the `ESC` key exit handler block, and replace the `explorer` execution command with your own shell's filename (or simply use `END`).

# Poker (Version 2 — Updated)

This update reworks the bot's playing style, which required adjustments to both the core game logic and the trainer module. The bot didn't necessarily become stronger—it became different, offering a fresh gameplay experience. Additionally, a critical bug found in the `.bas` file of the first version has been fixed.

Both versions are kept in this repository so you can try and compare them.



# Poker AI для PicoCalc

Классический покер с искусственным интеллектом, разработанный специально для портативного компьютера **PicoCalc**. В этой версии логика принятия решений компьютерным оппонентом реализована на базе небольшой встроенной нейросети.

## Особенности
* **Нейросетевой ИИ:** Решения о ставках, коллах и сбросе карт принимает нейросеть, адаптированная под ограниченные ресурсы микроконтроллера.
* **Высокая производительность:** Используется директива `OPTION COMPILE` для максимального быстродействия и плавной отрисовки интерфейса на дисплее PicoCalc.
* **Системная интеграция:** Удобный выход из игры напрямую в кастомную оболочку.

## Системные требования и совместимость
* **Устройство:** ClockworkPi PicoCalc
* **Микроконтроллер:** Raspberry Pi RP2350 (Pico 2)
* **Прошивка:** PicoMite 7.0 (MMBasic)

> **Важное примечание по совместимости:** Проект разрабатывался и тестировался исключительно на базе микроконтроллера **RP2350**. У меня нет версии платы на **RP2040**, поэтому работоспособность игры и корректная работа `OPTION COMPILE` на старом чипе не гарантируются.

## Управление и настройка выхода
* **Игровой процесс:** Следуйте подсказкам на экране (используйте клавиатуру PicoCalc для выбора действий).
* **Выход из игры:** Нажмите клавишу **`ESC`**.

> **Настройка для вашей оболочки:** 
> По умолчанию нажатие `ESC` возвращает пользователя в мою программу-оболочку `explorer`. Если вы запускаете игру из стандартного меню или используете свой лаунчер, откройте код программы, найдите блок обработки выхода (по клавише `ESC`) и замените строку запуска `explorer` на путь к вашей оболочке (или просто на команду `END` для выхода в консоль MMBasic).

# Покер (Версия 2 — доработанная)

В этом обновлении переработан стиль игры бота, что потребовало внести изменения в логику самой игры и модуль тренера. Бот не стал сильнее — он стал играть иначе, предлагая новый опыт. Также в ходе работы была исправлена одна серьёзная ошибка в `.bas`-файле первой версии.

В репозитории сохранены оба варианта игры, чтобы можно было сравнить поведение ботов.
