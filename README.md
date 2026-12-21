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

# Poker: Final Release
After getting feedback from folks who actually know how to play poker (unlike myself), I updated both the training script and the main game file. Can't say I'm 100% happy with how it turned out, but I'm calling it done.
If you downloaded the repo and gave it a spin on your machine — thanks for playing!!!


# Покер — финальная версия
После общения с людьми, умеющими (в отличие от меня) играть в покер, я внес некоторые правки в файл тренировок и, соответственно, в файл самой игры. Не могу сказать, что полностью доволен результатом, но это финальный итог.
Если вы скачали и запустили проект на своем устройстве — спасибо за игру!!!

