# Minecraft env probe (2026-12-22)

Verdict: петля «скрин → действие → reward» на этой машине **собираема сейчас** на
установленном instance «26.3 Quilt»: запуск из CLI без GUI-входа работает, grim даёт
реальные кадры (54 ms region), wclick (zwlr_virtual_pointer) + xdotool (XTEST) дают
мышь/клавиатуру. MineRL/Malmo не нужны. Миры пользователя не изменялись.

## 1. Instance «26.3 Quilt» (PrismLauncher 12.0.0)

- Файлы: `~/.local/share/PrismLauncher/instances/26.3 Quilt/` (config + minecraft/)
- MC **26.3**, Quilt Loader 0.31.0-beta.6, LWJGL 3.4.3, Java runtime epsilon 25.0.5.1
  (бандленный `.../java/java-runtime-epsilon/bin/java`).
- Моды: FerriteCore 9.0.0, Lithium 0.26.4+mc26.3; sodium/iris лежат `.disabled`.
- Аккаунт: Offline «sehaxe» (`accounts.json`, active). GUI-вход не нужен.
- Окно: options.txt `fullscreen:false`, instance.cfg 854x480, guiScale:2,
  renderDistance:32, pauseOnLostFocus:true. niri тайлит его (у меня 1256x1374).
- CLI (`prismlauncher --help`): `-l/--launch <instance>`, `-o/--offline <name>`,
  `-w/--world <world>` (заход сразу в мир), `-s/--server`, `--show-window`.
- Проверено:
  `XDG_RUNTIME_DIR=/run/user/1000 WAYLAND_DISPLAY=wayland-1 DISPLAY=:1 prismlauncher -l "26.3 Quilt" --offline sehaxe`
  → `pgrep -af java` показывает `.../java-runtime-epsilon/bin/java ...`; окно
  `Minecraft* 26.3` (niri app-id `com.mojang.minecraft`, X11 window 0x800041,
  WM_CLASS `java/com.mojang.minecraft`).
- Лог: `minecraft/logs/latest.log`: `Loading Minecraft 26.3 with Quilt Loader
  0.31.0-beta.6`, `Using graphics backend OpenGL, using drivers: 3.3.0 NVIDIA 620.85.02`,
  `SDL [VIDEO]: ... falling back to XWayland` (у niri нет fifo-v1). Старт до меню
  ~8-10 s (16:09:21 main → 16:09:28 GL → 16:09:30 sound).
- Пример жёсткого выхода: kill java PID, затем prismlauncher PID; окно закрылось,
  фокус вернулся. Запуск меняет только logs/latest.log.

## 2. Скрины и ввод (всё проверено на живом окне)

Окружение инструментов: `XDG_RUNTIME_DIR=/run/user/1000 WAYLAND_DISPLAY=wayland-1
DISPLAY=:1 NIRI_SOCKET=/run/user/1000/niri.wayland-1.3707.sock` (в shell по умолчанию
пусто!). Выводы: DP-1 2560x1440 @ (0,0), HDMI-A-1 1920x1080 @ (2560,520).

- Скрин: `grim <file>` (full 4480x1600 ~300 ms), `grim -g "1288,33 1256x1374" <file>`
  (окно MC, ~54 ms). Формат `-g` = `"X,Y WxH"`, координаты глобальные логические.
  Подтверждено: main menu («Singleplayer/Multiplayer/Realms/Options/Quit Game»),
  затем экран «Select World» (`New World` 25M, `New World (1)` 121M, Survival,
  Version 26.3). Реальные кадры лежат в `/tmp/opencode/mc-crop.png`, `s1.png`.
- Список окон/геометрия: `niri msg windows` / `niri msg -j windows` (даёт tile_size,
  workspace, focused; абсолютную позицию тайла считать из раскладки), либо
  `xwininfo -root -tree` (Xwayland-окна). `xdotool search --class com.mojang.minecraft`
  находит X11-окна (по `--name Minecraft` у меня пусто).
- Мышь: `webcam-lab/wclick.py` (raw Wayland `zwlr_virtual_pointer_manager_v1`,
  move(x,y) абсолютные глобальные координаты + button). Проверено: focus MC,
  wclick move(1916,507) + button(True/False) → открылся «Select World».
- Клавиатура: `xdotool key Escape` (XTEST через XWayland) → вернулись в main menu.
  `xdotool type "hello-xtest"` + Return проверен на X11 zenity (первый символ иногда
  теряется, нужна пауза после фокуса). `xdotool keydown/keyup` для WASD есть в
  `webcam-lab/actions.py`, но в мире не проверялся.
- Чего НЕ делать: xdotool mousemove/click для MC: rootless Xwayland кладёт все окна
  в (0,0), координаты X11 не совпадают с глобальными, плюс в niri включён
  `focus-follows-mouse` (`~/.config/niri/cfg/input.kdl:25`): сдвиг курсора на
  Alacritty уводит фокус и раскладка уезжает. Держите указатель в окне MC.
- `wtype` работает для Wayland-native (проверено на scratch Alacritty: `hello-wtype`),
  но MC (Xwayland) клавишу не получил. `ydotool`: нет `/dev/uinput`, daemon dead.
  evdev: `/dev/input/event*` root:input 660, пользователь не в group input.

## 3. Миры, reset, reward

- `saves/New World` 25M: Survival, `allowCommands=0` (чины выкл; из level.dat).
  `saves/New World (1)` 121M: Survival, `allowCommands=1` (чины вкл).
  Оба Version 26.3; `players/<uuid>/stats|advancements` существуют.
- Заход в мир: `prismlauncher -l "26.3 Quilt" --offline sehaxe -w "<world>"`.
  В миры не заходил (read-only). Для экспериментов скопировать сейв в новый мир
  (25M) или копию instance, оригиналы не трогать. `options.txt`
  pauseOnLostFocus:true: при потере фокуса MC встаёт на паузу, держать фокус.
- Reset: (a) полный: сохранить шаблон сейва, вернуть `cp -a`, перезапуск CLI
  (~10-15 s); (b) in-game через чат: T → `xdotool type "/tp @s x y z"` → Return,
  плюс `/clear`, `/give`, `/setblock`, `/fill`, `/gamerule`, `/kill` (нужны чины;
  команды видны в latest.log, как и `command_history.txt`). Скриптовые reward:
  парсить `latest.log` (`System chat:`, advancements), `stats/*.json`,
  `advancements/*.json`; vision-reward по скрину. Сценарные задачи задавать
  datapack/командными блоками или просто командами перед эпизодом.

## 4. Альтернативы (не ставил, оценка по метаданным)

- **MineRL 0.4.4** (PyPI sdist 70 MB): нужен Java 8 (в системе только 17/21/25/27,
  Java 8 нет) + MC 1.11.2 assets/ядра (~0.5-1 GB на круг), старый gym, Python
  3.12/3.14 не гарантирован (requires_python пуст). 20-40 мин возни, риск
  несовместимости; для скринов избыточен.
- **Mineflayer 4.39.1** (npm, unpacked 1.3 MB + ~20 prismarine-зависимостей):
  headless JSON-состояние, **без пикселей**; нужен сервер (свой jar ~30-50 MB,
  Java 17 есть; поддержка протокола 26.3 неизвестна, можно взять старый сервер).
  ~50-100 MB, 10-20 мин. Полезен как oracle состояния/reward или baseline-бот,
  не как screenshot-агент.
- **Malmo**: заброшен, MC 1.11.2, Java 8, старый Python; ставить нецелесообразно.
- Xvfb есть (`/usr/bin/Xvfb`), теоретически headless-рендер с llvmpipe; не проверял,
  niri-сессия уже даёт окно и GPU OpenGL.

## 5. План

1. Сделать копию сейва с `allowCommands=1` (например из `New World (1)` или
   отредактировать копию `New World`), запустить `-w копия`, закрепить раскладку:
   `niri msg action fullscreen-window` для MC или отдельный workspace, снять окно
   `grim -o DP-1` (2560x1440) либо `grim -g` с известной геометрией. Проверить в
   мире: WASD keydown/keyup (xdotool), мышь-обзор (wclick или XTEST relative),
   чат-команды, pauseOnLostFocus=0 в копии options.txt.
2. Написать harness эпизода: reset (копия сейва + relaunch или /tp+/clear),
   observation (grim region, ~54 ms), action (wclick/xdotool), reward (latest.log +
   stats/advancements + опционально VLM/скрин). Логировать action/obs.
3. Первая задача-эпизод: «найди и сломай дерево» / «дойди до координат» на
   скопированном мире; затем собрать 50-100 эпизодов и обучить/оценить политику
   скрин→действие. Ограничения: 3.4 GB свободно на /home, окно должно быть
   в фокусе (focus-follows-mouse), не трогать оригинальные миры/конфиги.
