#!/usr/bin/env bash
# Установка боевых контуров на чистый Debian 12/13 или Ubuntu 22.04+.
# Запускать от root:  bash deploy/install.sh
#
# Скрипт идемпотентный: повторный запуск обновляет юниты и зависимости,
# ничего не ломая. Токен НЕ создаётся и НЕ копируется - его вписывают руками
# на сервере, см. deploy/README.md.
set -euo pipefail

APP_DIR=/opt/cocoa-algo
APP_USER=cocoa
PY=python3

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

[[ $EUID -eq 0 ]] || { echo "Запускать от root: sudo bash deploy/install.sh"; exit 1; }

say "Часовой пояс"
# Весь код считает время наивным и подразумевает Москву: в нём 43 места
# с datetime.now() без пояса. VPS по умолчанию в UTC - всё уехало бы на три
# часа, вход в 11:00 случился бы в 14:00 МСК. Это не косметика.
timedatectl set-timezone Europe/Moscow
timedatectl | sed -n '1,3p'

say "Системные пакеты"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3-venv python3-pip git ca-certificates

# Коду нужен Python 3.10+: синтаксис "X | None" в аннотациях появился там.
# Debian 12 даёт 3.11, Debian 13 - 3.13, Ubuntu 22.04 - 3.10. Все подходят,
# но проверить дешевле, чем ловить SyntaxError в 11:00.
PYVER=$($PY -c 'import sys; print("%d.%d" % sys.version_info[:2])')
$PY -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'     || { echo "Нужен Python 3.10+, найден $PYVER"; exit 1; }
echo "Python $PYVER — подходит"

say "Пользователь $APP_USER"
if ! id -u "$APP_USER" >/dev/null 2>&1; then
    useradd --system --create-home --home-dir "/home/$APP_USER" \
            --shell /usr/sbin/nologin "$APP_USER"
    echo "создан"
else
    echo "уже есть"
fi

say "Каталог $APP_DIR"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$SRC" != "$APP_DIR" ]]; then
    mkdir -p "$APP_DIR"
    # Исследовательские кэши не переносим: они весят десятки мегабайт и
    # боевым контурам не нужны.
    # .env исключён намеренно: токен не должен путешествовать внутри архива
    # и оказываться в /tmp с правами на чтение всем. Его вписывают на месте.
    tar -C "$SRC" --exclude=.git --exclude='data/cache' --exclude='data/raw' \
        --exclude='data/processed' --exclude='.venv' --exclude='.env' \
        -cf - . | tar -C "$APP_DIR" -xf -
fi
mkdir -p "$APP_DIR/data"
chown -R "$APP_USER:$APP_USER" "$APP_DIR"
chmod 750 "$APP_DIR"

say "Виртуальное окружение и зависимости"
if [[ ! -x "$APP_DIR/.venv/bin/python" ]]; then
    $PY -m venv "$APP_DIR/.venv"
fi
"$APP_DIR/.venv/bin/pip" install --quiet --upgrade pip
"$APP_DIR/.venv/bin/pip" install --quiet -r "$APP_DIR/requirements.txt"
chown -R "$APP_USER:$APP_USER" "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/python" -c "import pandas, numpy, requests, pyarrow, dotenv; print('зависимости на месте')"

say "Юниты systemd"
install -m 644 "$APP_DIR/deploy/systemd/"*.service /etc/systemd/system/
install -m 644 "$APP_DIR/deploy/systemd/"*.timer   /etc/systemd/system/
systemctl daemon-reload
# ЗАСАДЫ (5 вариантов и их восстановитель) намеренно НЕ включаются с 20.09.2026:
# бэктест и живая тень сошлись на минусе от -0.036% до -0.180% на сделку.
# Юниты остались в deploy/systemd - чтобы вернуть, включить таймер вручную.
for t in cocoa-dawn-converge-enter cocoa-dawn-converge-watch cocoa-dawn-converge-exit cocoa-dawn-converge-paper cocoa-dawn-early-ice-enter cocoa-dawn-early-ice-exit cocoa-dawn-early-ice-paper cocoa-dawn-early-warmup cocoa-dawn-early-enter cocoa-dawn-early-exit cocoa-dawn-early-paper cocoa-dawn-iceexit-enter cocoa-dawn-iceexit-exit cocoa-dawn-iceexit-paper cocoa-dawn-hybrid-enter cocoa-dawn-hybrid-exit cocoa-dawn-hybrid-paper cocoa-dawn-warmup cocoa-dawn-enter cocoa-dawn-exit cocoa-dawn-paper cocoa-dawn-eve-warmup cocoa-dawn-eve-enter cocoa-dawn-eve-exit cocoa-dawn-eve-paper cocoa-dusk cocoa-dusk-backfill cocoa-dusk-morning cocoa-dusk-morning-backfill cocoa-noon cocoa-noon-backfill; do
    systemctl enable --now "$t.timer" >/dev/null
done
systemctl enable --now cocoa-backup.timer >/dev/null
systemctl list-timers 'cocoa-*' --no-pager || true

say "Готово"
cat <<'NOTE'
Осталось сделать руками:

  1. Токен. Создать /opt/cocoa-algo/.env и вписать туда одну строку:
         FINAM_ACCESS_TOKEN=...
     затем закрыть права:
         chown cocoa:cocoa /opt/cocoa-algo/.env && chmod 600 /opt/cocoa-algo/.env
     Токен НЕ передавать через чат и НЕ класть в git.

  2. Перенести журналы форвард-теста с ноутбука (иначе счёт начнётся заново):
         data/dawn_journal.csv  data/dawn_paper_journal.csv
         data/dawn_state.json   data/forward_test_start.txt
         data/drift_cocoa.parquet  data/drift_coffee.parquet
         data/contracts_cache.json

  3. Проверить связь:
         sudo -u cocoa /opt/cocoa-algo/.venv/bin/python \
              /opt/cocoa-algo/scripts/ambush_live.py selftest

ЗАСАДА поднимается в теневом режиме: заявки не отправляются. Живой режим
требует AMBUSH_ARMED=yes, которого в юнитах нет намеренно.
NOTE
