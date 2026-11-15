#!/usr/bin/env bash
# ==============================================================================
# سكربت تشغيل الـ Cron Job لمزامنة بيانات نقابة المهندسين (Host / Local Script)
# ==============================================================================
# يقوم بتحميل المتغيرات من .env وتشغيل سكربت البايثون تلقائياً
# الاستخدام:
#   ./scripts/run_cron_sync.sh           (تحديث المكاتب الهندسية فقط)
#   ./scripts/run_cron_sync.sh --all     (تحديث المكاتب الهندسية والشبكة الطبية)
#   ./scripts/run_cron_sync.sh --medical (تحديث الشبكة الطبية فقط)
# ==============================================================================

set -e

# تحديد المسار الجذري للمشروع
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"

# تحميل متغيرات البيئة من ملف .env إن وجد
if [ -f "$SCRIPT_DIR/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/.env"
    set +a
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Loaded configuration from $SCRIPT_DIR/.env"
fi

# تجهيز مجلد السجلات
mkdir -p "$SCRIPT_DIR/data/logs"

# تحديد مفسر بايثون (البيئة الافتراضية venv أولاً ثم النظام)
if [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
elif [ -x "$SCRIPT_DIR/.venv/bin/python3" ]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    echo "[ERROR] Python interpreter not found!" >&2
    exit 1
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting JEA Sync Cron using $PYTHON_BIN..."
exec "$PYTHON_BIN" "$SCRIPT_DIR/cron_sync_offices.py" "$@"
