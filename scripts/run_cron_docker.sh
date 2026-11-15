#!/usr/bin/env bash
# ==============================================================================
# سكربت تشغيل الـ Cron Job داخل بيئة Docker لمزامنة بيانات نقابة المهندسين
# ==============================================================================
# يقوم بتشغيل كود المزامنة والتحديث داخل حاوية Docker الرسمية (jea-rag-service)
# مع قراءة كامل الإعدادات من ملف .env تلقائياً
#
# الاستخدام:
#   ./scripts/run_cron_docker.sh           (تحديث المكاتب الهندسية فقط)
#   ./scripts/run_cron_docker.sh --all     (تحديث المكاتب والشبكة الطبية)
#   ./scripts/run_cron_docker.sh --medical (تحديث الشبكة الطبية فقط)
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
fi

# اسم الحاوية من docker-compose.yml أو المتغير البيئي
CONTAINER_NAME="${RAG_CONTAINER_NAME:-jea-rag-service}"
DOCKER_SERVICE_NAME="rag-service"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting JEA Cron Sync via Docker..."

# فحص ما إذا كانت الحاوية تعمل حالياً
if docker ps --format '{{.Names}}' | grep -Eq "^${CONTAINER_NAME}$"; then
    echo "[INFO] Container '${CONTAINER_NAME}' is running. Executing sync via 'docker exec' with root permissions..."
    docker exec -u 0 -t "$CONTAINER_NAME" python cron_sync_offices.py "$@"
else
    echo "[WARN] Container '${CONTAINER_NAME}' is not running. Starting one-off task via 'docker compose run' with root permissions..."
    docker compose run --rm -u 0 "$DOCKER_SERVICE_NAME" python cron_sync_offices.py "$@"
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Docker Cron Sync completed successfully."
