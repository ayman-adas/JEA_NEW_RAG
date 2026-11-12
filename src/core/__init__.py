# Core package lazy exports to prevent circular imports
def __getattr__(name):
    if name in ("KnowledgeRetriever", "RAGChatbot"):
        from .rag_engine import KnowledgeRetriever, RAGChatbot
        return {"KnowledgeRetriever": KnowledgeRetriever, "RAGChatbot": RAGChatbot}[name]
    if name in ("CoreCronScheduler", "CronTask", "get_cron_scheduler"):
        from .cronjob import CoreCronScheduler, CronTask, get_cron_scheduler
        return {
            "CoreCronScheduler": CoreCronScheduler,
            "CronTask": CronTask,
            "get_cron_scheduler": get_cron_scheduler,
        }[name]
    raise AttributeError(f"module {__name__} has no attribute {name}")

__all__ = ["KnowledgeRetriever", "RAGChatbot", "CoreCronScheduler", "CronTask", "get_cron_scheduler"]

