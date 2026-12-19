"""Retroactively ingest chats, asks, and bookmarks into expressions."""

from audiobench.core.db_session import get_session
from audiobench.storage.models import ChatMessage, AskEntry, BookmarkRecord
from audiobench.memory.knowledge_ingester import KnowledgeIngester

def main():
    ingester = KnowledgeIngester()
    
    chat_new, chat_total = 0, 0
    ask_new, ask_total = 0, 0
    book_new, book_total = 0, 0

    with get_session() as session:
        messages = session.query(ChatMessage).all()
        chat_total = len(messages)
        for m in messages:
            if not ingester._get_existing(session, "chat_message", m.id):
                chat_new += 1
            ingester.ingest_chat_message(m, m.conversation)

        entries = session.query(AskEntry).all()
        ask_total = len(entries)
        for e in entries:
            if not ingester._get_existing(session, "ask_query", e.id):
                ask_new += 1
            ingester.ingest_ask_entry(e, e.log)

        bookmarks = session.query(BookmarkRecord).all()
        book_total = len(bookmarks)
        for b in bookmarks:
            if not ingester._get_existing(session, "bookmark", b.id):
                book_new += 1
            ingester.ingest_bookmark(b)

    print(f"Ingesting chat messages: {chat_total} total, {chat_total - chat_new} already ingested -> {chat_new} new")
    print(f"Ingesting ask entries: {ask_total} total -> {ask_new} new")
    print(f"Done. chat_messages={chat_total}, ask_entries={ask_total}, bookmarks={book_total}")

if __name__ == "__main__":
    main()
