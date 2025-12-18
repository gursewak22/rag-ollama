"""
Chat history management using SQLite database.
More robust and scalable than JSON files.
"""

import sqlite3
import json
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime


class ChatHistoryDB:
    """Manages chat history using SQLite database."""

    def __init__(self, db_path: str = "./data/chat_history.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()

    def _init_database(self):
        """Initialize database schema."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Sessions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    is_current BOOLEAN DEFAULT 0,
                    message_count INTEGER DEFAULT 0
                )
            """)

            # Messages table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES sessions (id) ON DELETE CASCADE
                )
            """)

            # Create indexes for performance
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_session_current
                ON sessions(is_current)
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages(session_id)
            """)

            conn.commit()

    def save_current_session(self, messages: List[Dict]) -> bool:
        """Save or update current session."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()

                # Get or create current session
                cursor.execute(
                    "SELECT id FROM sessions WHERE is_current = 1"
                )
                result = cursor.fetchone()

                if result:
                    session_id = result[0]
                    # Clear existing messages
                    cursor.execute(
                        "DELETE FROM messages WHERE session_id = ?",
                        (session_id,)
                    )
                else:
                    # Create new current session
                    cursor.execute(
                        """INSERT INTO sessions (name, is_current, message_count)
                           VALUES (?, 1, 0)""",
                        ("Current Session",)
                    )
                    session_id = cursor.lastrowid

                # Insert messages
                for msg in messages:
                    sources = json.dumps(msg.get("sources", []))
                    cursor.execute(
                        """INSERT INTO messages (session_id, role, content, sources)
                           VALUES (?, ?, ?, ?)""",
                        (session_id, msg["role"], msg["content"], sources)
                    )

                # Update session metadata
                cursor.execute(
                    """UPDATE sessions
                       SET updated_at = CURRENT_TIMESTAMP,
                           message_count = ?
                       WHERE id = ?""",
                    (len(messages), session_id)
                )

                conn.commit()
                return True

        except Exception as e:
            print(f"Error saving session: {e}")
            return False

    def load_current_session(self) -> List[Dict]:
        """Load the current session messages."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()

                # Get current session
                cursor.execute(
                    "SELECT id FROM sessions WHERE is_current = 1"
                )
                result = cursor.fetchone()

                if not result:
                    return []

                session_id = result[0]

                # Load messages
                cursor.execute(
                    """SELECT role, content, sources
                       FROM messages
                       WHERE session_id = ?
                       ORDER BY id ASC""",
                    (session_id,)
                )

                messages = []
                for row in cursor.fetchall():
                    msg = {
                        "role": row[0],
                        "content": row[1]
                    }
                    if row[2]:
                        sources = json.loads(row[2])
                        if sources:
                            msg["sources"] = sources
                    messages.append(msg)

                return messages

        except Exception as e:
            print(f"Error loading session: {e}")
            return []

    def archive_current_session(self, name: Optional[str] = None) -> bool:
        """Archive the current session."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()

                # Get current session
                cursor.execute(
                    "SELECT id, message_count FROM sessions WHERE is_current = 1"
                )
                result = cursor.fetchone()

                if not result or result[1] == 0:
                    return False

                session_id = result[0]

                # Update session name and mark as archived
                archive_name = name or f"Chat {datetime.now().strftime('%Y-%m-%d %H:%M')}"
                cursor.execute(
                    """UPDATE sessions
                       SET name = ?, is_current = 0
                       WHERE id = ?""",
                    (archive_name, session_id)
                )

                # Create new current session
                cursor.execute(
                    """INSERT INTO sessions (name, is_current, message_count)
                       VALUES ('Current Session', 1, 0)"""
                )

                conn.commit()
                return True

        except Exception as e:
            print(f"Error archiving session: {e}")
            return False

    def list_archived_sessions(self) -> List[Dict]:
        """List all archived sessions."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()

                cursor.execute(
                    """SELECT id, name, created_at, updated_at, message_count
                       FROM sessions
                       WHERE is_current = 0
                       ORDER BY updated_at DESC"""
                )

                sessions = []
                for row in cursor.fetchall():
                    sessions.append({
                        "id": row[0],
                        "name": row[1],
                        "created_at": row[2],
                        "updated_at": row[3],
                        "message_count": row[4]
                    })

                return sessions

        except Exception as e:
            print(f"Error listing sessions: {e}")
            return []

    def load_archived_session(self, session_id: int) -> List[Dict]:
        """Load a specific archived session."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()

                cursor.execute(
                    """SELECT role, content, sources
                       FROM messages
                       WHERE session_id = ?
                       ORDER BY id ASC""",
                    (session_id,)
                )

                messages = []
                for row in cursor.fetchall():
                    msg = {
                        "role": row[0],
                        "content": row[1]
                    }
                    if row[2]:
                        sources = json.loads(row[2])
                        if sources:
                            msg["sources"] = sources
                    messages.append(msg)

                return messages

        except Exception as e:
            print(f"Error loading archived session: {e}")
            return []

    def delete_session(self, session_id: int) -> bool:
        """Delete a session and its messages."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()

                # Don't delete current session
                cursor.execute(
                    "SELECT is_current FROM sessions WHERE id = ?",
                    (session_id,)
                )
                result = cursor.fetchone()

                if not result or result[0] == 1:
                    return False

                cursor.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
                conn.commit()
                return True

        except Exception as e:
            print(f"Error deleting session: {e}")
            return False

    def clear_current_session(self) -> bool:
        """Clear messages from current session."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()

                cursor.execute(
                    "SELECT id FROM sessions WHERE is_current = 1"
                )
                result = cursor.fetchone()

                if result:
                    session_id = result[0]
                    cursor.execute(
                        "DELETE FROM messages WHERE session_id = ?",
                        (session_id,)
                    )
                    cursor.execute(
                        """UPDATE sessions
                           SET message_count = 0,
                               updated_at = CURRENT_TIMESTAMP
                           WHERE id = ?""",
                        (session_id,)
                    )
                    conn.commit()

                return True

        except Exception as e:
            print(f"Error clearing session: {e}")
            return False

    def search_messages(self, query: str, limit: int = 50) -> List[Dict]:
        """Search messages by content."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()

                cursor.execute(
                    """SELECT s.name, m.role, m.content, m.created_at
                       FROM messages m
                       JOIN sessions s ON m.session_id = s.id
                       WHERE m.content LIKE ?
                       ORDER BY m.created_at DESC
                       LIMIT ?""",
                    (f"%{query}%", limit)
                )

                results = []
                for row in cursor.fetchall():
                    results.append({
                        "session_name": row[0],
                        "role": row[1],
                        "content": row[2],
                        "created_at": row[3]
                    })

                return results

        except Exception as e:
            print(f"Error searching messages: {e}")
            return []

    def get_statistics(self) -> Dict:
        """Get database statistics."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()

                cursor.execute("SELECT COUNT(*) FROM sessions WHERE is_current = 0")
                archived_count = cursor.fetchone()[0]

                cursor.execute("SELECT COUNT(*) FROM messages")
                total_messages = cursor.fetchone()[0]

                cursor.execute(
                    """SELECT COUNT(*) FROM messages
                       WHERE session_id IN (SELECT id FROM sessions WHERE is_current = 1)"""
                )
                current_messages = cursor.fetchone()[0]

                return {
                    "archived_sessions": archived_count,
                    "total_messages": total_messages,
                    "current_messages": current_messages
                }

        except Exception as e:
            print(f"Error getting statistics: {e}")
            return {}


if __name__ == "__main__":
    # Test the database
    db = ChatHistoryDB()

    test_messages = [
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Hi! How can I help you?", "sources": ["doc1.pdf"]}
    ]

    db.save_current_session(test_messages)
    loaded = db.load_current_session()
    print(f"Loaded messages: {loaded}")

    stats = db.get_statistics()
    print(f"Stats: {stats}")
