"""
Chat history management module.
Handles saving and loading chat conversations.
"""

import json
from pathlib import Path
from typing import List, Dict
from datetime import datetime


class ChatHistoryManager:
    """Manages chat history persistence."""

    def __init__(self, history_dir: str = "./data/chat_history"):
        self.history_dir = Path(history_dir)
        self.history_dir.mkdir(parents=True, exist_ok=True)
        self.current_session_file = self.history_dir / "current_session.json"

    def save_session(self, messages: List[Dict]) -> bool:
        """Save current chat session to disk."""
        try:
            session_data = {
                "timestamp": datetime.now().isoformat(),
                "messages": messages,
                "message_count": len(messages)
            }

            with open(self.current_session_file, 'w', encoding='utf-8') as f:
                json.dump(session_data, f, indent=2, ensure_ascii=False)

            return True
        except Exception as e:
            print(f"Error saving session: {e}")
            return False

    def load_session(self) -> List[Dict]:
        """Load the current chat session from disk."""
        try:
            if self.current_session_file.exists():
                with open(self.current_session_file, 'r', encoding='utf-8') as f:
                    session_data = json.load(f)
                return session_data.get("messages", [])
            return []
        except Exception as e:
            print(f"Error loading session: {e}")
            return []

    def archive_session(self, messages: List[Dict], name: str = None) -> str:
        """Archive the current session with a timestamp."""
        try:
            if not messages:
                return None

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if name:
                # Sanitize filename
                name = "".join(c for c in name if c.isalnum() or c in (' ', '-', '_')).strip()
                filename = f"{timestamp}_{name}.json"
            else:
                filename = f"{timestamp}_chat.json"

            archive_path = self.history_dir / filename

            session_data = {
                "timestamp": datetime.now().isoformat(),
                "messages": messages,
                "message_count": len(messages),
                "name": name or "Archived Chat"
            }

            with open(archive_path, 'w', encoding='utf-8') as f:
                json.dump(session_data, f, indent=2, ensure_ascii=False)

            return str(archive_path)
        except Exception as e:
            print(f"Error archiving session: {e}")
            return None

    def list_archived_sessions(self) -> List[Dict]:
        """List all archived chat sessions."""
        try:
            sessions = []
            for file_path in sorted(self.history_dir.glob("*.json"), reverse=True):
                if file_path.name == "current_session.json":
                    continue

                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                    sessions.append({
                        "filename": file_path.name,
                        "path": str(file_path),
                        "timestamp": data.get("timestamp", "Unknown"),
                        "message_count": data.get("message_count", 0),
                        "name": data.get("name", file_path.stem)
                    })
                except:
                    continue

            return sessions
        except Exception as e:
            print(f"Error listing sessions: {e}")
            return []

    def load_archived_session(self, filename: str) -> List[Dict]:
        """Load a specific archived session."""
        try:
            file_path = self.history_dir / filename
            if file_path.exists():
                with open(file_path, 'r', encoding='utf-8') as f:
                    session_data = json.load(f)
                return session_data.get("messages", [])
            return []
        except Exception as e:
            print(f"Error loading archived session: {e}")
            return []

    def delete_session(self, filename: str) -> bool:
        """Delete an archived session."""
        try:
            file_path = self.history_dir / filename
            if file_path.exists() and file_path.name != "current_session.json":
                file_path.unlink()
                return True
            return False
        except Exception as e:
            print(f"Error deleting session: {e}")
            return False

    def clear_current_session(self) -> bool:
        """Clear the current session file."""
        try:
            if self.current_session_file.exists():
                self.current_session_file.unlink()
            return True
        except Exception as e:
            print(f"Error clearing session: {e}")
            return False


if __name__ == "__main__":
    # Test the chat history manager
    manager = ChatHistoryManager()

    test_messages = [
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Hi! How can I help you?"}
    ]

    manager.save_session(test_messages)
    loaded = manager.load_session()
    print(f"Loaded messages: {loaded}")
