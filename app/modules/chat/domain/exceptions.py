class ChatDomainError(Exception):
    pass


class ChatSessionNotFoundError(ChatDomainError):
    def __init__(self, session_id: str):
        self.session_id = session_id
        super().__init__(f"Session not found: {session_id}")
