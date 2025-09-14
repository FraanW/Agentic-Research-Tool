# websocket/manager.py
from fastapi import WebSocket
import logging
from typing import Dict

logger = logging.getLogger(__name__)

class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, client_id: str):
        await websocket.accept()
        self.active_connections[client_id] = websocket
        logger.info(f"Client #{client_id} connected.")

    def disconnect(self, client_id: str):
        if client_id in self.active_connections:
            del self.active_connections[client_id]
            logger.info(f"Client #{client_id} disconnected.")

    async def send_personal_message(self, message: dict, client_id: str):
        if client_id in self.active_connections:
            websocket = self.active_connections[client_id]
            try:
                await websocket.send_json(message)
                logger.info(f"Sent message to client #{client_id}: {message['type']}")
            except Exception as e:
                logger.error(f"Error sending message to client #{client_id}: {e}")
                self.disconnect(client_id)

manager = ConnectionManager()