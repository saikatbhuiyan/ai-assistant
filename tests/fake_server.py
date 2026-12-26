"""
A fake OpenAI-compatible server, so tests can check what is really sent, and
how often, without a model.
"""

import json
import math
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# The fake embeddings: one number per word, so texts that share these words
# are close together
KEYWORDS = ["mysql", "python", "weather", "machine"]


def text_reply(content):
    return {"role": "assistant", "content": content}


def tool_reply(name, arguments):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def chat_completion(message):
    return {
        "id": "1",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
            }
        ],
    }


def fake_embedding(text):
    vector = [text.lower().count(word) for word in KEYWORDS] + [0.01]
    length = math.sqrt(sum(x * x for x in vector))
    return [x / length for x in vector]


class FakeServer:
    """
    Answers like an OpenAI-compatible server and records each request's path
    and body.

    replies are the chat replies, in order, the last one repeated. Each is a
    message, "fail" for an error 500, or "hang" to never answer. Embeddings
    are made from KEYWORDS. models are the names in its list of models.
    """

    def __init__(self, *replies):
        self.requests = []
        self.models = ["test-model"]
        self.stop = threading.Event()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send(200, {"object": "list", "data": [{"id": name} for name in server.models]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append((self.path, body))

                if self.path.endswith("/embeddings"):
                    status, reply = 200, {
                        "object": "list",
                        "model": body["model"],
                        "data": [
                            {"object": "embedding", "index": i, "embedding": fake_embedding(text)}
                            for i, text in enumerate(body["input"])
                        ],
                    }
                else:
                    chat = [r for r in server.requests if r[0].endswith("/chat/completions")]
                    message = replies[min(len(chat), len(replies)) - 1]

                    if message == "hang":
                        server.stop.wait(30)
                        return

                    if message == "fail":
                        status, reply = 500, {"error": {"message": "server error"}}
                    else:
                        status, reply = 200, chat_completion(message)

                self.send(status, reply)

            def send(self, status, reply):
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def chat_requests(self):
        return [body for path, body in self.requests if path.endswith("/chat/completions")]

    def embedding_requests(self):
        return [body for path, body in self.requests if path.endswith("/embeddings")]

    def close(self):
        self.stop.set()
        self.httpd.shutdown()
        self.httpd.server_close()


class FakeServerTest(unittest.TestCase):

    def start_server(self, *replies):
        server = FakeServer(*replies)
        self.addCleanup(server.close)
        return server
