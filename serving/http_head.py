"""uvicorn's h11 protocol with a hard limit on the raw request head (request line + headers), as carthage-server: 16 KiB.

h11's own max_incomplete_event_size applies only while a head is still incomplete, so a larger head that arrives in one
read is parsed, and both parsers strip a header's surrounding whitespace before the application could count it. This
counts the raw bytes before parsing and answers 431 (then closes) when the head is over the limit.
"""
import json

import h11
from uvicorn.protocols.http.h11_impl import H11Protocol

MAX_HEAD = 16384
_BODY = json.dumps({"error": {"message": "request headers too large", "type": "invalid_request_error", "param": None,
                              "code": None}}).encode()
_REPLY = (b"HTTP/1.1 431 Request Header Fields Too Large\r\ncontent-type: application/json\r\ncontent-length: "
          + str(len(_BODY)).encode() + b"\r\nconnection: close\r\n\r\n" + _BODY)


class BoundedHeadH11(H11Protocol):
    def data_received(self, data: bytes) -> None:
        if self.conn.their_state is h11.IDLE:  # the next request's head is still being read
            buf = self.conn.trailing_data[0] + data
            end = buf.find(b"\r\n\r\n")
            if (end < 0 and len(buf) > MAX_HEAD) or end + 4 > MAX_HEAD:
                self.transport.write(_REPLY)
                self.transport.close()
                return
        super().data_received(data)
