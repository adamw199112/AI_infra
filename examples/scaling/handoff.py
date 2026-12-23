"""Lesson 52. Validate ordered KV delivery on loopback using only Python 3.10+.

The two processes agree on a toy layout [position, layer, K/V, head, channel].
Each item is an opaque two-byte tag, not a floating-point computation.
"""
import multiprocessing as mp
import socket
import struct

POSITIONS, LAYERS, HEADS, DIM = 32, 2, 2, 8
ELEMENTS = LAYERS * 2 * HEADS * DIM
SLOT = struct.Struct(f"!{ELEMENTS}H")
HEADER = struct.Struct("!II")  # absolute token position, number of payload bytes
ACK = struct.Struct("!II")     # validated positions, received payload bytes
TIMEOUT = 10


def token(position):
    start = position * ELEMENTS
    return SLOT.pack(*range(start, start + ELEMENTS))


def receive_exact(stream, count):
    """TCP can return only a fraction of one frame in a single recv()."""
    buf = bytearray()
    while len(buf) < count:
        part = stream.recv(count - len(buf))
        if not part:
            raise EOFError(f"expected {count} bytes, received {len(buf)}")
        buf.extend(part)
    return bytes(buf)


def decode(listener, reused):
    cache = [token(i) for i in range(reused)]
    received = 0
    with listener:
        conn, _ = listener.accept()
    with conn:
        conn.settimeout(TIMEOUT)
        for expected in range(reused, POSITIONS):
            idx, size = HEADER.unpack(receive_exact(conn, HEADER.size))
            if idx != expected or size != SLOT.size:
                raise ValueError(f"unexpected slot or size at {expected}")
            data = receive_exact(conn, size)
            if data != token(expected):
                raise ValueError(f"wrong content at {expected}")
            cache.append(data)
            received += size
        if conn.recv(1):
            raise ValueError("trailing data")
        # Reconstruct every 16-bit tag in logical order before acknowledging.
        tags = [x for record in cache for x in SLOT.unpack(record)]
        if tags != list(range(POSITIONS * ELEMENTS)):
            raise ValueError("KV layout mismatch")
        conn.sendall(ACK.pack(len(cache), received))


def run(reused):
    if not 0 <= reused <= POSITIONS:
        raise ValueError("invalid prefix")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(TIMEOUT)
        address = listener.getsockname()
        worker = mp.get_context("spawn").Process(target=decode, args=(listener, reused))
        worker.start()
        try:
            with socket.create_connection(address, timeout=TIMEOUT) as sender:
                for idx in range(reused, POSITIONS):
                    data = token(idx)
                    sender.sendall(HEADER.pack(idx, len(data)) + data)
                sender.shutdown(socket.SHUT_WR)
                count, size = ACK.unpack(receive_exact(sender, ACK.size))
        finally:
            worker.join(TIMEOUT)
            if worker.is_alive():
                worker.terminate()
                worker.join()
        if worker.exitcode != 0 or (count, size) != (POSITIONS, (POSITIONS-reused)*SLOT.size):
            raise RuntimeError("decode did not confirm the expected KV cache")
    print(f"prefix={reused:2d}  payload={size:4d} B  verified={count} positions")


if __name__ == "__main__":
    for prefix in (0, POSITIONS//2, POSITIONS):
        run(prefix)
