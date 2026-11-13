"""The store of solved weights: records under byte keys in C memory, from a shipped table and one shared cache file."""

from libc.stdlib cimport calloc, free, malloc, realloc
from libc.string cimport memcmp, memcpy, memset

from openconv._core.murmur cimport murmur3_128

import fcntl
import operator
import os
import stat
import struct
import warnings
from pathlib import Path

import numpy as np

from openconv._core.keys import MAX_KEY

FORMAT = 1
FILE = f"core-{FORMAT}.bin"
MAX_CORE_CACHE = 64 * 2**20
MAX_INTS = 2**8
MAX_DOUBLES = 2**20

HEADER = b"openconv" + FORMAT.to_bytes(4, "little") + bytes(4)
ORIGINS = (None, "shipped", "cached", "computed")

cdef uint32_t MARK = 0x31737477
cdef uint32_t CHECK = 0x636F6E76
cdef Py_ssize_t HEAD = 16
cdef Py_ssize_t FIXED = 24
cdef uint32_t C_MAX_KEY = MAX_KEY
cdef uint32_t C_MAX_INTS = MAX_INTS
cdef uint32_t C_MAX_DOUBLES = MAX_DOUBLES
cdef uint8_t SHIPPED = 1
cdef uint8_t CACHED = 2
cdef uint8_t COMPUTED = 3


cdef inline uint32_t le32(const uint8_t *p) noexcept nogil:
    return p[0] | (<uint32_t>p[1] << 8) | (<uint32_t>p[2] << 16) | (<uint32_t>p[3] << 24)


cdef inline uint64_t le64(const uint8_t *p) noexcept nogil:
    return le32(p) | (<uint64_t>le32(p + 4) << 32)


cdef inline void put64(uint8_t *p, uint64_t value) noexcept nogil:
    cdef int i
    for i in range(8):
        p[i] = (value >> (8 * i)) & 0xFF


cdef inline Py_ssize_t record_size(const uint8_t *p, Py_ssize_t available) noexcept nogil:
    """The size of the record at p if its fixed part is sound and it fits in available bytes, else 0."""
    cdef uint32_t length, ints, doubles
    cdef Py_ssize_t size
    if available < FIXED or le32(p) != MARK:
        return 0
    length, ints, doubles = le32(p + 4), le32(p + 8), le32(p + 12)
    if length < 1 or length > C_MAX_KEY or ints > C_MAX_INTS or doubles > C_MAX_DOUBLES:
        return 0
    size = FIXED + ((length + 7) & ~7) + 8 * (<Py_ssize_t>ints + doubles)
    return size if size <= available else 0


cdef bytes pack(bytes key, ints, doubles):
    cdef uint64_t out[2]
    if not key:
        raise ValueError("a key cannot be empty")
    if len(key) > MAX_KEY:
        raise ValueError(f"a key of {len(key):,} bytes is past MAX_KEY = {MAX_KEY:,}")
    if len(ints) > MAX_INTS:
        raise ValueError(f"{len(ints):,} ints are past MAX_INTS = {MAX_INTS:,}")
    d = np.ascontiguousarray(doubles, dtype="<f8").ravel()
    if len(d) > MAX_DOUBLES:
        raise ValueError(f"{len(d):,} doubles are past MAX_DOUBLES = {MAX_DOUBLES:,}")
    head = struct.pack("<4I", MARK, len(key), len(ints), len(d))
    body = key + bytes(-len(key) % 8) + np.array(ints, dtype="<i8").tobytes() + d.tobytes()
    cdef bytes zeroed = head + bytes(8) + body
    murmur3_128(<const char *>zeroed, len(zeroed), CHECK, out)
    return head + struct.pack("<Q", out[0]) + body


cdef void record_free(record_t *record) noexcept nogil:
    free(record.i)
    record.i, record.d, record.ints, record.doubles = NULL, NULL, 0, 0


cdef class Store:
    """Records (ints, doubles) under byte keys: shipped, then cached in folder/FILE, then put by this process."""

    def __cinit__(self):
        self.arena, self.table = NULL, NULL

    def __dealloc__(self):
        free(self.arena)
        free(self.table)

    def __init__(self, shipped, folder, limit=MAX_CORE_CACHE):
        limit = operator.index(limit)
        if not 1 <= limit <= MAX_CORE_CACHE:
            raise ValueError(f"the limit {limit:,} is outside 1 to MAX_CORE_CACHE = {MAX_CORE_CACHE:,} bytes")
        self.limit = limit
        self.folder = None if folder is None else Path(folder)
        self.path = None if folder is None else self.folder / FILE
        self.memory_only = folder is None
        if shipped is not None:
            self.load(Path(shipped))

    cdef int reserve(self, size_t extra) noexcept nogil:
        cdef size_t size
        cdef uint8_t *grown
        if self.used + extra <= self.size:
            return 0
        size = max(2 * self.size, self.used + extra, 4096)
        grown = <uint8_t *>realloc(self.arena, size)
        if grown == NULL:
            return -1
        self.arena, self.size = grown, size
        return 0

    cdef Py_ssize_t slot(self, const uint8_t *key, size_t length) noexcept nogil:
        cdef uint64_t h[2]
        cdef size_t i
        cdef const uint8_t *record
        if self.capacity == 0:
            return -1
        murmur3_128(key, length, 0, h)
        i = h[0] & (self.capacity - 1)
        while self.table[i].origin:
            if self.table[i].h1 == h[0] and self.table[i].h2 == h[1]:
                record = self.arena + self.table[i].offset
                if le32(record + 4) == length and memcmp(record + FIXED, key, length) == 0:
                    return i
            i = (i + 1) & (self.capacity - 1)
        return -1

    cdef const uint8_t *find(self, const uint8_t *key, uint32_t length) noexcept nogil:
        """The record under key in the arena, or NULL."""
        cdef Py_ssize_t i = self.slot(key, length)
        return NULL if i < 0 else self.arena + self.table[i].offset

    cdef bint ships(self, const uint8_t *key, size_t length) noexcept:
        """Whether the table that ships holds the record under key, as stored.ships."""
        cdef Py_ssize_t i
        if length > C_MAX_KEY:
            return False
        with self.lock:
            i = self.slot(key, length)
            return i >= 0 and self.table[i].origin == 1

    cdef int index(self, uint64_t offset, uint8_t origin) noexcept nogil:
        """Enter the record at offset of the arena in the index; -1 when memory runs out."""
        cdef uint64_t h[2]
        cdef size_t i, j, capacity
        cdef entry_t *grown
        cdef const uint8_t *record = self.arena + offset
        if 2 * (self.count + 1) > self.capacity:
            capacity = max(64, 2 * self.capacity)
            grown = <entry_t *>calloc(capacity, sizeof(entry_t))
            if grown == NULL:
                return -1
            for j in range(self.capacity):
                if self.table[j].origin:
                    i = self.table[j].h1 & (capacity - 1)
                    while grown[i].origin:
                        i = (i + 1) & (capacity - 1)
                    grown[i] = self.table[j]
            free(self.table)
            self.table, self.capacity = grown, capacity
        murmur3_128(record + FIXED, le32(record + 4), 0, h)
        i = h[0] & (self.capacity - 1)
        while self.table[i].origin:
            i = (i + 1) & (self.capacity - 1)
        self.table[i].h1, self.table[i].h2, self.table[i].offset, self.table[i].origin = h[0], h[1], offset, origin
        self.count += 1
        return 0

    cdef int append(self, const uint8_t *record, size_t size, uint8_t origin) noexcept nogil:
        """Copy a valid record to the end of the arena and index it; -1 when memory runs out."""
        if self.reserve(size) < 0:
            return -1
        memcpy(self.arena + self.used, record, size)
        if self.index(self.used, origin) < 0:
            return -1
        self.used += size
        return 0

    cdef keep(self, bytes record):
        if self.append(<const uint8_t *><const char *>record, len(record), COMPUTED) < 0:
            raise MemoryError

    cdef Py_ssize_t take(self, bytes data, Py_ssize_t start, uint8_t origin) except -1:
        """Index the valid records of data from start on, up to the first invalid one; return the bytes read."""
        cdef const uint8_t *p = <const uint8_t *><const char *>data
        cdef Py_ssize_t n = len(data), at = start, size
        cdef uint64_t stored
        cdef uint64_t out[2]
        cdef uint8_t *record
        self.tail = -1
        while True:
            size = record_size(p + at, n - at)
            if size == 0:
                break
            if self.reserve(size) < 0:
                raise MemoryError
            record = self.arena + self.used
            memcpy(record, p + at, size)
            stored = le64(record + 16)
            memset(record + 16, 0, 8)
            murmur3_128(record, size, CHECK, out)
            put64(record + 16, stored)
            if out[0] != stored:
                break
            self.tail = at
            if self.slot(record + FIXED, le32(record + 4)) < 0:
                if self.index(self.used, origin) < 0:
                    raise MemoryError
                self.used += size
            at += size
        return at - start

    cdef void clear(self) noexcept nogil:
        self.used, self.count = 0, 0
        if self.table != NULL:
            memset(self.table, 0, self.capacity * sizeof(entry_t))

    cdef load(self, path):
        try:
            data = path.read_bytes()
            if data[:HEAD] != HEADER:
                raise ValueError(f"it has no header of format {FORMAT}")
            with self.lock:
                taken = self.take(data, HEAD, SHIPPED)
            if HEAD + taken != len(data):
                raise ValueError(f"its record at byte {HEAD + taken:,} is damaged")
        except (OSError, ValueError) as cause:
            with self.lock:
                self.clear()
            warnings.warn(f"openconv solves the weights it ships, since it cannot read {path}: {cause}")

    cdef sync(self, int fd, bint writing):
        """Index what the file gained since the last read; when writing, renew a bad header and cut an invalid tail."""
        status = os.fstat(fd)
        if not stat.S_ISREG(status.st_mode):
            raise OSError(f"{self.path} is not a regular file")
        size, ident = status.st_size, (status.st_dev, status.st_ino)
        # a file deleted and written again can come back under the same inode: the last record read tells them apart
        stale = ident != self.ident or size < self.offset
        if stale or self.offset > 0 and os.pread(fd, len(self.head), self.last) != self.head:
            self.ident, self.offset = ident, 0
        if self.offset == 0:
            if size < HEAD or os.pread(fd, HEAD, 0) != HEADER:
                if not writing:
                    return
                os.ftruncate(fd, 0)
                os.pwrite(fd, HEADER, 0)
                size = HEAD
            self.offset, self.last, self.head = HEAD, 0, HEADER
        if size > self.offset:
            data = os.pread(fd, size - self.offset, self.offset)
            taken = self.take(data, 0, CACHED)
            if self.tail >= 0:
                self.last, self.head = self.offset + self.tail, data[self.tail : self.tail + FIXED]
            self.offset += taken
            if writing and self.offset < size:
                os.ftruncate(fd, self.offset)

    cdef refresh(self):
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            return
        try:
            self.sync(fd, False)
        except OSError:
            pass
        finally:
            os.close(fd)

    cdef write_file(self, bytes key, bytes record, list messages):
        """Append record under the file's lock unless another process did or the file reached its limit."""
        os.makedirs(self.folder, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o666)  # the umask sets the mode; no links
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.sync(fd, True)
            if self.slot(<const uint8_t *><const char *>key, len(key)) >= 0:
                return
            if self.offset + len(record) > self.limit:
                if not self.warned_file:
                    self.warned_file = True
                    messages.append(
                        f"openconv adds no more solved weights to {self.path}, "
                        f"which reached its limit of {self.limit:,} bytes; this process keeps new ones in memory",
                    )
                return
            if os.pwrite(fd, record, self.offset) != len(record):
                raise OSError(f"a short write at byte {self.offset:,}")
            self.last, self.head = self.offset, record[:FIXED]
            self.offset += len(record)
            self.keep(record)
        finally:
            os.close(fd)

    cdef int fetch(self, const uint8_t *key, size_t length, record_t *out) except -1:
        """Copy the record under key into out and return its origin (1 shipped, 2 cached, 3 computed), or 0 on a
        miss, which reads what the file gained; a copy, since a put of another thread can move the arena."""
        cdef Py_ssize_t i = -1
        cdef const uint8_t *record
        cdef size_t start, size
        out.ints, out.doubles, out.i, out.d = 0, 0, NULL, NULL
        if length > C_MAX_KEY:
            return 0
        with self.lock:
            i = self.slot(key, length)
            if i < 0 and self.path is not None:
                self.refresh()
                i = self.slot(key, length)
            if i < 0:
                return 0
            record = self.arena + self.table[i].offset
            start = FIXED + ((le32(record + 4) + 7) & ~7)
            size = 8 * (<size_t>le32(record + 8) + le32(record + 12))
            out.i = <int64_t *>malloc(size if size else 8)
            if out.i == NULL:
                raise MemoryError
            memcpy(out.i, record + start, size)
            out.ints, out.doubles = le32(record + 8), le32(record + 12)
            out.d = <double *>(out.i + out.ints)
            return self.table[i].origin

    def get(self, bytes key not None):
        """(ints, doubles) under key, the doubles a fresh array, or None; a miss reads what the file gained."""
        cdef record_t found
        if self.fetch(<const uint8_t *><const char *>key, len(key), &found) == 0:
            return None
        try:
            ints = tuple([found.i[j] for j in range(found.ints)])
            doubles = np.array(<double[:found.doubles]>found.d) if found.doubles else np.zeros(0)
        finally:
            record_free(&found)
        return ints, doubles

    def put(self, bytes key not None, ints, doubles):
        """Keep a record under key and append it to the file, unless the key is in memory or in the file; a record the
        file has no room for stays in memory, up to the limit."""
        cdef bytes record = pack(key, ints, doubles)
        cdef list messages = []
        with self.lock:
            if self.slot(<const uint8_t *><const char *>key, len(key)) >= 0:
                return
            if not self.memory_only:
                try:
                    self.write_file(key, record, messages)
                except OSError as cause:
                    self.memory_only = True
                    messages.append(
                        f"openconv keeps its solved weights in memory only, since {self.folder} is not writable: {cause}",
                    )
            if self.slot(<const uint8_t *><const char *>key, len(key)) < 0:
                if self.memory + len(record) <= self.limit:
                    self.memory += len(record)
                    self.keep(record)
                elif not self.warned_memory:
                    self.warned_memory = True
                    messages.append(
                        f"openconv keeps no more solved weights in memory, which reached their limit of {self.limit:,} bytes",
                    )
        for message in messages:
            warnings.warn(message)

    def origin(self, bytes key not None):
        """'shipped', 'cached' or 'computed' for a record in memory, else None."""
        cdef Py_ssize_t i
        with self.lock:
            i = self.slot(<const uint8_t *><const char *>key, len(key))
            return None if i < 0 else ORIGINS[self.table[i].origin]

    def __len__(self):
        with self.lock:
            return self.count

    @property
    def full(self):
        """Whether the memory reached its limit and the store refuses records."""
        with self.lock:
            return bool(self.warned_memory)


def write(path, records):
    """A table of records sorted by key, written to a temporary file that replaces path."""
    packed = sorted((bytes(key), pack(bytes(key), ints, doubles)) for key, ints, doubles in records)
    for (key, _), (other, _) in zip(packed, packed[1:]):
        if key == other:
            raise ValueError(f"write got the key {key!r} twice")
    path = Path(path)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_bytes(HEADER + b"".join(record for _, record in packed))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
