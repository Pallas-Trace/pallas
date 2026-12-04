"""
Python API for the Pallas library
"""

from __future__ import annotations

import collections.abc
import typing

import numpy
import numpy.typing

class Archive:
    """
    A Pallas archive. If it exists, it's already been loaded.
    """
    @property
    def dir_name(self) -> str: ...
    @property
    def id(self) -> int: ...
    @property
    def locations(self) -> dict[int, Location]: ...
    @property
    def metadata(self) -> dict[str, str]: ...
    @property
    def metric_members(self) -> dict[int, MetricMember]: ...
    @property
    def metrics(self) -> dict[int, Metric]: ...
    @property
    def regions(self) -> dict[int, Region]: ...
    @property
    def strings(self) -> dict[int, str]: ...
    @property
    def threads(self) -> list[Thread]: ...

class Event:
    """
    A Pallas Event.
    """

    def __repr__(self) -> str: ...
    def name(self) -> str: ...
    def get_attributes(self, occurrence: int) -> dict[str, int | float | str]: ...
    def get_all_attributes(self) -> dict[int, dict[str, int | float | str]]: ...
    @property
    def data(self) -> dict: ...
    @property
    def id(self) -> Token: ...
    @property
    def nb_occurrences(self) -> int: ...
    @property
    def record(self) -> Record: ...
    @property
    def timestamps(self) -> Vector: ...

class Location:
    """
    A Pallas location. Usually means an execution thread.
    """

    def __repr__(self) -> str: ...
    @property
    def id(self) -> int: ...
    @property
    def name(self) -> str: ...
    @property
    def parent(self) -> ...: ...

class LocationGroup:
    """
    A group of Pallas locations. Usually means a process.
    """

    def __repr__(self) -> str: ...
    @property
    def id(self) -> int: ...
    @property
    def name(self) -> str: ...
    @property
    def parent(self) -> ...: ...

class Loop:
    """
    A Pallas Loop, ie a repetition of a Sequence token.
    """

    def __repr__(self) -> str: ...
    @property
    def id(self) -> Token: ...
    @property
    def nb_iterations(self) -> int: ...
    @property
    def sequence(self) -> Sequence: ...

class QuantaRes:
    """
    Quanta Snapshot view result container.
    """

    def __len__(self) -> int: ...
    @property
    def start_ns(self) -> numpy.typing.NDArray[numpy.uint64]: ...
    @property
    def finish_ns(self) -> numpy.typing.NDArray[numpy.uint64]: ...
    @property
    def thread_id(self) -> numpy.typing.NDArray[numpy.uint32]: ...
    @property
    def token_type(self) -> numpy.typing.NDArray[numpy.uint8]: ...
    @property
    def token_id(self) -> numpy.typing.NDArray[numpy.uint32]: ...
    @property
    def excl_ns(self) -> numpy.typing.NDArray[numpy.uint64]: ...
    @property
    def proportion(self) -> numpy.typing.NDArray[numpy.float32]: ...

class Record:
    """
    Members:

      BUFFER_FLUSH

      MEASUREMENT_ON_OFF

      ENTER

      LEAVE

      MPI_SEND

      MPI_ISEND

      MPI_ISEND_COMPLETE

      MPI_IRECV_REQUEST

      MPI_RECV

      MPI_IRECV

      MPI_REQUEST_TEST

      MPI_REQUEST_CANCELLED

      MPI_COLLECTIVE_BEGIN

      MPI_COLLECTIVE_END

      OMP_FORK

      OMP_JOIN

      OMP_ACQUIRE_LOCK

      OMP_RELEASE_LOCK

      OMP_TASK_CREATE

      OMP_TASK_SWITCH

      OMP_TASK_COMPLETE

      METRIC

      PARAMETER_STRING

      PARAMETER_INT

      PARAMETER_UNSIGNED_INT

      THREAD_FORK

      THREAD_JOIN

      THREAD_TEAM_BEGIN

      THREAD_TEAM_END

      THREAD_ACQUIRE_LOCK

      THREAD_RELEASE_LOCK

      THREAD_TASK_CREATE

      THREAD_TASK_SWITCH

      THREAD_TASK_COMPLETE

      THREAD_CREATE

      THREAD_BEGIN

      THREAD_WAIT

      THREAD_END

      IO_CREATE_HANDLE

      IO_DESTROY_HANDLE

      IO_DUPLICATE_HANDLE

      IO_SEEK

      IO_CHANGE_STATUS_FLAGS

      IO_DELETE_FILE

      IO_OPERATION_BEGIN

      IO_OPERATION_TEST

      IO_OPERATION_ISSUED

      IO_OPERATION_COMPLETE

      IO_OPERATION_CANCELLED

      IO_ACQUIRE_LOCK

      IO_RELEASE_LOCK

      IO_TRY_LOCK

      PROGRAM_BEGIN

      PROGRAM_END

      NON_BLOCKING_COLLECTIVE_REQUEST

      NON_BLOCKING_COLLECTIVE_COMPLETE

      COMM_CREATE

      COMM_DESTROY

      GENERIC
    """

    BUFFER_FLUSH: typing.ClassVar[Record]  # value = <Record.BUFFER_FLUSH: 0>
    COMM_CREATE: typing.ClassVar[Record]  # value = <Record.COMM_CREATE: 56>
    COMM_DESTROY: typing.ClassVar[Record]  # value = <Record.COMM_DESTROY: 57>
    ENTER: typing.ClassVar[Record]  # value = <Record.ENTER: 2>
    GENERIC: typing.ClassVar[Record]  # value = <Record.GENERIC: 58>
    # value = <Record.IO_ACQUIRE_LOCK: 49>
    IO_ACQUIRE_LOCK: typing.ClassVar[Record]
    # value = <Record.IO_CHANGE_STATUS_FLAGS: 42>
    IO_CHANGE_STATUS_FLAGS: typing.ClassVar[Record]
    # value = <Record.IO_CREATE_HANDLE: 38>
    IO_CREATE_HANDLE: typing.ClassVar[Record]
    # value = <Record.IO_DELETE_FILE: 43>
    IO_DELETE_FILE: typing.ClassVar[Record]
    # value = <Record.IO_DESTROY_HANDLE: 39>
    IO_DESTROY_HANDLE: typing.ClassVar[Record]
    # value = <Record.IO_DUPLICATE_HANDLE: 40>
    IO_DUPLICATE_HANDLE: typing.ClassVar[Record]
    # value = <Record.IO_OPERATION_BEGIN: 44>
    IO_OPERATION_BEGIN: typing.ClassVar[Record]
    # value = <Record.IO_OPERATION_CANCELLED: 48>
    IO_OPERATION_CANCELLED: typing.ClassVar[Record]
    # value = <Record.IO_OPERATION_COMPLETE: 47>
    IO_OPERATION_COMPLETE: typing.ClassVar[Record]
    # value = <Record.IO_OPERATION_ISSUED: 46>
    IO_OPERATION_ISSUED: typing.ClassVar[Record]
    # value = <Record.IO_OPERATION_TEST: 45>
    IO_OPERATION_TEST: typing.ClassVar[Record]
    # value = <Record.IO_RELEASE_LOCK: 50>
    IO_RELEASE_LOCK: typing.ClassVar[Record]
    IO_SEEK: typing.ClassVar[Record]  # value = <Record.IO_SEEK: 41>
    IO_TRY_LOCK: typing.ClassVar[Record]  # value = <Record.IO_TRY_LOCK: 51>
    LEAVE: typing.ClassVar[Record]  # value = <Record.LEAVE: 3>
    # value = <Record.MEASUREMENT_ON_OFF: 1>
    MEASUREMENT_ON_OFF: typing.ClassVar[Record]
    METRIC: typing.ClassVar[Record]  # value = <Record.METRIC: 21>
    # value = <Record.MPI_COLLECTIVE_BEGIN: 12>
    MPI_COLLECTIVE_BEGIN: typing.ClassVar[Record]
    # value = <Record.MPI_COLLECTIVE_END: 13>
    MPI_COLLECTIVE_END: typing.ClassVar[Record]
    MPI_IRECV: typing.ClassVar[Record]  # value = <Record.MPI_IRECV: 9>
    # value = <Record.MPI_IRECV_REQUEST: 7>
    MPI_IRECV_REQUEST: typing.ClassVar[Record]
    MPI_ISEND: typing.ClassVar[Record]  # value = <Record.MPI_ISEND: 5>
    # value = <Record.MPI_ISEND_COMPLETE: 6>
    MPI_ISEND_COMPLETE: typing.ClassVar[Record]
    MPI_RECV: typing.ClassVar[Record]  # value = <Record.MPI_RECV: 8>
    # value = <Record.MPI_REQUEST_CANCELLED: 11>
    MPI_REQUEST_CANCELLED: typing.ClassVar[Record]
    # value = <Record.MPI_REQUEST_TEST: 10>
    MPI_REQUEST_TEST: typing.ClassVar[Record]
    MPI_SEND: typing.ClassVar[Record]  # value = <Record.MPI_SEND: 4>
    # value = <Record.NON_BLOCKING_COLLECTIVE_COMPLETE: 55>
    NON_BLOCKING_COLLECTIVE_COMPLETE: typing.ClassVar[Record]
    # value = <Record.NON_BLOCKING_COLLECTIVE_REQUEST: 54>
    NON_BLOCKING_COLLECTIVE_REQUEST: typing.ClassVar[Record]
    # value = <Record.OMP_ACQUIRE_LOCK: 16>
    OMP_ACQUIRE_LOCK: typing.ClassVar[Record]
    OMP_FORK: typing.ClassVar[Record]  # value = <Record.OMP_FORK: 14>
    OMP_JOIN: typing.ClassVar[Record]  # value = <Record.OMP_JOIN: 15>
    # value = <Record.OMP_RELEASE_LOCK: 17>
    OMP_RELEASE_LOCK: typing.ClassVar[Record]
    # value = <Record.OMP_TASK_COMPLETE: 20>
    OMP_TASK_COMPLETE: typing.ClassVar[Record]
    # value = <Record.OMP_TASK_CREATE: 18>
    OMP_TASK_CREATE: typing.ClassVar[Record]
    # value = <Record.OMP_TASK_SWITCH: 19>
    OMP_TASK_SWITCH: typing.ClassVar[Record]
    # value = <Record.PARAMETER_INT: 23>
    PARAMETER_INT: typing.ClassVar[Record]
    # value = <Record.PARAMETER_STRING: 22>
    PARAMETER_STRING: typing.ClassVar[Record]
    # value = <Record.PARAMETER_UNSIGNED_INT: 24>
    PARAMETER_UNSIGNED_INT: typing.ClassVar[Record]
    # value = <Record.PROGRAM_BEGIN: 52>
    PROGRAM_BEGIN: typing.ClassVar[Record]
    PROGRAM_END: typing.ClassVar[Record]  # value = <Record.PROGRAM_END: 53>
    # value = <Record.THREAD_ACQUIRE_LOCK: 29>
    THREAD_ACQUIRE_LOCK: typing.ClassVar[Record]
    THREAD_BEGIN: typing.ClassVar[Record]  # value = <Record.THREAD_BEGIN: 35>
    # value = <Record.THREAD_CREATE: 34>
    THREAD_CREATE: typing.ClassVar[Record]
    THREAD_END: typing.ClassVar[Record]  # value = <Record.THREAD_END: 37>
    THREAD_FORK: typing.ClassVar[Record]  # value = <Record.THREAD_FORK: 25>
    THREAD_JOIN: typing.ClassVar[Record]  # value = <Record.THREAD_JOIN: 26>
    # value = <Record.THREAD_RELEASE_LOCK: 30>
    THREAD_RELEASE_LOCK: typing.ClassVar[Record]
    # value = <Record.THREAD_TASK_COMPLETE: 33>
    THREAD_TASK_COMPLETE: typing.ClassVar[Record]
    # value = <Record.THREAD_TASK_CREATE: 31>
    THREAD_TASK_CREATE: typing.ClassVar[Record]
    # value = <Record.THREAD_TASK_SWITCH: 32>
    THREAD_TASK_SWITCH: typing.ClassVar[Record]
    # value = <Record.THREAD_TEAM_BEGIN: 27>
    THREAD_TEAM_BEGIN: typing.ClassVar[Record]
    # value = <Record.THREAD_TEAM_END: 28>
    THREAD_TEAM_END: typing.ClassVar[Record]
    THREAD_WAIT: typing.ClassVar[Record]  # value = <Record.THREAD_WAIT: 36>
    __members__: typing.ClassVar[
        dict[str, Record]
    ]  # value = {'BUFFER_FLUSH': <Record.BUFFER_FLUSH: 0>, 'MEASUREMENT_ON_OFF': <Record.MEASUREMENT_ON_OFF: 1>, 'ENTER': <Record.ENTER: 2>, 'LEAVE': <Record.LEAVE: 3>, 'MPI_SEND': <Record.MPI_SEND: 4>, 'MPI_ISEND': <Record.MPI_ISEND: 5>, 'MPI_ISEND_COMPLETE': <Record.MPI_ISEND_COMPLETE: 6>, 'MPI_IRECV_REQUEST': <Record.MPI_IRECV_REQUEST: 7>, 'MPI_RECV': <Record.MPI_RECV: 8>, 'MPI_IRECV': <Record.MPI_IRECV: 9>, 'MPI_REQUEST_TEST': <Record.MPI_REQUEST_TEST: 10>, 'MPI_REQUEST_CANCELLED': <Record.MPI_REQUEST_CANCELLED: 11>, 'MPI_COLLECTIVE_BEGIN': <Record.MPI_COLLECTIVE_BEGIN: 12>, 'MPI_COLLECTIVE_END': <Record.MPI_COLLECTIVE_END: 13>, 'OMP_FORK': <Record.OMP_FORK: 14>, 'OMP_JOIN': <Record.OMP_JOIN: 15>, 'OMP_ACQUIRE_LOCK': <Record.OMP_ACQUIRE_LOCK: 16>, 'OMP_RELEASE_LOCK': <Record.OMP_RELEASE_LOCK: 17>, 'OMP_TASK_CREATE': <Record.OMP_TASK_CREATE: 18>, 'OMP_TASK_SWITCH': <Record.OMP_TASK_SWITCH: 19>, 'OMP_TASK_COMPLETE': <Record.OMP_TASK_COMPLETE: 20>, 'METRIC': <Record.METRIC: 21>, 'PARAMETER_STRING': <Record.PARAMETER_STRING: 22>, 'PARAMETER_INT': <Record.PARAMETER_INT: 23>, 'PARAMETER_UNSIGNED_INT': <Record.PARAMETER_UNSIGNED_INT: 24>, 'THREAD_FORK': <Record.THREAD_FORK: 25>, 'THREAD_JOIN': <Record.THREAD_JOIN: 26>, 'THREAD_TEAM_BEGIN': <Record.THREAD_TEAM_BEGIN: 27>, 'THREAD_TEAM_END': <Record.THREAD_TEAM_END: 28>, 'THREAD_ACQUIRE_LOCK': <Record.THREAD_ACQUIRE_LOCK: 29>, 'THREAD_RELEASE_LOCK': <Record.THREAD_RELEASE_LOCK: 30>, 'THREAD_TASK_CREATE': <Record.THREAD_TASK_CREATE: 31>, 'THREAD_TASK_SWITCH': <Record.THREAD_TASK_SWITCH: 32>, 'THREAD_TASK_COMPLETE': <Record.THREAD_TASK_COMPLETE: 33>, 'THREAD_CREATE': <Record.THREAD_CREATE: 34>, 'THREAD_BEGIN': <Record.THREAD_BEGIN: 35>, 'THREAD_WAIT': <Record.THREAD_WAIT: 36>, 'THREAD_END': <Record.THREAD_END: 37>, 'IO_CREATE_HANDLE': <Record.IO_CREATE_HANDLE: 38>, 'IO_DESTROY_HANDLE': <Record.IO_DESTROY_HANDLE: 39>, 'IO_DUPLICATE_HANDLE': <Record.IO_DUPLICATE_HANDLE: 40>, 'IO_SEEK': <Record.IO_SEEK: 41>, 'IO_CHANGE_STATUS_FLAGS': <Record.IO_CHANGE_STATUS_FLAGS: 42>, 'IO_DELETE_FILE': <Record.IO_DELETE_FILE: 43>, 'IO_OPERATION_BEGIN': <Record.IO_OPERATION_BEGIN: 44>, 'IO_OPERATION_TEST': <Record.IO_OPERATION_TEST: 45>, 'IO_OPERATION_ISSUED': <Record.IO_OPERATION_ISSUED: 46>, 'IO_OPERATION_COMPLETE': <Record.IO_OPERATION_COMPLETE: 47>, 'IO_OPERATION_CANCELLED': <Record.IO_OPERATION_CANCELLED: 48>, 'IO_ACQUIRE_LOCK': <Record.IO_ACQUIRE_LOCK: 49>, 'IO_RELEASE_LOCK': <Record.IO_RELEASE_LOCK: 50>, 'IO_TRY_LOCK': <Record.IO_TRY_LOCK: 51>, 'PROGRAM_BEGIN': <Record.PROGRAM_BEGIN: 52>, 'PROGRAM_END': <Record.PROGRAM_END: 53>, 'NON_BLOCKING_COLLECTIVE_REQUEST': <Record.NON_BLOCKING_COLLECTIVE_REQUEST: 54>, 'NON_BLOCKING_COLLECTIVE_COMPLETE': <Record.NON_BLOCKING_COLLECTIVE_COMPLETE: 55>, 'COMM_CREATE': <Record.COMM_CREATE: 56>, 'COMM_DESTROY': <Record.COMM_DESTROY: 57>, 'GENERIC': <Record.GENERIC: 58>}

    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt) -> None: ...
    def __int__(self) -> int: ...
    def __ne__(self, other: typing.Any) -> bool: ...
    def __repr__(self) -> str: ...
    def __setstate__(self, state: typing.SupportsInt) -> None: ...
    def __str__(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class MetricMember:
    """
    A Pallas metric member, ie one counter (eg. the energy of a CPU package).
    """

    def __repr__(self) -> str: ...
    @property
    def id(self) -> int: ...
    @property
    def name(self) -> str: ...
    @property
    def description(self) -> str: ...
    @property
    def unit(self) -> str: ...
    @property
    def type(self) -> MetricType: ...
    @property
    def mode(self) -> MetricMode: ...
    @property
    def base(self) -> int: ...
    @property
    def exponent(self) -> int:
        """The values should be multiplied by base**exponent to get them in unit"""

class Metric:
    """
    A Pallas metric class: the set of metric members recorded together by a METRIC event.
    """

    def __repr__(self) -> str: ...
    @property
    def id(self) -> int: ...
    @property
    def members(self) -> list[int]:
        """The MetricMember ids of the values of the METRIC events"""

class MetricMode:
    ACCUMULATED_START: typing.ClassVar[MetricMode]
    ACCUMULATED_POINT: typing.ClassVar[MetricMode]
    ACCUMULATED_LAST: typing.ClassVar[MetricMode]
    ACCUMULATED_NEXT: typing.ClassVar[MetricMode]
    ABSOLUTE_POINT: typing.ClassVar[MetricMode]
    ABSOLUTE_LAST: typing.ClassVar[MetricMode]
    ABSOLUTE_NEXT: typing.ClassVar[MetricMode]
    RELATIVE_POINT: typing.ClassVar[MetricMode]
    RELATIVE_LAST: typing.ClassVar[MetricMode]
    RELATIVE_NEXT: typing.ClassVar[MetricMode]
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class MetricType:
    OTHER: typing.ClassVar[MetricType]
    PAPI: typing.ClassVar[MetricType]
    RUSAGE: typing.ClassVar[MetricType]
    USER: typing.ClassVar[MetricType]
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class Region:
    """
    A Pallas region.
    """

    def __repr__(self) -> str: ...
    @property
    def id(self) -> int: ...
    @property
    def name(self) -> str: ...

class Sequence:
    """
    A Pallas Sequence, ie a group of tokens.
    """

    def __repr__(self) -> str: ...
    def contains(self, token: Sequence | Loop | Event | Token) -> bool: ...
    def name(self) -> str: ...
    @property
    def content(self) -> list[Sequence | Loop | Event | Token]: ...
    @property
    def durations(self) -> Vector: ...
    @property
    def exclusive_durations(self) -> Vector: ...
    @property
    def id(self) -> Token: ...
    @property
    def max_duration(self) -> int: ...
    @property
    def mean_duration(self) -> int: ...
    @property
    def min_duration(self) -> int: ...
    @property
    def max_exclusive_duration(self) -> int: ...
    @property
    def mean_exclusive_duration(self) -> int: ...
    @property
    def min_exclusive_duration(self) -> int: ...
    @property
    def n_iterations(self) -> int: ...
    @property
    def timestamps(self) -> Vector: ...
    @property
    def tokens(self) -> list[Token]: ...
    @property
    def type(self) -> SequenceType: ...

class SequenceType:
    """
    Members:

      SEQUENCE_BLOCK

      SEQUENCE_LOOP
    """

    SEQUENCE_BLOCK: typing.ClassVar[
        SequenceType
    ]  # value = <SequenceType.SEQUENCE_BLOCK: 0>
    SEQUENCE_LOOP: typing.ClassVar[
        SequenceType
    ]  # value = <SequenceType.SEQUENCE_BLOCK: 1>
    __members__: typing.ClassVar[dict[str, SequenceType]]

    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt) -> None: ...
    def __int__(self) -> int: ...
    def __ne__(self, other: typing.Any) -> bool: ...
    def __repr__(self) -> str: ...
    def __setstate__(self, state: typing.SupportsInt) -> None: ...
    def __str__(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class Thread:
    """
    A Pallas thread.
    """

    def __iter__(self) -> ...: ...
    def __repr__(self) -> str: ...
    def get_window_view(self, start: int, end: int) -> dict[Token, int]: ...
    def get_window_view_fast(self, start: int, end: int) -> dict[Token, int]: ...
    def get_window_view_by_name(self, start: int, end: int) -> dict[str, int]: ...
    @typing.overload
    def get_events_from_record(self, record: Record) -> list[Event]: ...
    @typing.overload
    def get_events_from_record(
        self, records: collections.abc.Sequence[Record]
    ) -> list[Event]: ...
    def get_metrics(
        self,
    ) -> dict[str, tuple[numpy.typing.NDArray[numpy.uint64], numpy.typing.NDArray[numpy.float64]]]:
        """
        Returns the values of the METRIC events recorded by this thread:
        {metric member name: (timestamps, values)}, two numpy arrays sorted by timestamp
        (timestamps in ns, like the other timestamps; values as float64, not scaled by base**exponent).
        """
    @property
    def duration(self) -> int: ...
    @property
    def events(self) -> list[Event]: ...
    @property
    def finish_timestamp(self) -> int:
        """
        Timestamp of the end of the thread (0 if the thread is empty).
        """
    @property
    def id(self) -> int: ...
    @property
    def loops(self) -> list[Loop]: ...
    def reader(self) -> ThreadReader: ...
    @property
    def sequences(self) -> list[Sequence]: ...
    @property
    def starting_timestamp(self) -> int: ...

class Thread_Iterator:
    """
    An iterator over the thread.
    """

    def __next__(self) -> tuple[Event | Sequence | Loop, int]: ...

class ThreadReader:
    """
    A helper structure to read a thread
    """

    @property
    def callstack(self) -> list[tuple]: ...
    def move_to_next_token(self, enter_sequence: bool = True, enter_loop: bool = True): ...
    def poll_cur_token(self) -> tuple: ...
    def enter_if_start_of_block(
        self, exit_sequence: bool = True, exit_loop: bool = True
    ) -> bool: ...
    def exit_if_end_of_block(
        self, exit_sequence: bool = True, exit_loop: bool = True
    ) -> bool: ...
    def is_end_of_current_block(self) -> bool: ...
    def is_end_of_trace(self) -> bool: ...

class Token:
    """
    A Pallas token
    """

    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...
    def __repr__(self) -> str: ...
    @property
    def id(self) -> int: ...
    @property
    def type(self) -> TokenType: ...

class TokenMetaRes:
    """
    Token Metadata Result Container
    """

    def __len__(self) -> int: ...
    @property
    def token_type(self) -> numpy.typing.NDArray[numpy.uint8]: ...
    @property
    def token_id(self) -> numpy.typing.NDArray[numpy.uint32]: ...
    @property
    def display_name(self) -> list[str]: ...

class TokenType:
    """
    Members:

      INVALID

      EVENT

      SEQUENCE

      LOOP
    """

    EVENT: typing.ClassVar[TokenType]  # value = <TokenType.EVENT: 1>
    INVALID: typing.ClassVar[TokenType]  # value = <TokenType.INVALID: 0>
    LOOP: typing.ClassVar[TokenType]  # value = <TokenType.LOOP: 3>
    SEQUENCE: typing.ClassVar[TokenType]  # value = <TokenType.SEQUENCE: 2>
    __members__: typing.ClassVar[dict[str, TokenType]]

    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt) -> None: ...
    def __int__(self) -> int: ...
    def __ne__(self, other: typing.Any) -> bool: ...
    def __repr__(self) -> str: ...
    def __setstate__(self, state: typing.SupportsInt) -> None: ...
    def __str__(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

QuantaMode: typing.TypeAlias = typing.Literal["fast", "balanced", "exact", "exact_old", "exact_new"]

class Trace:
    """
    A Pallas Trace file.
    """

    def __init__(self, path: str) -> None:
        """
        Open a trace file and read its structure.
        """
    def __iter__(self) -> Trace_Iterator: ...
    def tokens(self) -> TokenMetaRes: ...
    def calc_quanta_base(
        self,
        thread_ids: numpy.typing.NDArray[numpy.uint32],
        bin_edges_ns: numpy.typing.NDArray[numpy.uint64],
        mode: QuantaMode = "fast",
        top_k: int = -1,
    ) -> QuantaRes: ...
    def compare_exact_impls(
        self,
        thread_id: int,
        bin_edges_ns: numpy.typing.NDArray[numpy.uint64],
        top_k: int = -1,
        top_n: int = 12,
    ) -> dict[str, object]: ...
    @property
    def archives(self) -> list[Archive]: ...
    @property
    def dir_name(self) -> str: ...
    @property
    def fullpath(self) -> str: ...
    @property
    def location_groups(self) -> dict[int, LocationGroup]: ...
    @property
    def locations(self) -> dict[int, Location]: ...
    @property
    def metadata(self) -> dict[str, str]: ...
    @property
    def metric_members(self) -> dict[int, MetricMember]: ...
    @property
    def metrics(self) -> dict[int, Metric]: ...
    @property
    def regions(self) -> dict[int, Region]: ...
    @property
    def strings(self) -> dict[int, str]: ...
    @property
    def trace_name(self) -> str: ...

QUANTA_MODE_FAST: typing.Literal["fast"]
QUANTA_MODE_BALANCED: typing.Literal["balanced"]
QUANTA_MODE_EXACT: typing.Literal["exact"]
QUANTA_MODE_EXACT_OLD: typing.Literal["exact_old"]
QUANTA_MODE_EXACT_NEW: typing.Literal["exact_new"]
QUANTA_MODE_DEFAULT: typing.Literal["fast"]
QUANTA_MODES: tuple[QuantaMode, ...]

class Trace_Iterator:
    """
    An iterator over the trace.
    """

    def __next__(self) -> tuple[Thread, tuple[Event, int]]: ...

class Vector:
    """
    A Pallas custom vector
    """

    def __iter__(self) -> ...: ...
    def __getitem__(self, index: int) -> int: ...
    def as_numpy_array(self) -> numpy.typing.NDArray[numpy.uint64]: ...
    @property
    def size(self) -> int: ...

class Vector_Iterator:
    """
    An iterator over a Vector
    """

    def __next__(self) -> int: ...

def get_ABI() -> int: ...
def get_communication_matrix(trace: Trace) -> numpy.typing.NDArray[numpy.uint64]:
    """
    Returns an MPI communication matrix for given trace.
    Doesn't read more than the grammar.
    :param trace: Trace being read.
    :return: N² matrix, where N is the number of MPI processes.
    """
    ...

def get_communication_matrix(
    trace: Trace, start: numpy.uint64, end: numpy.uint64
) -> numpy.typing.NDArray[numpy.uint64]:
    """
    Returns an MPI communication matrix for the given trace between the two given timestamps.
    Only loads the timestamps when necessary.
    :param trace: Trace being read.
    :return: N² matrix, where N is the number of MPI processes.
    """
    ...

def get_communication_over_time(
    trace: Trace, timestamps: numpy.typing.NDArray[numpy.uint64], count_messages: bool
) -> numpy.typing.NDArray[numpy.uint64]:
    """
    Returns a histogram of the communications over time for this trace.
    :param trace: Trace being read.
    :param timestamps: Bins of timestamps. If this is [a, b, c, d], the first bin is [a, b), but the last is [c, d].
    :param count_messages: Enable if you want to count the number of messages rather than the amount of data.
    :return: Amount of data (or messages) sent for each bin.
    """
    ...

def get_communication_over_time(
    archive: Archive,
    timestamps: numpy.typing.NDArray[numpy.uint64],
    count_messages: bool,
) -> numpy.typing.NDArray[numpy.uint64]:
    """
    Returns a histogram of the communications over time for this archive.
    :param trace: Trace being read.
    :param timestamps: Bins of timestamps. If this is [a, b, c, d], the first bin is [a, b), but the last is [c, d].
    :param count_messages: Enable if you want to count the number of messages rather than the amount of data.
    :return: Amount of data (or messages) sent for each bin.
    """
    ...

def open_trace(path: str) -> Trace:
    """
    Open a Pallas trace
    """

BUFFER_FLUSH: Record  # value = <Record.BUFFER_FLUSH: 0>
COMM_CREATE: Record  # value = <Record.COMM_CREATE: 56>
COMM_DESTROY: Record  # value = <Record.COMM_DESTROY: 57>
ENTER: Record  # value = <Record.ENTER: 2>
EVENT: TokenType  # value = <TokenType.EVENT: 1>
GENERIC: Record  # value = <Record.GENERIC: 58>
INVALID: TokenType  # value = <TokenType.INVALID: 0>
IO_ACQUIRE_LOCK: Record  # value = <Record.IO_ACQUIRE_LOCK: 49>
IO_CHANGE_STATUS_FLAGS: Record  # value = <Record.IO_CHANGE_STATUS_FLAGS: 42>
IO_CREATE_HANDLE: Record  # value = <Record.IO_CREATE_HANDLE: 38>
IO_DELETE_FILE: Record  # value = <Record.IO_DELETE_FILE: 43>
IO_DESTROY_HANDLE: Record  # value = <Record.IO_DESTROY_HANDLE: 39>
IO_DUPLICATE_HANDLE: Record  # value = <Record.IO_DUPLICATE_HANDLE: 40>
IO_OPERATION_BEGIN: Record  # value = <Record.IO_OPERATION_BEGIN: 44>
IO_OPERATION_CANCELLED: Record  # value = <Record.IO_OPERATION_CANCELLED: 48>
IO_OPERATION_COMPLETE: Record  # value = <Record.IO_OPERATION_COMPLETE: 47>
IO_OPERATION_ISSUED: Record  # value = <Record.IO_OPERATION_ISSUED: 46>
IO_OPERATION_TEST: Record  # value = <Record.IO_OPERATION_TEST: 45>
IO_RELEASE_LOCK: Record  # value = <Record.IO_RELEASE_LOCK: 50>
IO_SEEK: Record  # value = <Record.IO_SEEK: 41>
IO_TRY_LOCK: Record  # value = <Record.IO_TRY_LOCK: 51>
LEAVE: Record  # value = <Record.LEAVE: 3>
LOOP: TokenType  # value = <TokenType.LOOP: 3>
MEASUREMENT_ON_OFF: Record  # value = <Record.MEASUREMENT_ON_OFF: 1>
METRIC: Record  # value = <Record.METRIC: 21>
MPI_COLLECTIVE_BEGIN: Record  # value = <Record.MPI_COLLECTIVE_BEGIN: 12>
MPI_COLLECTIVE_END: Record  # value = <Record.MPI_COLLECTIVE_END: 13>
MPI_IRECV: Record  # value = <Record.MPI_IRECV: 9>
MPI_IRECV_REQUEST: Record  # value = <Record.MPI_IRECV_REQUEST: 7>
MPI_ISEND: Record  # value = <Record.MPI_ISEND: 5>
MPI_ISEND_COMPLETE: Record  # value = <Record.MPI_ISEND_COMPLETE: 6>
MPI_RECV: Record  # value = <Record.MPI_RECV: 8>
MPI_REQUEST_CANCELLED: Record  # value = <Record.MPI_REQUEST_CANCELLED: 11>
MPI_REQUEST_TEST: Record  # value = <Record.MPI_REQUEST_TEST: 10>
MPI_SEND: Record  # value = <Record.MPI_SEND: 4>
# value = <Record.NON_BLOCKING_COLLECTIVE_COMPLETE: 55>
NON_BLOCKING_COLLECTIVE_COMPLETE: Record
# value = <Record.NON_BLOCKING_COLLECTIVE_REQUEST: 54>
NON_BLOCKING_COLLECTIVE_REQUEST: Record
OMP_ACQUIRE_LOCK: Record  # value = <Record.OMP_ACQUIRE_LOCK: 16>
OMP_FORK: Record  # value = <Record.OMP_FORK: 14>
OMP_JOIN: Record  # value = <Record.OMP_JOIN: 15>
OMP_RELEASE_LOCK: Record  # value = <Record.OMP_RELEASE_LOCK: 17>
OMP_TASK_COMPLETE: Record  # value = <Record.OMP_TASK_COMPLETE: 20>
OMP_TASK_CREATE: Record  # value = <Record.OMP_TASK_CREATE: 18>
OMP_TASK_SWITCH: Record  # value = <Record.OMP_TASK_SWITCH: 19>
PARAMETER_INT: Record  # value = <Record.PARAMETER_INT: 23>
PARAMETER_STRING: Record  # value = <Record.PARAMETER_STRING: 22>
PARAMETER_UNSIGNED_INT: Record  # value = <Record.PARAMETER_UNSIGNED_INT: 24>
PROGRAM_BEGIN: Record  # value = <Record.PROGRAM_BEGIN: 52>
PROGRAM_END: Record  # value = <Record.PROGRAM_END: 53>
SEQUENCE: TokenType  # value = <TokenType.SEQUENCE: 2>
THREAD_ACQUIRE_LOCK: Record  # value = <Record.THREAD_ACQUIRE_LOCK: 29>
THREAD_BEGIN: Record  # value = <Record.THREAD_BEGIN: 35>
THREAD_CREATE: Record  # value = <Record.THREAD_CREATE: 34>
THREAD_END: Record  # value = <Record.THREAD_END: 37>
THREAD_FORK: Record  # value = <Record.THREAD_FORK: 25>
THREAD_JOIN: Record  # value = <Record.THREAD_JOIN: 26>
THREAD_RELEASE_LOCK: Record  # value = <Record.THREAD_RELEASE_LOCK: 30>
THREAD_TASK_COMPLETE: Record  # value = <Record.THREAD_TASK_COMPLETE: 33>
THREAD_TASK_CREATE: Record  # value = <Record.THREAD_TASK_CREATE: 31>
THREAD_TASK_SWITCH: Record  # value = <Record.THREAD_TASK_SWITCH: 32>
THREAD_TEAM_BEGIN: Record  # value = <Record.THREAD_TEAM_BEGIN: 27>
THREAD_TEAM_END: Record  # value = <Record.THREAD_TEAM_END: 28>
THREAD_WAIT: Record  # value = <Record.THREAD_WAIT: 36>
