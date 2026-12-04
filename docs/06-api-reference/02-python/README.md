# Pallas Python API

> Before reading, it is strongly advised that you read the [introduction to the Pallas format](../../02-pallas.md).

Pallas's Python API only features the reading API.

## How to

### Loading a trace
```python
import pallas_trace as pallas
trace_name="/path/to/eztrace_log.pallas"
trace = pallas.open_trace(trace_name)
```

### Iterating over threads
```python
for process in trace.archives:
  for thread in process.threads:
    print(thread.id)

```

### Iterating over events
Per thread :
```python
for process in trace.archives:
  for thread in process.threads:
    for event, occurrence in thread:
      print(f"{event} ({occurrence}/{event.nb_occurrences})")
```

Whole trace :
```python
for thread, (event, occurrence) in trace:
  print(f"{thread} {event} ({occurrence}/{event.nb_occurrences})")
```

### Thread readers
Like in the C++ API, the Python API exposes `ThreadReader`s : a structure allowing more precise trace traversals. A `ThreadReader` can be thought of as a cursor allowing to move forward in the execution flow, it also allows moving up and down the "callstack" (in this case a stackframe would be a `Loop` or `Sequence`).

```python
class ThreadReader:
    @property
    def callstack(self) -> list[tuple]: ...
    def move_to_next_token(self, enter_sequence: bool, enter_loop: bool): ...
    def poll_cur_token(self) -> tuple: ...
    def enter_if_start_of_block(
        self, exit_sequence: bool, exit_loop: bool
    ) -> bool: ...
    def exit_if_end_of_block(
        self, exit_sequence: bool, exit_loop: bool
    ) -> bool: ...
    def is_end_of_current_block(self) -> bool: ...
    def is_end_of_trace(self) -> bool: ...
```

### Events
```python
class Event:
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
```

**WARNING** : Not all kinds of attributes are supported yet

### Metrics
The values of the `METRIC` events (e.g. hardware counters, or the energy measured by EZTrace's `energyreader` module)
are in `event.data` (`{"metric": <Metric id>, "values": [...]}`). The definitions are in `trace.metrics` (the metric
classes: the `MetricMember` ids of the values of a `METRIC` event) and `trace.metric_members` (the counters: name,
description, unit, mode, ...).

`Thread.get_metrics()` gathers them per counter: it returns `{metric member name: (timestamps, values)}`, two numpy
arrays sorted by timestamp.
```python
for archive in trace.archives:
  for thread in archive.threads:
    for name, (timestamps, values) in thread.get_metrics().items():
      print(archive.locations[thread.id].name, name, len(values), values[-1])
```
