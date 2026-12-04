# Per-call admission timeout for asynchronous pins

When a caller retains pins across multiple cache accesses, waiting for capacity
can stall if the pinned cells occupy the capacity needed by the next access.
The caller can choose how long to wait for loading resources for that access.

`CacheSlot::PinCells()` accepts an optional resource-admission timeout, like
`PinCellsDirect()`. Omitting it uses the slot default. Zero requests immediate
admission and returns `InsufficientResource` if resources are unavailable.
The override applies to new work claimed by this call. Existing shared loads
keep their own admission policy, and the override sets no deadline on I/O.
