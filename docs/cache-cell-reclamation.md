# Fallible cache-cell reclamation

A cell may own sparse-file pages that cannot always be reclaimed. Destroying its
wrapper does not prove those pages were freed. Refunding the cell's resource
charge after a failed release can admit new loads beyond the cache budget.

A CellT may implement `bool TryRelease() noexcept`. CacheSlot calls this only
while the cell is unpinned and locked for manual or automatic eviction:

- `true` permits immediate destruction and refund of CellByteSize. Destruction
  must be safe after successful release.
- `false` retains the cell, its state and its resource charge. Later eviction
  attempts may retry. A failed operation must not expose invalid payload bytes;
  a cell whose release can partially invalidate data must reject subsequent use.
- Types without this method keep their existing destruction behavior.

The hook runs under cache locks. It must not call back into pinning, reservation
or eviction APIs, and must not throw. Final slot destruction is not vetoable and
continues to rely on CellT's destructor and resource-owner lifetime for cleanup.

DList counts only successful reclamations. If one candidate refuses release, it
tries later candidates. Partial progress is possible when a later release fails;
reservation and limit-change callers recheck actual usage instead of assuming
that a nonzero eviction met the requested target. A failed limit decrease keeps
the previous limit, although successful reclamations remain effective.

Tests cover manual refusal and retry, automatic admission refusal, partial
reclamation, alternate victims, and a failed limit decrease. Existing cache
pinning, load-failure, cancellation and resource-estimation tests remain enabled.
