# Pinning already-loaded cache cells

When all requested cells are loaded, `CacheSlot::PinCells()` pins them and
returns a ready future. The accessor retains the slot and protects the cells
from eviction. Dropping the future without consuming it releases those pins.

When any requested cell needs loading or is already loading, the slot releases
temporary pins and returns its deferred loading operation. The operation retains
the slot and starts when the caller drives the future. A borrowed operation
context must stay alive through completion.

The slot checks the loaded state and takes each pin under the same node lock
used by eviction. A separate loaded-state check would leave a window for
eviction before the pin is acquired.
