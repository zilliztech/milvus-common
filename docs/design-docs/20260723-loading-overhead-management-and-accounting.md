# Design Document: Loading Overhead Management and Accounting

- **Date**: 2026-07-23
- **Status**: Under Review
- **Component**: Milvus Common Caching Layer
- **Scope**: `LoadingOverhead`, `Translator`, `CacheSlot`, and `DList`
- **Related PRs**: [zilliztech/milvus-common#110](https://github.com/zilliztech/milvus-common/pull/110)

---

## 1. Overview

### 1.1 Background

Loading a batch of cache cells consumes three resource categories:

- **resident** is final memory or file usage retained by each loaded cell;
- **private_overhead** is temporary resource reserved independently for each load request, including complete sidecars and construction intermediates that outlive runtime admission leases;
- **shared_overhead** is temporary scratch whose lifetime is covered by a shared runtime limiter, such as leased download, decryption or write buffers.

Resident and private overhead must always be reserved per request. Only shared overhead may be capped across requests by a Group. A worker-count bound cannot cover buffers retained outside those workers.

For example, ten queued loads may each estimate 256 MiB of transient memory, while a four-worker executor can run only four of them concurrently. Reserving 2.5 GiB of overhead rejects useful work even though the runtime executor bounds the active peak near 1 GiB. Conversely, using a stale or undersized shared bound can admit work without reserving enough capacity in the caching layer.

This design introduces explicit loading-overhead Groups. A Group aggregates active loading demand for one resource dimension and translates that demand into the amount booked by `DList`. The Group mirrors the configured limits of its runtime limiter. That limiter can be the shared `LoadAdmissionController` or a downstream budget or executor.

### 1.2 Goals

- Keep resident, private overhead and shared overhead as separate batch estimates.
- Aggregate only shared overhead across CacheSlots governed by the same runtime limiter.
- Support multiple independent Groups in one process.
- Keep memory and file accounting independent.
- Support passthrough, Budget-backed, and executor-backed policies.
- Allow an authoritative owner to replace a Group policy at runtime.
- Serialize Group binding, admission, rollback, release, policy replacement, and waiter retry with `DList` accounting.
- Preserve request-local passthrough behavior for dimensions that do not join a Group.
- Keep fractional `loading_resource_factor` accounting additive across different reserve and release partitions.
- Make failure and zero-byte success unambiguous.

### 1.3 Non-Goals

- Enforcing the actual transient-memory Budget inside Group or DList accounting.
- Owning, resizing, or scheduling the actual executor/thread pool.
- Providing a transactional policy-update protocol with pending policy generations.
- Guaranteeing strict DList hard-limit consistency during a runtime policy transition.
- Sharing one Group across multiple `DList` accounting domains.
- Coordinating loading overhead across processes or QueryNodes.
- Allowing one resource dimension of one request to be split across multiple Groups.
- Replacing the existing DList eviction or waiting-queue policy.

### 1.4 Terminology

| Term | Meaning |
|---|---|
| Loaded resource | Final resource retained after loading completes. |
| Private overhead | Temporary resource reserved independently per load request. |
| Shared overhead | Temporary resource covered by a shared runtime limiter and eligible for Group aggregation. |
| Dimension | Memory or file/disk. The two dimensions are managed independently. |
| Group | Shared accounting state for one dimension and one runtime concurrency domain. |
| Binding | A CacheSlot's association with a Group, plus an optional per-runtime-unit bound. |
| Runtime unit | One unit of runtime concurrency, such as one executor task or one oversized Budget acquisition. |
| Policy owner | The Milvus component that owns the corresponding Budget/executor/configuration and serializes updates. |
| Active demand | Sum of conservative shared-overhead estimates for admitted requests in a Group. |
| Group target | Amount the current policy wants DList to book for the Group. |
| Booked overhead | Amount currently represented in DList for the Group. It may temporarily differ from the latest target after a policy update. |
| Request-local passthrough | Overhead for an unbound dimension; it is charged directly for every request. |

---

## 2. Motivation and Prior Model

The previous `LoadingOverheadTracker` model used string Group names, per-CacheSlot upper-bound contributions, numeric registration handles, and grow-only maximum bound selection. It solved static shared capping, but it made dynamic ownership ambiguous:

1. Group identity and lifetime were implicit in registration side effects.
2. A Group policy could not be replaced authoritatively; repeated registration only enlarged the bound.
3. An idle CacheSlot could retain a stale contribution.
4. Lazy refresh from request paths could publish stale configuration out of order.
5. String lookup and a separate Tracker lock complicated the DList admission transaction.
6. A static bound did not explain whether it represented a Budget, an executor, or intentional passthrough.

The new model separates identity, membership, policy, and request accounting:

- the policy owner asks DList to create a Group, retains the DList-issued opaque Handle, and distributes that same Handle downstream;
- Translator carries the Handle in Meta but does not register membership or define/mutate Group policy;
- `DList` serializes all Group mutations under the same lock as admission accounting;
- the Group persists independently of whether any CacheSlot is currently bound;
- runtime changes replace one immutable policy value on the existing Group.

The design intentionally chooses a smaller eventual-reconciliation protocol instead of the transactional/pending-policy design explored in PR #109. The trade-off is described explicitly in [Section 8](#8-runtime-policy-updates).

---

## 3. Architecture and Ownership

```text
Milvus policy owner
  | owns Budget / executor / dynamic configuration
  | asks DList to create a Group and receives its Handle
  | retains the Handle for policy updates
  | distributes the same Handle to Translator construction
  v
Manager
  | public creation and update entry points
  v
DList ------------------------------------------------------+
  | logical owner of DList-scoped Groups and Handles        |
  | owns admission, eviction, waiters, total_loading_size_  |
  | serializes every Group mutation with list_mtx_          |
  v                                                        |
LoadingOverheadGroup                                       |
  | owns policy, bindings, active demand, booked overhead   |
  +---------------------------------------------------------+

Translator
  | reports {resident, private_overhead, shared_overhead}
  | carries the DList-issued Group Handle in Meta
  | does not register membership itself
  v
CacheSlot
  | snapshots the Handle and binding metadata
  | Bind(handle) registers membership with DList
  | Reserve / Release always use that same Handle
  | Unbind(handle) removes membership at destruction
  +-------------------------------------------------------> DList / Group
```

### 3.1 Responsibility Split

| Component | Owns | Does not own |
|---|---|---|
| Runtime limiter and its policy owner | Budget/executor limits, serialized configuration updates, and the control-plane copy of the Group Handle | Per-request DList bookkeeping or membership state |
| `Manager` | Public entry points that ask the process-wide DList to create or update a Group | Translator/CacheSlot membership lifetime |
| `Translator` | Conservative batch estimates and transport of the DList-issued Handle in Meta | Membership registration or runtime policy publication |
| `CacheSlot` | Stable Handle/config snapshot, DList membership lifetime, and the request Reserve/Release pair | Shared target calculation or Group creation |
| `LoadingOverheadGroup` | DList-scoped policy, binding metadata, active demand, and booked amount | Eviction, waiting, runtime acquisition, or external identity resolution |
| `DList` | Logical ownership of Groups/Handles, membership registration, admission, eviction, waiters, scaling, and `total_loading_size_` | Budget/executor lifecycle |

### 3.2 One Group, One Accounting Domain

`LoadingOverheadGroup` has no independent mutex and does not store its creating `DList`. Its state is safe because every supported mutation is executed while holding the creating DList's `list_mtx_`.

The `shared_ptr` Handle determines object lifetime, but it does not transfer logical ownership away from DList. Conceptually, the Handle is a capability issued by one DList for joining and operating on one DList-scoped Group.

Therefore, a Group handle has the following precondition:

> A Group must be created, bound, updated, reserved, and released through the same DList accounting domain.

Production currently has one `Manager`-owned DList, so this is a natural process-level contract. Reusing a handle across directly constructed DLists is unsupported and can corrupt both synchronization and bookkeeping.

### 3.3 Handle Distribution and Membership Registration

Group creation and CacheSlot membership are two different operations. The complete control and data path is:

```text
1. Policy owner
   -> Manager::CreateLoadingOverheadGroup(...)
   -> DList creates a DList-scoped Group
   <- LoadingOverheadGroupHandle

2. Policy owner
   -> retains the Handle for UpdateLoadingOverheadGroup(...)
   -> injects the same Handle into Translator::Meta::loading_overhead_config

3. Translator
   -> carries the Handle and per-runtime-unit metadata
   -> does not mutate Group membership

4. CacheSlot construction
   -> snapshots the config
   -> DList::BindLoadingOverheadGroups(config)
   -> registers this CacheSlot as a Group membership

5. CacheSlot request path
   -> DList Reserve / Release with the same snapshotted Handle

6. CacheSlot destruction
   -> DList::UnbindLoadingOverheadGroups(original_config)
   -> removes the membership
```

Holding a Handle is therefore not equivalent to being registered. The Handle identifies and authorizes access to a DList-scoped Group; `BindLoadingOverheadGroups()` creates membership, and `UnbindLoadingOverheadGroups()` ends it. In the current implementation, Translator is the Handle carrier and CacheSlot is the actual membership registrant.

---

## 4. Public Model

### 4.1 Translator Estimates

`Translator::estimated_loading_usage()` estimates the exact cell batch passed to loading:

```cpp
struct LoadingResourceUsage {
    ResourceUsage resident;
    ResourceUsage private_overhead;
    ResourceUsage shared_overhead;
};

LoadingResourceUsage
estimated_loading_usage(const std::vector<cid_t>& cids) const;
```

Resident is the sum of the final cell sizes. Private and shared overhead each bound the batch's temporary peak, excluding resident, and account for the translator's actual loading concurrency. They need not equal the sum of singleton estimates. Empty input returns zero.

All estimates must be non-negative and conservative from successful reservation until loading finishes or fails. Only shared overhead participates in `Meta::loading_overhead_config`; resident and private overhead are always charged per request. Loaded cells continue to be accounted individually using `CellByteSize()`. If a cell reports zero size, CacheSlot uses the resident estimate for that singleton as the existing fallback.

When migrating from the old pair, move temporary allocations to private overhead unless their entire lifetime is covered by the configured runtime limiter. For example, a complete bitmap sidecar retained while constructing the index is private; download scratch held only under a global admission lease can be shared. Changing this common interface does not classify downstream Milvus allocations automatically.

### Slot metadata owned outside loaded cells

`slot.MetadataBytes()` reports the constructed slot object, per-cell management
objects, actual pointer-array capacity and `translator.metadata_bytes()`.
The total saturates at `UINT64_MAX` on overflow. There is no pre-construction estimate
or separate admission for this metadata.

`Translator::metadata_bytes()` defaults to zero so existing subclasses retain their
accounting behavior. Overrides include the concrete translator object and exclusively
owned dynamic metadata. Inline `Meta` storage is already part of the object size;
separately allocated Meta storage and its owned dynamic allocations also count.
Shared resources belong to their accounting owner. Overrides must not allocate or
throw, must support concurrent calls, and must remain stable while owned by a slot.
The slot total excludes cell payloads, loading scratch, allocator/shared-pointer
overhead, separately allocated slot metrics or in-flight load/pin state.

Metadata reporting does not reserve or charge resources. Small management objects
are reported without separate admission; large metadata should be stored as payload
in a separate CacheSlot so normal loading, accounting and eviction apply. Do not
include those separately cached payloads again in the translator's metadata size.
Adding the virtual translator method requires consumers to rebuild with matching
headers and library; it preserves source, not binary, compatibility.

### 4.2 Group Creation

A Group is explicitly created by the Policy owner through Manager/DList before any CacheSlot registers membership:

```cpp
auto group = Manager::CreateLoadingOverheadGroup(
    LoadingOverheadDimension::kMemory,
    LoadingOverheadPolicy::Budget(capacity_bytes));
```

Creation returns an opaque `std::shared_ptr<LoadingOverheadGroup>`. This DList-issued Handle is the Group identity and capability; there is no global string registry or numeric registration handle.

The Policy owner keeps one copy for later policy replacement and distributes the same Handle to the relevant Translator or CacheSlot factory. The current implementation transports it through `Translator::Meta::loading_overhead_config` and lets CacheSlot perform the actual DList membership registration.

`Manager::CreateLoadingOverheadGroup()` returns `nullptr` when the Manager's DList has not been configured. An invalid dimension also fails creation at the DList boundary.

### 4.3 Policies

The policy is immutable as a value and replaceable at the Group level.

| Policy | Bound | Intended use |
|---|---:|---|
| `Passthrough()` | `INT64_MAX` | Named Group with no cap; active overhead is still aggregated in Group state. |
| `Budget(capacity)` | `capacity == 0 ? unlimited : max(capacity, max_runtime_unit)` | Runtime transient-memory Budget. A single oversized unit must still make progress safely. |
| `Executor(workers)` | `saturating_multiply(workers, max_runtime_unit)` | Executor whose configured concurrency bounds simultaneous transient work. |

All constructor inputs must be non-negative. `Budget(0)` means runtime throttling is disabled and therefore does not cap Group demand. `Executor(0)` produces a zero Group target; a zero-byte DList reservation can still be a successful admission result.

### 4.4 Bindings

Each resource dimension binds independently:

```cpp
struct LoadingOverheadGroupBinding {
    LoadingOverheadGroupHandle group;
    std::optional<int64_t> max_runtime_unit;
};

struct LoadingOverheadConfig {
    std::optional<LoadingOverheadGroupBinding> memory;
    std::optional<LoadingOverheadGroupBinding> file;
};
```

The configuration stored in Translator Meta is a delivery mechanism, not the registration itself. CacheSlot copies the configuration during construction and calls `DList::BindLoadingOverheadGroups()` with the Handle. That Bind call is the point at which the CacheSlot becomes a Group member and contributes its `max_runtime_unit` metadata.

`max_runtime_unit` is a conservative bound for one runtime unit from that binding. It is not the sum of an arbitrary multi-cell load request. Budget and Executor policies require every binding to provide it. Passthrough does not.

The Group caches the maximum bound across all currently attached bindings, including idle CacheSlots. Duplicate values are retained in a multiset so unbinding one CacheSlot does not accidentally remove another CacheSlot's contribution.

An absent dimension does not participate in any Group and remains request-local passthrough. This differs from an explicit `Passthrough()` Group:

- absent dimension: no shared Group state; every request charges its complete overhead directly;
- explicit Passthrough Group: shared state exists and may later receive another compatible policy.

### 4.5 Policy Replacement

```cpp
auto result = Manager::UpdateLoadingOverheadGroup(
    group,
    LoadingOverheadPolicy::Executor(configured_workers));
```

The result is one of:

- `kApplied`: the Group now uses the replacement policy;
- `kIncompatiblePolicy`: a Budget/Executor policy was requested while one or more bindings lack `max_runtime_unit`;
- `kInvalidArgument`: the handle is invalid or the Manager DList is unavailable.

`kApplied` describes logical policy publication. It does not mean DList has immediately reconciled the Group's already-booked amount to the new target.

---

## 5. Accounting Model

The following model is applied independently to memory and file Groups.

### 5.1 Group State

For one Group, define:

| Symbol | Implementation field | Meaning |
|---|---|---|
| `S` | `sum_of_overhead_` | Sum of conservative overhead from currently admitted requests. |
| `R` | `max_runtime_unit_` | Maximum runtime-unit bound across attached bindings. |
| `Q` | `overhead_reserved_` | Unscaled Group overhead currently booked in DList. |
| `B(P, R)` | derived from `policy_` | Bound produced by policy `P`. |
| `T(S, P, R)` | `computeTarget()` | Desired Group target under the current policy. |

The target is:

```text
T(S, P, R) = min(max(S, 0), B(P, R))
```

The built-in policy bounds are:

```text
Passthrough:    B = INT64_MAX
Budget(C):      B = (C == 0) ? INT64_MAX : max(C, R)
Executor(W):    B = saturating_multiply(W, R)
```

`S` answers "how much conservative active demand exists?" while `Q` answers "how much of that Group is currently represented in DList?" Keeping both values is required for dynamic policy replacement and exact rollback.

### 5.2 Reserve Transition

For an admitted request with Group-managed overhead `o`:

```text
S1 = S0 + o
delta_reserve = max(T(S1, P, R) - Q0, 0)
Q1 = Q0 + delta_reserve
```

The Group returns `delta_reserve` to DList. If admission fails, rollback restores both state variables:

```text
S <- S - o
Q <- Q - delta_reserve
```

This means a request may add positive active demand while requiring zero additional Group reservation because another request has already brought the Group to its policy bound.

### 5.3 Release Transition

For the paired release:

```text
S1 = max(S0 - o, 0)
delta_release = max(Q0 - T(S1, P, R), 0)
Q1 = Q0 - delta_release
```

The release delta is determined by the Group's aggregate state, not by the delta originally charged to this particular request. Individual requests therefore do not own slices of the shared Group reservation. Correctness is aggregate:

> With paired Reserve/Release operations, total Group bytes booked and released converge to zero regardless of request completion order.

Negative state is treated as an invariant violation, logged, and clamped to zero to keep later accounting usable.

### 5.4 Example: Budget Bound

Assume a 200-byte Group bound and three requests with overhead `150`, `100`, and `100`:

| Operation | Active sum `S` | Target `T` | Booked `Q` | DList Group delta |
|---|---:|---:|---:|---:|
| Reserve 150 | 150 | 150 | 150 | +150 |
| Reserve 100 | 250 | 200 | 200 | +50 |
| Reserve 100 | 350 | 200 | 200 | +0 |
| Release 100 | 250 | 200 | 200 | -0 |
| Release 100 | 150 | 150 | 150 | -50 |
| Release 150 | 0 | 0 | 0 | -150 |

The three request estimates total 350 bytes, but DList books at most 200 bytes for the shared overhead.

### 5.5 Combining Loaded, Passthrough, and Grouped Resource

For each request, DList separates two components:

```text
request_local = resident + private_overhead
              + shared_overhead from every unbound dimension

group_change  = change in Q for every bound dimension
```

The unscaled value returned to `CacheSlot` is:

```text
reserved = resident + private_overhead + unbound_shared_overhead + group_delta
```

The result also contains an explicit `success` flag. `reserved == 0` is not a failure sentinel because a valid policy may produce a zero target.

### 5.6 Fractional Loading Factor

DList applies `loading_resource_factor` to admission bookkeeping. `ResourceUsage` scaling rounds each dimension, so scaling is not distributive:

```text
Scale(a) + Scale(b) may not equal Scale(a + b)
```

Request-local resource and Group resource are therefore scaled separately. For Group state, DList uses absolute booked endpoints:

```text
scaled_group_delta = Scale(Q_after) - Scale(Q_before)
```

It must not use:

```text
Scale(Q_after - Q_before)
```

For a factor of `1.5` and logical targets `0 -> 1 -> 2 -> 0`:

```text
scaled targets: 0 -> 2 -> 3 -> 0
correct deltas:   +2   +1   -3   (sum = 0)
```

Scaling each logical delta separately would produce `+2 +2 -3`, leaking one phantom byte. Endpoint scaling keeps the Group component of `total_loading_size_` equal to `Scale(Q)` after every transaction.

### 5.7 Metrics Are Not Admission Accounting

Two values intentionally describe different things:

- `DList::total_loading_size_` is the factor-adjusted amount used for admission and includes Group aggregation.
- `cache_loading_bytes` is the stable per-request estimate `resident + private_overhead + shared_overhead` for active CacheSlot loads.

The metric increments and decrements the same request-local estimate even if a Group policy changes mid-flight. It therefore measures active requested work, not the current shared Group booking, and cannot drift because policy replacement changed the DList delta.

---

## 6. Request Lifecycle

### 6.1 Normal Flow

```text
CacheSlot combines essential and bonus cells
        |
        v
Translator estimates the complete batch
        |
        v
DList locks list_mtx_
        |
        +--> Group Reserve: add active demand, compute target delta
        |
        +--> add resident, private overhead and unbound shared overhead
        |
        +--> scale, admit, and evict if necessary
        |
        v
successful explicit reservation result
        |
        v
runtime Budget acquisition / executor execution / load
        |
        v
runtime transient resource is released or work completes
        |
        v
DList locks list_mtx_
        |
        +--> Group Release: remove active demand, compute release delta
        |
        +--> release final request-local loading reservation
        |
        +--> reprocess waiters
```

The downstream runtime ordering must be:

```text
DList / Group Reserve
  -> runtime Budget Acquire or executor work
  -> runtime Budget Release or executor task completion
  -> DList / Group Release
```

The Group does not observe actual runtime in-flight state. Its safety depends on conservative Translator estimates and this ordering contract.

### 6.2 Essential and Bonus Cells

CacheSlot first attempts the combined essential-plus-bonus reservation with a zero timeout. If that attempt fails, Group demand is rolled back with the rest of the DList transaction, and CacheSlot retries the essential cells with the caller's real timeout.

The retry re-estimates the essential-only batch and starts a new admission transaction; batch peaks cannot be derived by subtracting bonus estimates. No Group demand from the failed bonus attempt remains active.

### 6.3 Failure and Exception Cleanup

After successful admission, CacheSlot installs an RAII release guard. A load exception, cancellation, or normal completion executes the paired Group/DList release exactly once.

Before successful admission, any failed capacity check or eviction attempt invokes the Group rollback callback. A failed request may then enter the waiting queue, but it does not remain part of active Group demand while waiting.

---

## 7. Binding and Lifetime

### 7.1 Construction

CacheSlot copies `Translator::Meta::loading_overhead_config` during construction. This is the actual membership registration step: it presents the DList-issued Handle back to the same DList through `BindLoadingOverheadGroups()` before construction commits.

Binding is transactional across dimensions:

1. validate memory and file bindings before mutating either Group;
2. attach the memory binding;
3. attach the file binding;
4. if the file attachment throws, roll back the memory attachment.

CacheSlot also keeps an unbind guard until all later constructor work succeeds. A throwing constructor therefore cannot leak `binding_count_` or a runtime-unit bound.

### 7.2 Stable Metadata Snapshot

Bind and Unbind must use identical metadata. CacheSlot therefore owns the original copied `LoadingOverheadConfig` instead of reading mutable Translator Meta again during destruction.

The same principle applies to queued waiters: `WaitingRequest` owns a copy of the Group configuration, including shared handles and runtime-unit metadata. It never retains a pointer into Translator Meta.

### 7.3 Destruction

CacheSlot destruction unbinds the copied configuration. Unbinding removes one runtime-unit multiset entry, recomputes the cached maximum, and decrements the binding count.

A Group is shared state and may survive with zero bindings as long as the authoritative owner retains its handle. This permits later CacheSlots to attach to the same current policy without recreating a name-based registry entry.

The application must not destroy the final binding while requests from that binding remain admitted. A zero binding count with residual active demand or booked overhead is logged as an invariant violation; Unbind is not a substitute for request Release.

---

## 8. Runtime Policy Updates

### 8.1 Consistency Model

Policy replacement is serialized with admission under `DList::list_mtx_`, but it is intentionally not a reservation transaction.

`UpdateLoadingOverheadGroup()` performs:

```text
lock DList
  -> validate replacement against current bindings
  -> replace policy
  -> reprocess queued waiters under the new policy
unlock DList
```

It does not directly change `Q` or `total_loading_size_` for already-admitted demand. Reconciliation is lazy:

- a larger target is charged by the next successful Group-aware Reserve, including a waiter retry;
- a smaller target is released by later Group-aware Release operations.

This gives the Group three relevant values after an update:

```text
active demand S
latest policy target T(S, P_new, R)
currently booked amount Q
```

`Q` may temporarily be below or above the latest target.

### 8.2 Expansion Ordering

The authoritative owner must serialize the update and apply expansion in this order:

```text
1. Read the latest configured Budget capacity or executor worker count.
2. Update the Group policy.
3. After kApplied, increase the actual Budget or executor limit.
4. The next Group-aware Reserve reconciles any positive target gap.
```

If the reconciliation Reserve cannot fit, the request fails or waits and its prospective Group mutation is rolled back. The already-published policy remains in place.

### 8.3 Tightening Ordering

Tightening uses the opposite external ordering:

```text
1. Restrict the actual Budget or configured executor concurrency first.
2. Update the Group policy.
3. Existing admitted work drains under the runtime limiter's own semantics.
4. Later Group Releases lower Q toward the new target.
```

No pending old policy or generation is retained. The first release after tightening may release more than that request originally caused DList to book because release is aggregate.

When the shared `LoadAdmissionController` limits slot-based loading, it restricts new work immediately and keeps the Group policy large enough to cover already admitted slots. It updates the policy to the configured slot limit once enough work drains. This deferral belongs to the controller; Group reconciliation still follows the reserve and release rules above.

Byte-budget reductions follow the immediate policy update described above by design. Live changes to this budget are rare, so the next Group release can reconcile to the new byte limit while previously admitted work still holds more bytes.

### 8.4 Update Semantics Table

| Change | External ordering | Immediate Group effect | DList reconciliation |
|---|---|---|---|
| Expansion | Group first, runtime limiter second | New larger target is visible | Next successful Reserve or waiter retry charges the positive gap |
| Tightening | Runtime limiter first, Group second | New smaller target is visible | Later Releases drain booked overhead toward the new target |
| Policy-kind replacement | Same ordering based on whether the current target grows or shrinks | Budget and Executor may replace one another | Same lazy rules |
| Incompatible bounded policy | No runtime change | Update rejected | No accounting change |

### 8.5 Explicit Limitation of Eventual Reconciliation

The ordering above reduces the unsafe window but does not provide a strict hard-limit guarantee during transition:

- after expansion, already-admitted work blocked in the external limiter may become runnable before an unrelated new Reserve charges the larger Group target;
- after tightening, pre-update work can remain in flight while a Release reconciles DList toward the smaller new target.

This POC accepts temporary divergence to avoid rejected runtime updates, pending-policy state, old-policy generations, and coupling to Budget in-flight or executor live-worker snapshots.

Therefore:

> `kApplied` means the desired policy is published, not that all existing DList and runtime state is transactionally synchronized.

Callers that require strict transition-time admission safety need a stronger protocol, such as the transactional/pending-policy alternative described in [Section 14](#14-alternatives-considered).

---

## 9. Waiting Queue Integration

A Group-aware waiter stores:

```text
resident resource
private overhead
shared overhead
copied LoadingOverheadConfig
last computed scaled requirement
deadline, urgency, promotion subscription and cancellation state
```

The failed initial attempt has already rolled back Group state. On every retry, DList recomputes the Group transition using the latest policy, active demand, binding set, and booked amount.

An [urgent cache pin](20261112-caching-layer.md#search-joining-an-existing-load) can promote a queued reservation. Both request-local and Group-aware reservations observe the batch, including reservations made without an explicit operation context. DList orders urgent and ordinary waiters separately. Within each priority, earlier deadlines come first, followed by smaller estimated size and then request ID. Each DList subscribes once per waiting batch before the first reservation becomes visible to the worker. If notification runs inline during subscription, it sets a flag and the registering thread completes the move under the existing lock. Under `list_mtx_`, a promotion transfers all of the batch’s pending reservations before waking the worker. Reservations queued while the notification is in flight join the same group. Promotion preserves deadlines and reserves no resources. A waiter temporarily detached for retry picks up its new priority when the worker reinserts it.

### 9.1 Requirement Changes

A policy update or another request's Group activity can change a waiter's required size while it is queued. The queue therefore cannot treat the original size key as permanent.

During processing:

- the current requirement is recomputed when a waiter is attempted;
- a permanently impossible request whose policy-independent minimum exceeds DList capacity fails immediately;
- aggregate-demand overflow discovered during retry fails only that waiter and does not unwind the outer DList transition;
- a capacity-blocked request is reinserted with its refreshed requirement;
- DList tries urgent requests first. After a failed capacity check it can still try requests with the same or an earlier deadline, including ordinary requests that would have been eligible before promotion.

The size key is best-effort for Group-aware waiters. If a stale queue head still fits under current Group state, DList admits it without first refreshing and rebuilding all equal-deadline peers. Strict current-size ordering is intentionally not guaranteed because every admission can change shared Group state and require another O(N) refresh.

Finite waiters retain the exact `steady_clock::now() + timeout` deadline. Indefinite waiters use `time_point::max()`. Scanning equal-deadline peers prevents a blocked stale head from hiding another waiter that fits. A failure at an earlier deadline tightens the deadline bound for the rest of that scan.

### 9.2 Reprocessing Triggers

A promotion alone only retries newly urgent entries. DList transfers their existing tree nodes to a separate ordered set. Before each retry batch the worker checks the current urgent head. A newly queued urgent request can tighten the deadline bound even without a capacity change. On failure, the worker restores the entry to the regular urgent set. A promotion during a detached retry takes effect on reinsertion. At each batch boundary, a pending capacity change interrupts a promotion-only scan. The worker first restores detached entries. During a full scan, it considers both urgent sets together in deadline, size and request ID order before ordinary waiters. Before trying ordinary waiters in each batch, the worker checks for a capacity notification if any urgent entries were detached. A pending notification causes the worker to restore those entries and restart the full scan.

The worker coalesces notifications by reason. A capacity change takes precedence over cleanup, and cleanup takes precedence over promotion. Removing a blocker by timeout, cancellation or a failed promotion retry schedules a full scan for remaining waiters. Cleanup alone cannot make a detached request fit, so it leaves the current scan free to reach eligible ordinary waiters.

Full scan triggers include

- Group policy replacement;
- Group unbind that lowers the cached maximum runtime-unit bound;
- loading-resource Release;
- loaded-resource refund;
- capacity or watermark changes;
- eviction progress;
- timeout or cancellation cleanup.

Physical memory pressure, a cell's refusal to release resources and node lock contention that prevents sufficient eviction can all clear without a cache notification. In these cases the worker retries the shared queue at the eviction interval (500 ms if nonpositive), even when background eviction is disabled. A retry that remains blocked for one of these reasons requests another periodic check.

If enqueueing throws while posting timeout setup or registering a cancellation or promotion callback, the caller removes the request from the queue, request index and batch before unlocking. This rollback covers synchronous setup only. The EventBase thread installs the timer later with `runAfterDelay`. A failure at that stage can occur after the caller has received the future and does not trigger the enqueue rollback.

Cancellation posts cleanup to the EventBase thread. The first path to remove the request ID under `list_mtx_` wins. A retry can reserve resources even after `requestCancellation()` returns if it claims the request before cancellation cleanup. Callers must consume the result and release any successful reservation even after requesting cancellation. A timeout callback also ignores an ID that has already been claimed.

The worker skips detached entries whose request IDs were removed while it was between batches. Retired waiters release their promotion subscriptions outside the lock before notifying callers, so a retry cannot accumulate old subscriptions behind a blocked head. At shutdown the request index owns all live waiters, including detached entries. After the worker stops, DList uses that index to fail them without rebuilding their scheduling order.

---

## 10. Concurrency and Failure Handling

### 10.1 Serialization

All supported Group state changes use the same lock:

```text
DList::list_mtx_
```

This includes:

- Bind and Unbind;
- Reserve and rollback;
- Release;
- policy replacement;
- waiter retry.

The Group itself is deliberately lock-free. There is no nested Tracker mutex and therefore no separate cross-component lock order to maintain.

### 10.2 Validation

The implementation rejects:

- a null Group binding;
- a Group whose dimension does not match the binding dimension;
- negative policy inputs;
- a negative runtime-unit bound;
- Budget/Executor binding without a runtime-unit bound;
- Budget/Executor policy replacement while any existing binding lacks that bound;
- negative loading overhead at Group-aware Reserve;
- aggregate Group demand that cannot be represented by `int64_t`.

Executor multiplication saturates at `INT64_MAX` rather than overflowing. Group aggregate additions are validated for both dimensions before either Group is mutated, so an unrepresentable Reserve is rejected transactionally. Practical resource estimates and scaling factors are still assumed to remain representable by `ResourceUsage`; checked end-to-end `ResourceUsage` arithmetic remains a follow-up.

### 10.3 Rollback Boundaries

The following operations are atomic under `list_mtx_` with respect to Group/DList accounting:

- prospective active-demand addition and DList admission;
- failed admission rollback;
- release and waiter notification;
- two-dimensional binding validation and attachment;
- policy replacement and immediate waiter re-evaluation.

Runtime Budget acquisition and executor execution occur outside this transaction. Their correctness is established by the lifecycle and owner-ordering contracts rather than a shared lock.

---

## 11. Downstream Integration Patterns

Translators that charge their work to the shared [`LoadAdmissionController`](../../include/cachinglayer/LoadAdmissionController.h) can reuse the corresponding memory and file Group handles from [`LoadOverheadController`](../../include/cachinglayer/LoadOverheadController.h). The host selects the source of those Group limits while loading is quiescent. Translators that run under an independent executor or budget can create their own Groups.

Use `AcquireAsync(request, ctx)` when the operation context supplies the scheduling inputs. The controller reads the context during the call and forwards its priority, cancellation token and sequence ID to the explicit overload. It does not retain the context pointer. A null context uses High priority, an empty token and sequence ID `0` (unsequenced).

`OpContext::runtime_load_priority` holds an optional [`milvus::LoadSchedulingPriority`](../../include/common/LoadSchedulingPriority.h). The enum has an `int32_t` underlying type. High (0) and Low (1) match the wire values. Urgent (2) is a runtime-only Search override. Callers must map external values to a valid priority before passing them to the controller. It uses the enum value directly as an unchecked index into its queue and weight arrays. Compile-time assertions enforce the three indices. Queue metrics retain their priority labels.

`LoadAdmissionController::ResolvePriority(ctx, fallback)` returns the runtime priority when present. A null context or an unset priority uses the fallback. The default is High, which is what `AcquireAsync(request, ctx)` uses.

Callers with a configured fallback priority or a separate cancellation token can pass the result of `ResolvePriority` to `AcquireAsync(request, priority, token, sequence_id)`. The token defaults to an empty token and the sequence ID defaults to `0`.

Rebuild callers compiled against the former two-priority controller. The priority type is now `milvus::LoadSchedulingPriority` in `common/LoadSchedulingPriority.h`. Assign enum values to the optional runtime priority. The four-parameter `AcquireAsync` replaces the three-parameter symbol. Existing calls with an explicit priority still compile using the defaults.

During a CacheSlot load, both explicit and context-based admission inherit an initially Urgent batch priority. For other batches, the controller checks the promotion signal under its lock. The controller links each batch’s pending blocking and asynchronous admissions in enqueue order. It moves them to Urgent together under the controller lock, then rechecks admission. Requests retain their original sequence IDs and wait start times. Equal-sequence requests retain their relative order behind existing Urgent ties. The controller notifies callers outside the lock. Admission or cancellation that already removed the entry wins. Queue wait metrics use the final priority. Promotion never changes a granted lease.

The shared controller admits requests in weighted rounds across Urgent, High and Low queues. The default weights are 32, 8 and 1. Empty queues forfeit their remaining quota. Within a queue, lower nonzero sequence IDs come first, followed by unsequenced requests. Equal sequence IDs retain FIFO order.

When admission or cancellation empties the last queue, the next round starts with the full Urgent quota. Requests admitted while all queues are empty leave that quota intact.

If the head of the selected queue cannot fit, the queue keeps its turn without spending quota. Other priorities wait even if their requests would fit. A request with an earlier sequence in the same queue can still use available capacity and consume the turn.

If promotion moves the selected head, the Urgent queue inherits that one turn, subject to its usual sequence order. The next admission consumes one unit of the original class’s remaining quota. Cancellation of the transferred head before admission returns the unused turn to its original class. A weights reset starts a new round and clears any transfer.

For example, with weights `1:1:1` and 5 bytes free, a High request for 8 bytes (sequence 20) blocks a Low request for 1 byte. If a High request for 1 byte (sequence 10) arrives, it takes the High turn. The controller can then admit the Low request while sequence 20 is still waiting.

The host passes weights to `SetSchedulingWeights` in Urgent, High, Low order. The controller stores them in enum order and starts the next round at Urgent. The host must call `NotifyCapacityUpdated` after releasing its configuration locks because the call can resume admitted waiters inline. These weights change admission order only. The slot and transient byte limits still apply to every priority.

### 11.1 Transient-Memory Budget

```cpp
auto field_load_group = Manager::CreateLoadingOverheadGroup(
    LoadingOverheadDimension::kMemory,
    LoadingOverheadPolicy::Budget(load_transient_budget_bytes));

meta.loading_overhead_config = LoadingOverheadConfig{
    LoadingOverheadGroupBinding{
        field_load_group,
        max_transient_bytes_of_one_runtime_unit,
    },
    std::nullopt,
};
```

If the configured Budget is smaller than one legal acquisition, `max(capacity, max_runtime_unit)` keeps enough DList reservation for that oversized unit. If capacity is zero, the runtime Budget is disabled and the Group becomes uncapped.

### 11.2 Executor-Bounded Loading

```cpp
auto executor_group = Manager::CreateLoadingOverheadGroup(
    LoadingOverheadDimension::kMemory,
    LoadingOverheadPolicy::Executor(configured_workers));
```

The owner must ensure the supplied runtime-unit bound matches what one worker can hold concurrently. If high- and low-priority pools have independent concurrency, they should use independent Groups. If they jointly share one effective worker domain, they should share one Group and one authoritative worker-count policy.

### 11.3 Independent Memory and File Policies

Translator Meta can carry only the memory Group Handle while leaving file overhead request-local; CacheSlot then registers the memory membership from that configuration:

```cpp
LoadingOverheadConfig{
    LoadingOverheadGroupBinding{memory_group, max_memory_unit},
    std::nullopt,
};
```

The unbound file estimate still participates fully in DList admission. A memory cap must never accidentally make disk overhead disappear.

CacheSlot can also register memory and file with separate Groups and separate policy kinds. A Handle created for memory cannot be used for a file-dimension Bind.

### 11.4 Explicit Passthrough Groups

`Passthrough` is useful when the owner wants stable explicit Group identity today and may switch policies later.

When no shared ownership or later replacement is needed, omitting the dimension is simpler than creating a Passthrough Group.

---

## 12. Correctness Invariants

Within one supported DList domain, the implementation maintains the following invariants:

1. **Dimension isolation**
   - memory and file Group state are independent;
   - an absent dimension remains request-local.

2. **Active-demand pairing**
   - every successful Group-aware Reserve adds its overhead exactly once;
   - every successful admission receives one paired Release;
   - failed admission leaves no active demand behind.

3. **Booked-state fidelity**
   - `Q` is the unscaled Group amount currently represented in DList;
   - the scaled Group component of `total_loading_size_` is `Scale(Q)`.

4. **Aggregate release**
   - reservation belongs to the Group, not to individual requests;
   - completion order does not change the eventual zero balance.

5. **Binding compatibility**
   - a bounded Budget/Executor policy never operates with a binding whose runtime-unit bound is unknown.

6. **Binding snapshot stability**
   - Bind, queued retries, and Unbind use copied metadata, not later mutations to Translator Meta.

7. **Serialized mutation**
   - supported Group state is mutated only while holding its DList accounting lock.

8. **Stable request metric**
   - `cache_loading_bytes` decrements exactly the value it incremented, independent of policy changes.

9. **Handle and membership separation**
   - a Handle is issued by and scoped to one DList;
   - the Policy owner may retain and distribute the Handle without creating membership;
   - membership begins at CacheSlot Bind and ends at CacheSlot Unbind;
   - all Reserve/Release operations use the same snapshotted Handle as that membership.

Policy replacement intentionally does not maintain `Q == T` at every instant. The invariant is instead that `Q` remains the amount actually booked and converges through later Reserve/Release activity.

---

## 13. Test Strategy

### 13.1 Policy and Group Tests

- negative Budget and Executor inputs are rejected;
- Budget capping and aggregate release;
- independent Groups and independent dimensions;
- Budget/Executor runtime-unit requirements;
- Budget zero as uncapped behavior;
- executor multiplication saturation;
- aggregate-demand overflow rejection before either dimension mutates;
- maximum runtime-unit tracking across bind and unbind;
- Group lifetime across zero bindings;
- policy kind replacement and incompatibility checks;
- expansion and tightening lazy reconciliation;
- concurrent Reserve/Release balance.

### 13.2 DList Tests

- failed Reserve rolls back Group demand;
- expansion reconciliation failure restores the previous booked state;
- Group and request-local dimensions are scaled separately;
- fractional factor transitions remain additive;
- policy updates reprocess waiters;
- policy-dependent requirements above capacity remain queued when their policy-independent minimum can fit;
- lowering a Group bound during Unbind wakes waiters;
- growing waiter requirements are reordered;
- shrinking non-top indefinite waiters with the same deadline are reconsidered;
- aggregate overflow during retry fails one waiter without losing deferred peers;
- binding changes serialize with admission transactions;
- zero-byte success remains distinguishable from failure.

### 13.3 CacheSlot Tests

- end-to-end Group integration;
- essential-plus-bonus fallback cleanup;
- load exception cleanup;
- invalid binding does not leak slot/cell metrics;
- constructor failure does not leak a Group binding;
- destruction uses the original binding snapshot;
- request metrics return to baseline after mid-flight policy replacement;
- unbound file overhead remains part of admission.

### 13.4 Verification Expectations

The focused unit tests should be run under both the direct `cachinglayer_test` target and the aggregate `all_tests` target. Concurrency and waiter tests should be repeated under sanitizers when the surrounding build supports them.

---

## 14. Alternatives Considered

### 14.1 Reserve Every Request's Full Overhead

This is simple and conservatively safe, but it ignores runtime concurrency limits and can reject or evict far more aggressively than actual transient usage requires. It remains the behavior for unbound dimensions.

### 14.2 Legacy String Tracker with Grow-Only Bounds

String registration is convenient for static callers, but it couples identity to CacheSlot lifetime and cannot authoritatively decrease or replace policy. Taking the maximum registration contribution also lets stale idle registrations pin the bound.

Explicit shared Group handles make ownership and policy publication unambiguous and remove hot-path registry handles.

### 14.3 Transactional Expansion and Deferred Tightening

PR #109 explored a stronger design:

- policy expansion first reserves the full positive DList target delta and rejects publication on failure;
- policy tightening retains an effective old policy plus a pending new policy until active demand safely converges;
- previous and current absolute targets are carried through every transaction;
- runtime update ordering produces a strict transition-time accounting guarantee.

That design avoids the temporary divergence described in Section 8, but requires substantially more state and protocol:

- effective and pending policy generations;
- transactional policy commit/rollback;
- crossing-policy target handling;
- update rejection and retry semantics;
- more complex waiter and metric interactions.

The current POC chooses eventual reconciliation to keep the public API and Group state small. The transactional design remains the recommended evolution if production requirements demand strict hard-limit safety across dynamic updates.

### 14.4 Group Owns the Runtime Budget or Executor

Combining admission accounting with runtime ownership would eliminate part of the external ordering contract, but it would move Milvus configuration, scheduling, and subsystem lifetime into milvus-common. The current design keeps those concerns separate and uses an explicit owner contract.

### 14.5 Lazy Policy Refresh in `CacheSlot::RunLoad()`

Request-path refresh leaves idle CacheSlots stale and allows concurrent requests to publish snapshots out of order. Policy replacement must come from one authoritative serialized owner, not from arbitrary load requests.

---

## 15. Known Limitations and Follow-Ups

### 15.1 Current Limitations

- Dynamic policy updates are eventually reconciled and can temporarily diverge from runtime in-flight usage.
- Group ownership by one DList is a documented precondition, not encoded in the handle.
- The maximum runtime-unit bound includes idle attached CacheSlots, which may over-reserve conservatively.
- Group internals are opaque and currently lack dedicated diagnostic metrics.
- `ResourceUsage` addition and floating-point scaling are not fully checked for extreme `int64_t` values.
- One request can use at most one Group per resource dimension.
- Accounting is process-local.

### 15.2 Follow-Ups

- Add Group diagnostics for policy kind, active sum, booked amount, current target, reconciliation gap, binding count, and maximum runtime unit.
- Encode the owning DList/accounting-domain identity in the Group handle or validate it explicitly.
- Add checked `ResourceUsage` arithmetic and checked factor scaling.
- Decide whether production needs transactional expansion and deferred tightening.
- Add an allocation-free fast path if runtime-unit multiset binding churn becomes measurable.
- Add request-level multi-Group demand only if a real load must be governed by more than one independent limiter in the same dimension.

---

## 16. Migration and Rollout

1. Configure the Manager/DList before creating Groups.
2. Identify each independent runtime limiter and resource dimension.
3. Ask DList to create one Group Handle per limiter/dimension and retain the control-plane copy in the authoritative owner.
4. Distribute that same Handle to the relevant Translator/CacheSlot construction path; do not synthesize or look up another identity downstream.
5. Choose the initial policy from the latest serialized Budget or executor configuration.
6. Update Translators to return separate resident, private-overhead and shared-overhead batch estimates and to carry the supplied Handle in Meta.
7. Let CacheSlot register membership with `BindLoadingOverheadGroups()`, using conservative `max_runtime_unit` values for Budget/Executor policies.
8. Use the same snapshotted Handle for every Reserve/Release and Unbind it at CacheSlot destruction.
9. Apply runtime updates through one serialized owner using the expansion/tightening order in Section 8.
10. Monitor request load metrics and, once added, Group reconciliation-gap metrics.
11. If strict transition-time consistency becomes required, migrate the update protocol before relying on dynamic expansion in hard-limit scenarios.

---

## References

- [PR #110: Dynamic loading-overhead Groups](https://github.com/zilliztech/milvus-common/pull/110)
- [PR #109: Transactional loading-overhead policies](https://github.com/zilliztech/milvus-common/pull/109)
- [Milvus integration PR #51403](https://github.com/milvus-io/milvus/pull/51403)
- [`LoadingOverhead.h`](../../include/cachinglayer/LoadingOverhead.h)
- [`LoadingOverhead.cpp`](../../src/cachinglayer/LoadingOverhead.cpp)
- [`Manager.h`](../../include/cachinglayer/Manager.h)
- [`Translator.h`](../../include/cachinglayer/Translator.h)
- [`CacheSlot.h`](../../include/cachinglayer/CacheSlot.h)
- [`DList.h`](../../include/cachinglayer/lrucache/DList.h)
- [`DList.cpp`](../../src/cachinglayer/lrucache/DList.cpp)
