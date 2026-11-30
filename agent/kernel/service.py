"""Named services and the disposable scopes that own them.

Why this module exists
----------------------
The repository resolves almost everything by string name out of a dict that
bootstrap fills in: ``ToolRegistry.set_context("subprocess_provider", ...)``
now, ``registry.set_context("components", components)`` for the rest.  That
idiom works, and it is why ``agent/exec/subprocess.py`` can already swap its
execution provider.  What it cannot do is *undo* a registration.  Nothing in
the tree could un-register one name, which is the gap between "configurable"
and "unloadable": a plugin that provides a service has no way to take it back.

So there are two halves here.  ``ServiceRegistry`` is the resolution half,
generalizing what ``provider_from`` already does by hand.  ``ServiceScope`` is
the ownership half, which did not exist.

How a scope unwinds
-------------------
A scope does not own the storage; it records *undo actions* and replays them in
reverse.  That choice is deliberate.  Undoing by "delete everything registered
in this scope" only works when the scope is the sole owner of a private dict,
which is not true of the contexts this has to wrap -- ``ToolRegistry._context``
is a shared dict that forks and the tool-call path both read directly.  An undo
action can restore a previous value, so a scope can override an existing
service and hand the original back on the way out.

The reverse order matters for the same reason it does in a stack: a provider
registered later may have depended on state registered earlier, so it has to be
torn down first.

What this is not
----------------
Not a container with lifetime management, not a dependency graph.  There is no
``inject`` here and nothing waits for a service to appear; a caller that needs
one gets it or gets :class:`MissingServiceError`.  Deferred activation is a much
larger idea and this codebase has not earned it yet.
"""

from __future__ import annotations

from typing import (
    Any,
    Awaitable,
    Callable,
    Iterator,
    Mapping,
    Optional,
    Protocol,
    runtime_checkable,
)

__all__ = [
    "resolve",
    "require_service",
    "MissingServiceError",
    "UndeclaredServiceError",
    "ReservedServiceError",
    "ScopedService",
    "ScopedContribution",
    "ServiceRegistry",
    "ServiceScope",
    "ServiceView",
]


class MissingServiceError(LookupError):
    """Raised when a required service was never provided.

    A distinct type because the alternative -- returning ``None`` -- is how a
    missing dependency turns into an ``AttributeError`` three frames away from
    the thing that was actually absent.
    """

    def __init__(self, name: str) -> None:
        super().__init__(f"missing service: {name!r}")
        self.name = name


class UndeclaredServiceError(LookupError):
    """Raised when a plugin reaches a service it never declared.

    ``inject`` is what the kernel gates activation on and what ``unload`` /
    ``replace`` walk to find dependents.  A plugin that resolves a name it did
    not declare therefore *breaks the dependency graph it is part of*: replacing
    that service takes the plugin down only if it declared the dependency, so an
    undeclared read leaves the plugin holding an object whose owner is gone --
    silently, and only at the moment somebody replaces a service.

    Deliberately **not** a subclass of :class:`MissingServiceError`: the two are
    different facts (nothing provides the name vs. you never asked for it), and
    callers that tolerate absence must not swallow a declaration error.

    ``optional`` is the escape for a read that may legitimately find nothing: it
    permits the read without gating activation on it.
    """

    def __init__(
        self,
        plugin: str,
        name: str,
        *,
        action: str = "read",
        declared: tuple[str, ...] = (),
        optional: tuple[str, ...] = (),
    ) -> None:
        self.plugin = plugin
        self.name = name
        self.action = action
        super().__init__(
            f"plugin {plugin!r} tried to {action} service {name!r} without "
            f"declaring it; add {name!r} to `inject` (required, gates activation) "
            f"or `optional` (may legitimately be absent). "
            f"Declared: inject={declared!r} optional={optional!r}"
        )


class ReservedServiceError(LookupError):
    """Raised when a plugin touches a name that is not part of its vocabulary.

    The sibling of :class:`UndeclaredServiceError`, for the other half of a closed
    vocabulary.  Declaration answers "did *this plugin* ask for it"; it cannot answer
    "is it a plugin's to ask for at all".  Composition internals -- a background task
    handle, a session's staged components, a config revision counter -- live in the
    same adopted mapping as real services, so without a second check any plugin could
    resolve them by name and depend on a value whose lifetime and shape no contract
    describes.

    **The vocabulary is the composition's, not the kernel's.**  The kernel asks a
    wired policy (``PluginHost.service_policy``) and has no opinion of its own; an
    embedder that wires none keeps the permissive behaviour it already had.
    """

    def __init__(self, plugin: str, name: str, *, action: str) -> None:
        self.plugin = plugin
        self.name = name
        self.action = action
        super().__init__(
            f"plugin {plugin!r} tried to {action} service {name!r}, which is not part "
            f"of the plugin vocabulary: it is reserved to the composition. Touch only "
            f"names declared in the composition's service vocabulary."
        )


class ServiceScope:
    """A disposable owner for registrations made through it.

    Enter it with ``with registry.scope():`` or hold it and call
    :meth:`dispose`.  Everything registered while it is open is undone when it
    closes, in reverse order, exactly once.
    """

    __slots__ = ("_registry", "_unwind", "_unwind_async", "_disposed")

    def __init__(self, registry: "ServiceRegistry") -> None:
        self._registry = registry
        self._unwind: list[Callable[[], None]] = []
        #: Awaitable teardown, kept apart from the synchronous list.  A plugin that needs
        #: to ``await pool.close()`` or wait for a subprocess cannot do it here, and
        #: ``dispose`` cannot await, so these are collected and handed to a caller that
        #: can -- see :meth:`adispose`.
        self._unwind_async: list[Callable[[], Awaitable[None]]] = []
        self._disposed = False

    # -- lifetime ---------------------------------------------------------

    @property
    def disposed(self) -> bool:
        return self._disposed

    def __enter__(self) -> "ServiceScope":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.dispose()

    def dispose(self) -> None:
        """Undo this scope's registrations.  Safe to call more than once.

        A handler that raises does not stop the rest: this runs on unload
        paths where one broken teardown must not strand every other
        registration.  The first failure is re-raised after the remainder has
        run, so the caller still learns that something went wrong.
        """
        if self._disposed:
            return
        self._disposed = True
        handlers, self._unwind = self._unwind, []
        first_error: Optional[BaseException] = None
        for handler in reversed(handlers):
            try:
                handler()
            except BaseException as exc:  # noqa: BLE001 - teardown must continue
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    # -- registration -----------------------------------------------------

    def on_unwind(self, handler: Callable[[], None]) -> None:
        """Register a teardown action.

        The escape hatch for what cannot be expressed as a service: closing a
        subprocess handle, releasing a lock, unsubscribing a listener.
        """
        if self._disposed:
            raise RuntimeError("cannot register on a disposed scope")
        self._unwind.append(handler)

    def on_unwind_async(self, handler: Callable[[], Awaitable[None]]) -> None:
        """Register an *awaitable* teardown action.

        The half ``on_unwind`` cannot express: ``await pool.close()``, waiting for a
        subprocess to exit, flushing a buffer over a connection.  A sync handler cannot
        await, and the kernel deliberately does not make ``load``/``unload`` async -- that
        would change every caller including the composition root.

        So the two halves are *separate*, and the separation is explicit rather than
        silent.  :meth:`dispose` still runs every synchronous handler, and returns these
        to its caller as awaitables: a caller that can await does, via :meth:`adispose`,
        and one that cannot is left holding them rather than believing the work happened.
        Dropping them would be the failure mode this whole class exists to avoid -- a
        resource released nowhere and reported nowhere.
        """
        if self._disposed:
            raise RuntimeError("cannot register on a disposed scope")
        self._unwind_async.append(handler)

    @property
    def has_async_unwind(self) -> bool:
        """Whether anything here still needs awaiting.  For a report, not a decision."""
        return bool(self._unwind_async)

    async def adispose(self) -> None:
        """Dispose, then await the handlers that needed awaiting.

        Synchronous handlers run first and in reverse order, exactly as :meth:`dispose`
        does; the async ones follow in reverse order too.  Safe to call after
        :meth:`dispose` -- that is the normal path, because ``unload`` is synchronous and
        has already run it.
        """
        self.dispose()
        handlers, self._unwind_async = self._unwind_async, []
        first_error: Optional[BaseException] = None
        for handler in reversed(handlers):
            try:
                await handler()
            except BaseException as exc:  # noqa: BLE001 - teardown must continue
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def take_async_unwind(self) -> list[Callable[[], Awaitable[None]]]:
        """Claim the awaitable handlers, for a caller that will await them elsewhere.

        ``dispose`` returns them so an unload path that cannot await does not have to
        throw them away; whoever owns the event loop collects them with this.
        """
        handlers, self._unwind_async = self._unwind_async, []
        return handlers

    def provide(self, name: str, value: Any, *, replace: bool = False) -> None:
        """Provide *name* for the lifetime of this scope.

        The previous state is captured *before* the write, so the recorded undo
        restores what this scope replaced rather than the value it installed.
        """
        if self._disposed:
            raise RuntimeError("cannot provide on a disposed scope")
        restore = self._registry._capture_previous(name)
        self._registry.provide(name, value, replace=replace)
        self._unwind.append(restore)


class ServiceRegistry:
    """A flat name -> service map with disposable registration scopes.

    Cheap on purpose: most callers want a dictionary with an owner, and the
    ones that need a dependency graph are not in this codebase yet.

    Why there is a replacement hook and no dependency graph here
    ------------------------------------------------------------
    Replacing a value that somebody else already read is the one dangerous thing
    this class can do, and it cannot detect it on its own: "who injects ``ltm_store``"
    is a fact about *plugins*, and plugins are the host's business. So the registry
    does the only part it can -- **announce the replacement** -- and the host
    answers what to do about it. The alternative, teaching the registry about
    ``inject``, would put the dependency graph in two places.

    Before this hook, ``provide(name, value, replace=True)`` silently left every
    reader holding the old object: the registry said the new value, the plugin
    said the old one, and nothing failed. That is the shape of bug that survives
    to production because the code looks right.
    """

    __slots__ = ("_services", "_open_scopes", "_on_replace")

    def __init__(self, initial: Optional[Mapping[str, Any]] = None) -> None:
        self._services: dict[str, Any] = dict(initial) if initial else {}
        self._open_scopes: list[ServiceScope] = []
        #: ``(name, old, new) -> None``, called *after* a replacement lands.
        #:
        #: Not called for a first ``provide``: nothing held the previous value, so
        #: there is nothing to be stale.  Not called from a scope's undo either --
        #: restoring what a scope replaced is the same act as the original
        #: ``provide`` and announces itself the same way, which is what keeps a
        #: reload's rollback from skipping the cascade.
        self._on_replace: Optional[Callable[[str, Any, Any], None]] = None

    @classmethod
    def adopt(cls, storage: dict[str, Any]) -> "ServiceRegistry":
        """Wrap a dict the caller already owns, instead of copying it.

        The runtime builds its component mapping incrementally and assigns into
        it directly, then hands it to :class:`RuntimeComponents`.  Copying here
        would silently split the two: a later assignment to the mapping would be
        invisible to the registry and vice versa.  Adopting makes the mapping and
        the container the same storage, which is what lets the dict-based call
        sites and ``require()`` agree during the migration.
        """
        registry = cls()
        registry._services = storage
        return registry

    # -- resolution -------------------------------------------------------

    _MISSING = object()

    def get(self, name: str, default: Any = _MISSING) -> Any:
        """Resolve *name*, or *default*, or raise :class:`MissingServiceError`."""
        try:
            return self._services[name]
        except KeyError:
            if default is not ServiceRegistry._MISSING:
                return default
            raise MissingServiceError(name) from None

    def has(self, name: str) -> bool:
        return name in self._services

    def names(self) -> tuple[str, ...]:
        return tuple(self._services)

    def as_dict(self) -> dict[str, Any]:
        """A snapshot copy.  Mutating it does not touch the registry."""
        return dict(self._services)

    # -- registration -----------------------------------------------------

    def provide(self, name: str, value: Any, *, replace: bool = False) -> None:
        """Provide *name*.

        Refuses to overwrite unless *replace* is set: two providers claiming
        one name is a configuration error, and the second one winning silently
        is how a mismatch survives to production.

        A replacement notifies :attr:`on_replace`, because a reader that already
        holds the old object cannot find out any other way.
        """
        if name in self._services and not replace:
            raise ValueError(
                f"service {name!r} is already provided; "
                "pass replace=True to overwrite it"
            )
        had_value = name in self._services
        previous = self._services.get(name)
        self._services[name] = value
        if had_value and self._on_replace is not None:
            self._on_replace(name, previous, value)

    @property
    def on_replace(self) -> Optional[Callable[[str, Any, Any], None]]:
        """The replacement hook, or ``None``.

        A property rather than a plain attribute so the ``__slots__`` list stays
        the two things the class actually stores.
        """
        return self._on_replace

    @on_replace.setter
    def on_replace(self, hook: Optional[Callable[[str, Any, Any], None]]) -> None:
        self._on_replace = hook

    def _capture_previous(self, name: str) -> Callable[[], None]:
        """Build the reverse of a :meth:`provide` call.

        Must be called *before* the write it undoes.  What it records is the
        state this registration is about to replace: a value to put back, or
        the fact that nothing was there.  Capturing after the write would
        record the newly installed value and make the undo a no-op.
        """
        had_value = name in self._services
        previous = self._services.get(name)

        def restore() -> None:
            if had_value:
                self._services[name] = previous
            else:
                self._services.pop(name, None)

        return restore

    # -- scopes -----------------------------------------------------------

    def scope(self) -> ServiceScope:
        """Open a scope whose registrations unwind together."""
        scope = ServiceScope(self)
        self._open_scopes.append(scope)
        return scope

    def dispose_scopes(self) -> None:
        """Dispose every scope still open.  For teardown of the whole registry."""
        for scope in list(self._open_scopes):
            scope.dispose()
        self._open_scopes.clear()


class ServiceView(Mapping[str, Any]):
    """A read-only dict-like view over a :class:`ServiceRegistry`.

    Existing code reads service state with ``get_context(key, default)`` on a
    plain dict.  This lets that code keep its shape while the storage moves to
    a registry, so the migration does not have to be all at once.
    """

    __slots__ = ("_registry",)

    def __init__(self, registry: ServiceRegistry) -> None:
        self._registry = registry

    def __getitem__(self, key: str) -> Any:
        return self._registry.get(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._registry.names())

    def __len__(self) -> int:
        return len(self._registry.names())

    def get(self, key: str, default: Any = None) -> Any:
        """Dict-compatible ``get`` with a ``None`` default, unlike the registry's."""
        return self._registry.get(key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self._registry.has(key)

    @property
    def registry(self) -> ServiceRegistry:
        return self._registry


@runtime_checkable
class ScopedService(Protocol):
    """A service that can hand a plugin a **view of itself** for that plugin's lifetime.

    The kernel's only capability convention, and until now an undeclared one:
    :meth:`Context.get <agent.kernel.context.Context.get>` looks for ``scoped`` with
    ``getattr`` and silently hands over the raw service when it is missing.  Silent
    is the problem -- a service that forgets it still *works*, so ``ctx.tools.register``
    would mutate the shared registry with no attribution and no undo, and the
    contribution would outlive the plugin that made it.  Declared here so the six
    implementations can be checked together, and so a new capability service has
    something to satisfy rather than a convention to overhear.

    The view is the service **plus** attribution, not a narrower service: reads must
    keep working through it (see the six ``scoped`` views), because every existing
    reader already holds ``ctx.<service>``.
    """

    def scoped(self, ctx: Any) -> Any:
        """Return this plugin's view of the service, bound to ``ctx``'s lifetime."""


class ScopedContribution:
    """Base for "one plugin's view of a capability registry".

    Six views wrote this by hand -- the same two fields, the same ``owner`` property,
    the same "record the undo on the plugin's scope" step.  That made the shape a
    convention a reader had to reconstruct from four files, and it made every copy a
    place to get attribution subtly wrong: two of the six recorded a *name*- or
    *prefix*-keyed undo, which let one plugin's unload remove another plugin's
    contribution.

    What stays in a subclass is only what differs: which registry it holds, and what
    a contribution is.  ``_contribute`` is the one step that must not be
    re-implemented, because it is the whole of "attributed and reversible".
    """

    __slots__ = ("_registry", "_ctx")

    def __init__(self, registry: Any, ctx: Any) -> None:
        self._registry = registry
        self._ctx = ctx

    @property
    def owner(self) -> str:
        """The plugin this view belongs to; the ``source``/``owner`` a record carries."""
        return str(getattr(self._ctx, "name", "") or "")

    def _contribute(self, undo: Callable[[], None]) -> None:
        """Record *undo* on this plugin's lifetime, and hand it back.

        Called by every ``add``-shaped method with the registry's own undo, so a
        contribution and its reversal are one act rather than two that have to agree.
        """
        self._ctx.on_unwind(undo)
        return undo


def resolve(components: Any, name: str, default: Any = None) -> Any:
    """One service from *components*, absence tolerated.

    Accepts the three shapes this codebase actually passes around:

    * a :class:`RuntimeComponents`, which has ``lookup`` (it resolves through the
      registry and is the declared channel -- see ``agent/runtime/services.py``);
    * a duck-typed stand-in exposing ``values``, which is how tests substitute a
      ``SimpleNamespace`` for a component mapping;
    * a plain mapping, which is what bootstrap and the channel runner hold while
      they are still assembling one.

    Shared rather than reimplemented per package.  It was written once in
    ``runtime/contracts.py`` as ``_service`` and a second copy in the channel
    runner would have been two places to change and one to forget -- the same
    reasoning that put these services in a container in the first place.
    """
    lookup = getattr(components, "lookup", None)
    if lookup is not None:
        return lookup(name, default)
    # ``getattr(x, "values")`` is not enough to detect the stand-in shape: a plain
    # ``dict`` also has ``values``, as a *method*, so the naive check found a
    # builtin and then called ``.get`` on it.  The attribute has to be a mapping.
    values = getattr(components, "values", None)
    if isinstance(values, Mapping):
        return values.get(name, default)
    return components.get(name, default)


def require_service(components: Any, name: str) -> Any:
    """One service the caller cannot do without.

    The sibling of :func:`resolve`.  A missing service is an error here and a
    default there, so a call site states which it means instead of implying it
    through the choice of dict accessor.
    """
    require = getattr(components, "require", None)
    if require is not None:
        return require(name)
    values = getattr(components, "values", None)
    if isinstance(values, Mapping):
        return values[name]
    if isinstance(components, ServiceRegistry):
        # The kernel's own registry, reached without ``require`` because it is the
        # storage rather than a view over one.  Its ``get`` already raises for a
        # missing name, so the error a caller sees is the same one the other two
        # shapes produce.
        return components.get(name)
    return components[name]
