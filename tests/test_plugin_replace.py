"""Swapping one plugin in a running composition, through the catalog.

Why this file exists next to ``test_hot_swap.py``
-------------------------------------------------
That one proves the *kernel* can replace a provider: `load(replace=True)` captures
the dependents, unloads the incumbent, brings them back, and releases the old
resources.  What it cannot prove is that anything in the running app can *reach*
that, and for a while nothing could: `mount` called `host.load(plugin)` with no
`replace`, so swapping through the catalog was refused as a duplicate name and the
only alternatives were a whole-tree reload or poking `_host`.

So these assert the front door: the swap happens, the catalog's own table agrees
with the host's, and a plugin the catalog has never seen still works.
"""

from __future__ import annotations

import pytest

from agent.plugins.catalog import PluginCatalog, PluginMeta


@pytest.fixture()
def catalog(tmp_path):
    """A catalog with no discovery: these tests mount what they need."""
    builtin = tmp_path / "builtin"
    user = tmp_path / "user"
    builtin.mkdir()
    user.mkdir()
    return PluginCatalog(builtin_dir=builtin, user_dir=user)


class _Service:
    name = "service"

    def __init__(self, value):
        self.value = value

    def setup(self, ctx):
        ctx.provide("thing", self.value)


class _User:
    name = "user"

    def __init__(self, value):
        self.value = value

    def setup(self, ctx):
        ctx.provide("thing", self.value)


def test_replace_plugin_swaps_the_provider(catalog) -> None:
    """The ordinary case: same name, new implementation, service is the new one."""
    catalog.mount(_Service("OLD"))
    assert catalog._services.get("thing") == "OLD"

    catalog.replace_plugin(_Service("NEW"))

    assert catalog._services.get("thing") == "NEW"
    assert "service" in catalog._host.loaded()


def test_the_catalogs_table_agrees_with_the_hosts(catalog) -> None:
    """Two bookkeeping tables, and a swap has to reach both.

    Measured before the fix: `replace_plugin(evolution_plugin)` loaded the plugin
    into the host and left `_plugins` without an entry -- live in the kernel,
    invisible to every reader of the catalog, including the sidebar that lists what
    is installed.
    """
    catalog.mount(_Service("OLD"))

    catalog.replace_plugin(_Service("NEW"))

    assert "service" in catalog._plugins, "the catalog's own table lost the entry"
    assert "service" in catalog._host.loaded(), "the host lost the entry"


def test_a_replacement_restores_what_depended_on_it(catalog) -> None:
    """Replacing a provider is not deletion: the reader comes back, reading the new
    value."""
    catalog.mount(_Service("OLD"))
    seen: list[str] = []

    class _Reader:
        name = "reader"
        inject = ("thing",)

        def setup(self, ctx):
            seen.append(ctx.get("thing"))

    catalog.mount(_Reader())
    assert seen == ["OLD"]

    catalog.replace_plugin(_Service("NEW"))

    assert seen == ["OLD", "NEW"], f"the reader saw {seen}"
    assert "reader" in catalog._host.loaded()


def test_replacing_something_absent_is_a_first_install(catalog) -> None:
    """A swap of a name that is not loaded is how a composition gets assembled.
    Refusing it would make the method fail exactly when it is most useful."""
    catalog.replace_plugin(_Service("ONLY"))

    assert catalog._services.get("thing") == "ONLY"


def test_a_replacement_without_a_name_is_refused(catalog) -> None:
    """A plugin's name is its identity; a replacement that cannot be named cannot
    be swapped for anything."""

    class _Anonymous:
        def setup(self, ctx):
            ctx.provide("thing", "X")

    with pytest.raises(ValueError, match="no 'name'"):
        catalog.replace_plugin(_Anonymous())


def test_a_replacement_inherits_the_metadata_of_the_one_it_replaces(catalog) -> None:
    """The manifest is still the authority on what the plugin contributes
    declaratively, so a swap must not lose it -- a replacement whose assets vanished
    would silently drop commands and skills."""
    catalog.mount(_Service("OLD"))
    name = "service"
    # What discovery would have recorded for the incumbent.
    catalog._plugins[name] = (_Service("OLD"), PluginMeta(name=name, version="1.0.0"))

    catalog.replace_plugin(_Service("NEW"))

    meta = catalog._plugins[name][1]
    assert meta.version == "1.0.0", "the replacement lost the manifest"
