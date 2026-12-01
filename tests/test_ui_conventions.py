"""UI conventions that a screenshot cannot catch.

These read the stylesheet as text, which is the right level for rules that are
about *tokens* rather than rendering: whether a colour is used for the job its
contrast was measured for, and whether an interactive element can be seen at all
by somebody who is not using a mouse.

The alternative -- rendering each element and measuring pixels -- is what found
the bug below, and it is the wrong shape for a guard: it needs a browser, a
server and a fixture per rule, so it would run rarely and rot. A source rule runs
with the rest of the suite and fails on the line that introduced the problem.
"""

from __future__ import annotations

from pathlib import Path

STYLES = Path(__file__).resolve().parent.parent / "frontend" / "src" / "styles"
VIEWS = Path(__file__).resolve().parent.parent / "frontend" / "src" / "views"


def _rules_mentioning(needle: str) -> list[tuple[str, str]]:
    """(file, line) for every line of CSS that mentions *needle*."""
    hits: list[tuple[str, str]] = []
    for path in sorted(STYLES.glob("*.css")):
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if needle in line:
                hits.append((f"{path.name}:{number}", line.strip()))
    return hits


def test_no_focus_ring_is_drawn_with_the_border_token() -> None:
    """The focus ring must not use ``--primary-border``.

    Measured on the rendered page: ``--primary-border`` is 26% white, and as a
    focus indicator it composites to 2.36:1 against the page -- under the 3:1
    WCAG requires for non-text controls. It is a fine *border*; it is an invisible
    *focus ring*, and the bug is invisible precisely to the people who do not use
    a mouse.

    The replacement, ``--focus-ring``, measures 11.35:1 in the dark theme. This
    test exists so the faint one cannot come back one rule at a time.
    """
    offenders = [
        (where, line)
        for where, line in _rules_mentioning("var(--primary-border)")
        if "outline" in line or "stroke" in line
    ]

    assert not offenders, (
        "these rules draw a focus indicator with the border token, which measures "
        f"2.36:1 against the page (minimum is 3:1): {offenders}"
    )


def test_the_focus_token_exists_in_both_themes() -> None:
    """A token defined only for dark mode leaves one theme with no focus ring."""
    tokens = (STYLES / "01-theme-tokens.css").read_text()

    assert tokens.count("--focus-ring:") == 2, (
        "every theme block must define --focus-ring"
    )


def test_the_checked_switch_does_not_paint_a_white_knob_on_a_light_track() -> None:
    """The knob has to differ from the track it sits on.

    ``--primary`` is near-white in the dark theme, so antd's checked switch is a
    light track -- and antd draws the knob white in both themes. Measured on the
    rendered page: 1.72:1 between knob and track. An enabled automation then read
    as an empty pale pill, which is the one thing a switch exists to answer.

    The dark theme therefore repaints the knob with the page colour (10.97:1 on
    the same track). This guard is *about that override existing*, because the
    visible symptom is a colour, not a missing element.
    """
    tokens = (STYLES / "01-theme-tokens.css").read_text()

    assert "ant-switch-checked .ant-switch-handle::before" in tokens, (
        "the dark theme must repaint the checked switch's knob; antd's white knob "
        "on the near-white track measures 1.72:1"
    )


def test_the_automation_status_is_not_an_antd_tag() -> None:
    """执行成功 and 执行失败 must not be rendered as antd ``Tag``s.

    10-secondary-glass.css paints every ``.ant-tag`` with the monochrome palette
    *and marks the declaration important*, which is how 执行失败 and 执行成功
    ended up as the same grey word in the same grey pill. The first fix was to
    out-rank it with ``!important``; the row now renders the status as a plain
    ``span`` whose colour comes from the shared ``.status-*`` rules, so the global
    override has nothing to win. This guard is about that shape: putting the
    ``Tag`` back would silently reintroduce the bug, because the override it
    loses to is two files away.
    """
    automation = (VIEWS / "automation.tsx").read_text()
    assert "schedule-status-tag" in automation, "the status class should still exist"
    for line in automation.splitlines():
        if "schedule-status-tag" not in line:
            continue
        assert "<Tag" not in line and "</Tag>" not in line, (
            "the status must stay a span: as a `.ant-tag` it is flattened to the "
            f"global grey by an !important rule elsewhere -- {line.strip()}"
        )




def test_buttocks_use_the_project_focus_ring_not_antds_double_border() -> None:
    """antd's own focus ring reads as a second border on a solid primary.

    Measured on the memory toolbar: `outline: 3px solid rgb(82,82,83)` at a 1px
    offset around the dark 新增记忆 pill, left on screen after a *mouse* click
    (antd hands focus back to a modal's trigger, and Chromium counts that as
    :focus-visible). Every hand-written control here rings at 2px of
    --focus-ring with a 2px offset, so the antd ones follow the same rule.
    """
    offenders = [
        (where, line)
        for where, line in _rules_mentioning(".ant-btn:focus-visible")
    ]

    assert offenders, "the antd focus ring must be overridden, not inherited"

    text = (STYLES / "15-shell.css").read_text()
    keyboard = text[text.index("html[data-input='keyboard'] .ant-btn:focus-visible") :][:400]
    assert "2px solid var(--focus-ring)" in keyboard, keyboard
    assert "outline-offset: 2px" in keyboard, keyboard
    # Only the keyboard draws it: a pointer click that leaves focus behind (antd
    # does this when a modal closes) must not leave a ring on a solid button.
    pointer = text[text.index("html[data-input='pointer'] .ant-btn:focus-visible") :][:400]
    assert "outline: none" in pointer, pointer


def test_the_delivery_choice_is_offered_only_while_a_turn_is_running() -> None:
    """插话 / 等回复后 differ only mid-turn; idle, both start a turn at once.

    A control offering a distinction that does not apply teaches nothing, so the
    chip is gated on `isStreaming`. This guard is about that gate existing.
    """
    chat = (VIEWS / "chat.tsx").read_text()
    assert "deliver-mode-button" in chat, "the mode chip should exist"
    gate = chat.index("{isStreaming && (")
    chip = chat.index("deliver-mode-button")
    assert gate < chip, "the chip must sit inside the isStreaming gate"


def test_a_deferred_message_is_not_labelled_as_an_interjection() -> None:
    """The two mailboxes are different promises and the row must say which.

    `isInTurnUserMessage` is true for both (queued OR interjection), so the row
    used to print 插话 for a message the person had asked to hold until the
    answer finished -- claiming it was interrupting the answer it was waiting
    for.
    """
    rows = (STYLES.parent / "components" / "MessageList.tsx").read_text()
    assert "const deferred = !item.interjection" in rows, (
        "the row must distinguish a deferred message from an interjection"
    )
    assert "{deferred ? '排队' : '插话'}" in rows
    assert "{deferred ? '等本轮结束' : '待读'}" in rows


def test_the_composer_cannot_be_stretched_by_its_own_footer() -> None:
    """Measured at 375px: the mode chip grew `.composer` from 355px to 465px.

    `.composer-wrap` is a grid, so its track was sized by the widest child's
    max-content -- the composer grew to fit its footer and pushed the send
    button off-screen. `min-width: 0` hands sizing back to the container.
    """
    composer = (STYLES / "04-composer.css").read_text()
    # Anchored on the rule, not the first mention of its name: the note above it
    # quotes `.composer { ... }` while explaining why five copies existed, and a
    # guard that slices from the first match reads that prose as the rule.
    start = composer.index("\n.composer {\n")
    block = composer[start:][:700]
    assert "min-width: 0" in block, block
    assert "max-width: 100%" in block, block
    # And the chip collapses like the workspace/permission chips already do.
    narrow = composer[composer.index("@media (max-width: 640px)") :][:400]
    assert ".deliver-mode-button.ant-btn" in narrow
    assert ".deliver-mode-label { display: none; }" in narrow


def test_the_theme_is_written_where_the_stylesheets_look() -> None:
    """Every theme rule selects `html[data-theme]`; the entry point wrote `#root`.

    So the first paint applied nothing: a light-theme reader got one frame of the
    dark `:root` tokens on every reload, then React's first effect flipped it.
    Measured by reading the selectors and the entry point, because the symptom is
    a single frame nobody can catch reliably in a screenshot.
    """
    entry = (STYLES.parent / "main.tsx").read_text()
    theme_module = (STYLES.parent / "lib" / "theme.ts").read_text()

    assert "#root" not in entry.split("ReactDOM")[0], (
        "the entry point must not theme #root: no rule selects on it"
    )
    # `applyTheme` writes it on `document.documentElement`; the assertion is on
    # the element the rules select, not on one particular spelling of it.
    assert "document.documentElement" in theme_module
    assert "html.dataset.theme = theme" in theme_module
    # And the selectors really are html-scoped, so the fix is aimed at the right
    # element rather than at a convention that changed.
    scoped = sum(
        line.count("html[data-theme")
        for path in STYLES.glob("*.css")
        for line in path.read_text().splitlines()
    )
    assert scoped >= 10, scoped


def test_theme_has_three_modes_and_a_switch_that_cannot_flash() -> None:
    """`system` is a rule for choosing a theme, not a third theme."""
    theme_module = (STYLES.parent / "lib" / "theme.ts").read_text()

    assert "'light' | 'dark' | 'system'" in theme_module
    assert "prefers-color-scheme: dark" in theme_module
    assert "watchSystemTheme" in theme_module
    # The flash fix: transitions are suppressed for the frame that changes them.
    assert "theme-switching" in theme_module
    tokens = (STYLES / "01-theme-tokens.css").read_text()
    assert "html.theme-switching" in tokens


def test_every_control_height_comes_from_the_scale() -> None:
    """Nine heights (42/40/38/34/32/30/28/25/22) for five jobs, decided by
    whichever partial won the cascade.

    A control measured its own way is how a row of button + input + select ends
    up three different heights, and how the same control changes height when a
    later stylesheet loads. The scale lives in 01-theme-tokens.css; every other
    partial names a step.
    """
    import re

    tokens = (STYLES / "01-theme-tokens.css").read_text(encoding="utf-8")
    declared = {
        name: int(value)
        for name, value in re.findall(r"(--control-[\w-]+):\s*(\d+)px", tokens)
    }
    assert declared == {
        "--control-lg": 44,
        "--control-md": 40,
        "--control-sm": 36,
        "--control-xs": 32,
        "--control-2xs": 28,
    }, declared

    control_markers = (
        ".ant-btn",
        ".ant-input",
        ".ant-select",
        ".ant-menu-item",
        ".send-button",
        ".segmented-control",
        ".workspace-search",
        ".deliver-mode-button",
        ".permission-button",
        ".workspace-picker",
        ".brand-action",
        ".header-menu",
    )
    offenders: list[str] = []
    for path in sorted(STYLES.glob("*.css")):
        if path.name == "01-theme-tokens.css":
            continue
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"([^{}]+)\{([^{}]*)\}", text):
            selector = " ".join(match.group(1).split())
            if not any(marker in selector for marker in control_markers):
                continue
            if ".workspace-status-dot" in selector:
                continue  # a dot, not a control
            if ".composer" in selector and ".ant-input" in selector:
                # The composer's textarea. Its min-height is the *empty* height
                # and it grows with what is typed -- not a control size, and
                # pinning it to the scale would stop it growing.
                continue
            body = match.group(2)
            literal = re.search(r"(?<!-)(min-)?height:\s*(\d+)px", body)
            if literal:
                line = text[: match.start()].count("\n") + 1
                offenders.append(
                    f"{path.name}:{line} {selector[-48:]} = {literal.group(2)}px"
                )

    assert not offenders, "control heights outside the scale:\n  " + "\n  ".join(offenders)


def test_the_antd_scale_is_the_same_scale() -> None:
    """A control's height must not depend on whether it happens to be an antd one.

    `controlHeight` alone left SM and LG at antd's defaults, so a compact button
    beside a token-sized one disagreed by a step.
    """
    import re

    app = (STYLES.parent / "App.tsx").read_text(encoding="utf-8")

    assert re.search(r"controlHeight:\s*40\b", app)
    assert re.search(r"controlHeightSM:\s*32\b", app)
    assert re.search(r"controlHeightLG:\s*44\b", app)


def test_settings_is_one_page_not_tabs() -> None:
    """Three tabs of 451 / 924 / 744px were three places to re-orient.

    Every switch changed what was on screen, so finding a setting meant
    remembering which tab held it and then scrolling to a different offset. One
    page means one scroll and one reading order; the escape hatch at the bottom
    is collapsed instead of occupying a third of the page.
    """
    settings = (STYLES.parent / "views" / "settings.tsx").read_text(encoding="utf-8")

    assert "settings-tabs" not in settings, "the tab strip is back"
    assert "settingsTab" not in settings, "a panel switch is back"
    assert settings.count('className="settings-grid"') == 1
    # The JSON escape hatch is collapsed, not deleted: its textarea stays
    # mounted so a half-typed edit survives closing the panel.
    assert "Collapse" in settings
    assert "defaultActiveKey" in settings


def test_capabilities_is_a_destination_and_theme_is_not_a_submenu() -> None:
    """Both used to be two clicks deep. 能力 is a view of its own (its two lists
    are taller than every settings panel combined); 主题's three answers are a
    group, because hiding three items made the most-changed setting in the app
    a detour."""
    app = (STYLES.parent / "App.tsx").read_text(encoding="utf-8")
    route = (STYLES.parent / "lib" / "route.ts").read_text(encoding="utf-8")
    shell = (STYLES.parent / "hooks" / "useShell.tsx").read_text(encoding="utf-8")

    assert "'capabilities'" in route, "能力 is not a view"
    assert "view === 'capabilities'" in app
    # The menu entry comes from `navItems`, not written twice in the menu
    # literal -- which is what made the first attempt render 能力 twice.
    assert "{ key: 'capabilities'" in shell
    assert app.count("key: 'capabilities'") == 0
    assert "type: 'group'" in app
    assert "label: '主题'" in app


def test_the_settings_actions_stay_inside_the_scrolling_column() -> None:
    """A viewport-positioned Affix used to missalign at 769–1079px.

    The save bar is now a sticky page header inside the same element that
    scrolls the cards. Its containing block is the column, not the window, so
    there is no calculated viewport inset to drift.
    """
    shell = (STYLES / "15-shell.css").read_text(encoding="utf-8")
    section = shell.split(".workspace-header.is-sticky {")[1][:500]

    assert "position: sticky" in section
    assert "top: 0" in section
    assert "background: var(--bg)" in section
    settings = (VIEWS / "settings.tsx").read_text(encoding="utf-8")
    assert "<PageHeader\n          sticky" in settings
    assert "<Affix" not in settings, "the save bar must not return to viewport positioning"


def test_every_settings_row_uses_one_geometry() -> None:
    """The 模型与频道 card held three row designs at once, and they ended their
    controls at different x positions (measured: switches at 701 and 1165, the
    select at 899, the button at 1097). Three shapes in one card is what "no
    consistency" looks like to a reader.

    Two class names remain (`settings-pref` from the older rows, `settings-row`
    from the channel block) because rewriting four rows of markup is a bigger
    change than the alignment is worth -- so the guard is that *both* are given
    the same geometry: same gap, same control column, same hairline.
    """
    import re

    polish = (STYLES / "16-polish.css").read_text(encoding="utf-8")

    # Both row classes get the same gap and the same control column. Anchor on
    # the rule itself: responsive and sibling selectors also mention these names.
    for cls in (".settings-row", ".settings-pref"):
        match = re.search(rf"(?m)^{re.escape(cls)} \{{\n([^}}]*)\}}", polish)
        assert match, f"{cls} has no shared geometry rule"
        block = match.group(1)
        assert "gap: var(--space-5)" in block, f"{cls} has its own gap"
        assert "min-height: 64px" in block, f"{cls} has its own row height"

    # The control column is what makes the right edges agree. It is declared
    # once for the three row-control classes rather than once per class.
    controls = re.search(r"(?m)^\.settings-pref-control,\n(?:[^}]+)\{([^}]*)\}", polish)
    assert controls and "min-width: 300px" in controls.group(1)
    # ...and the divider is the same token in both, not --border in one and
    # --border-subtle in the other.
    for cls in (".settings-row + .settings-row", ".settings-pref + .settings-pref"):
        divider = polish.split(cls + " {")[1][:120]
        assert "border-top-color: var(--border-subtle)" in divider


def test_a_settings_card_insets_its_content_once() -> None:
    """The provider rows sat at 261..1179 inside a card body of 241..1199, so
    the list was inset an extra 20px and stopped short of everything above it.
    Every card's content now starts and ends on the body's own edges."""
    polish = (STYLES / "16-polish.css").read_text(encoding="utf-8")
    # Anchored on the selector, not on the prose: the comment above it contains
    # an apostrophe and a typographic quote, and a guard that depends on the
    # wording fails when the wording improves.
    # Both rules that target a provider row inside a card body.
    rules = [
        block for block in polish.split("}") if ".provider-row" in block
    ]
    assert any("margin-inline: 0" in block for block in rules)
    assert any("border-color: var(--border-subtle)" in block for block in rules)
    assert any("padding: var(--space-4)" in block for block in rules)


def test_a_settings_row_stacks_below_the_two_column_width() -> None:
    """The control column is 320px. At 390px the row is 316px wide, so the fixed
    column was wider than its row: the text collapsed to zero and the control
    only stayed visible because flex happened to wrap it. Between 640 and 900px
    it breaks visibly -- wide enough not to wrap, too narrow for both columns.
    """
    polish = (STYLES / "16-polish.css").read_text(encoding="utf-8")

    assert "@media (max-width: 720px)" in polish
    section = polish.split("@media (max-width: 720px)")[1][:1800]
    assert ".settings-pref," in section and ".settings-row {" in section
    assert "flex-direction: column" in section
    assert "min-width: 0" in section, "the fixed control column was not released"


def test_the_composer_is_wider_than_the_transcript() -> None:
    """The box you type in is wider than the column you read, on purpose: it is
    the one thing on the page you put something *into*, and a box that frames
    the conversation reads as the place to type.

    Measured: 900 vs 820, so it overhangs 40px on each side. The cap lives on
    `.composer-stage`, not `.composer` -- setting `.composer { width }` changed
    nothing, because the grid track was already 820.
    """
    polish = (STYLES / "16-polish.css").read_text(encoding="utf-8")

    assert "--chat-column: 820px" in polish
    assert "--chat-column-wide: 900px" in polish
    section = polish.split(".composer-stage {")[1][:300]
    assert "width: min(var(--chat-column-wide), 100%)" in section
    # The notices stay on the narrow column: a notice as wide as the box reads
    # as part of the box.
    assert ".message-queue-banner," in section


def test_the_board_is_a_page_and_the_bar_carries_the_glance() -> None:
    """The board was a 400px drawer over the conversation: it covered the
    composer, and its rows had to be shortened to fit one narrow column.

    A page gives it the reading width every other page has. What the bar keeps
    is the glance -- how much is running, waiting, queued -- because most of the
    time the question is a look, not a visit.
    """
    route = (STYLES.parent / "lib" / "route.ts").read_text(encoding="utf-8")
    app = (STYLES.parent / "App.tsx").read_text(encoding="utf-8")
    panel = (STYLES.parent / "views" / "status_panel.tsx").read_text(encoding="utf-8")

    assert "'board'" in route, "看板 is not a view"
    assert "view === 'board'" in app
    assert "renderStatusPanel" in app
    # No drawer left: a panel that covers the composer is not where you read a
    # list.
    assert "board-drawer" not in app
    assert "Drawer" not in app.split("from 'antd'")[0]
    # Idle is a state, not an absence -- a strip that vanishes reads as broken.
    assert "is-idle" in panel


def test_the_user_bubble_is_a_tint_not_a_fill() -> None:
    """The user's own message used to be a violet gradient with white text, on
    the argument that it needed a voice beside a grey page.

    The argument was wrong in one way that only shows in a long conversation: it
    made the thing you already know the loudest object on the screen. Your own
    message is a receipt; the answer is what you came for, and it was the plain
    one. The bubble is a tint now, and the speaker change is carried by shape.

    The gradient had been written into three files (03, 09, 10) -- editing one
    changed nothing, which is how this was found. So the guard is that it exists
    nowhere, and that the colour lives in exactly one place.
    """
    for name in ("03-chat.css", "09-search-workspace.css", "10-secondary-glass.css"):
        css = (STYLES / name).read_text(encoding="utf-8")
        bubble_rules = [
            block for block in css.split("}") if ".bubble-user" in block
        ]
        joined = "}".join(bubble_rules)
        assert "linear-gradient(135deg" not in joined, f"{name} still paints the bubble"

    tokens = (STYLES / "01-theme-tokens.css").read_text(encoding="utf-8")
    assert tokens.count("--user-bubble:") == 2, "one per theme, and no more"
    # The assistant's side has no bubble at all -- it sits on the page.
    chat = (STYLES / "03-chat.css").read_text(encoding="utf-8")
    assistant = chat.split(".bubble-assistant {")[1][:300]
    assert "var(--assistant-bubble)" in assistant
    assert "border: none" in assistant


def test_the_accent_is_blue_and_the_bubble_tint_follows_it() -> None:
    """Violet read as decoration once the bubble stopped using it; blue reads as
    interaction, which is what is left for the accent to mean."""
    tokens = (STYLES / "01-theme-tokens.css").read_text(encoding="utf-8")

    assert "--accent: #a4c2f4" in tokens, "dark accent"
    assert "--accent: #245bce" in tokens, "light accent"


def test_the_chat_font_size_is_one_token_read_by_every_message_rule() -> None:
    """The size had a copy in 03-chat.css and another in 09-search-workspace.css,
    so changing the setting moved the token and left every message at 14px --
    the same duplication as the bubble colour."""
    tokens = (STYLES / "01-theme-tokens.css").read_text(encoding="utf-8")
    assert "--chat-font-size: 14px" in tokens

    for name in ("03-chat.css", "09-search-workspace.css"):
        css = (STYLES / name).read_text(encoding="utf-8")
        assert "font-size: var(--chat-font-size)" in css, f"{name} does not read the token"

    # And the setting applies it on `html`, not on `#root`: the token is read by
    # stylesheets that match outside the React tree.
    lib = (STYLES.parent / "lib" / "chatFont.ts").read_text(encoding="utf-8")
    assert "document.documentElement.style.setProperty" in lib


def test_the_palette_is_defined_in_exactly_one_file() -> None:
    """The file named theme-tokens described a theme nobody saw.

    10-secondary-glass.css redefined every colour token (--bg, --surface,
    --border, --primary, --shadow) and, loading later, won. Measured on the running
    app: --bg was #101112 from there while 01-theme-tokens.css said #0e0e0f. Every
    palette edit to the file whose name says "tokens" was dead -- the kind of thing
    you find by measuring and never by reading.

    One palette, in the file that owns it.
    """
    tokens = (STYLES / "01-theme-tokens.css").read_text(encoding="utf-8")
    dark = tokens.split("html[data-theme='light']")[0]
    light = tokens.split("html[data-theme='light']")[1]
    assert "--bg: #0f1115" in dark, "dark bg"
    assert "--bg: #f5f6f8" in light, "light bg"

    # No other partial may redefine a palette token. A themed composition can
    # still override one at a narrower selector -- that is a deliberate act, not
    # a second palette.
    palette = ("--bg:", "--bg-soft:", "--surface:", "--surface-raised:",
               "--surface-hover:", "--border:", "--border-strong:", "--primary:")
    for css_file in STYLES.glob("*.css"):
        if css_file.name == "01-theme-tokens.css":
            continue
        text = css_file.read_text(encoding="utf-8")
        # Only look inside :root blocks -- a component rule setting --border on
        # itself is scoped and harmless.
        for block in text.split(":root")[1:]:
            head = block.split("}")[0]
            for token in palette:
                assert token not in head, (
                    f"{css_file.name} redefines {token} in :root; "
                    "the palette belongs to 01-theme-tokens.css"
                )


def test_no_stylesheet_targets_a_class_the_app_never_renders() -> None:
    """Twelve rules styled `.app-header`; the element is `.app-topbar`.

    Dead CSS is not merely wasted bytes -- it is *misleading*: a reader tuning the
    top bar finds `.app-header { height: 64px }` and changes it, and nothing
    happens. That is the same trap the palette had, and it is why this is a guard
    rather than a cleanup.
    """
    dead = ["app-header", "app-sider", "app-main", "board-drawer"]
    for name in dead:
        for css_file in STYLES.glob("*.css"):
            text = css_file.read_text(encoding="utf-8")
            assert f".{name} " not in text and f".{name}{{" not in text.replace(" ", "") \
                and f".{name}," not in text, f"{css_file.name} still styles .{name}"


def test_the_topbar_height_has_one_source() -> None:
    """Three partials each subtracted their own number from 100vh (64, 58, 68) and
    only the last one loaded took effect -- so which page had the right height was
    a fact about import order. The token is the source; a media query that shrinks
    the bar changes the token, not just the height.
    """
    shell = (STYLES / "15-shell.css").read_text(encoding="utf-8")
    assert "--topbar-height: 60px" in shell
    assert "height: calc(100vh - var(--topbar-height))" in shell

    for css_file in STYLES.glob("*.css"):
        if css_file.name == "15-shell.css":
            continue
        text = css_file.read_text(encoding="utf-8")
        assert "calc(100vh - 64px)" not in text, f"{css_file.name} hardcodes the bar height"
        assert "calc(100vh - 58px)" not in text, f"{css_file.name} hardcodes the bar height"
        assert "calc(100vh - 68px)" not in text, f"{css_file.name} hardcodes the bar height"


def test_the_conversation_rail_sits_beside_the_column_it_navigates() -> None:
    """It was `left: 12px` in a full-width wrapper while the transcript is centred
    at 310px -- a 272px gap, measured.

    A control that far from what it controls does not read as navigation; the marks
    looked like stray characters at the edge of the page. The inset is derived from
    the same column token the transcript uses, so it follows the column.
    """
    css = (STYLES / "12-sessions-scheduler.css").read_text(encoding="utf-8")
    section = css.split(".conversation-indicator {")[1][:600]

    assert "left: max(4px, calc(" in section
    assert "var(--chat-column)" in section


def test_the_composer_is_defined_once() -> None:
    """Five partials each had a full `.composer { ... }` block.

    Measured before merging: width 900, padding 0, radius 16, a 1px border, a
    `--surface` background, no backdrop filter, and a shadow from
    12-sessions-scheduler. Tuning the box meant finding which of five files won,
    and the four losers were dead weight that read as authoritative.

    One definition, in the file named after the component.
    """
    owners = []
    for css_file in STYLES.glob("*.css"):
        text = css_file.read_text(encoding="utf-8")
        if "\n.composer {\n" in text:
            owners.append(css_file.name)

    assert owners == ["04-composer.css"], f"the composer is defined in {owners}"


def test_the_assistant_answer_has_one_bubble_decision() -> None:
    """Three files argued about whether the answer sits in a box: 03 said no,
    10 said yes with a raised surface and a blur, 11 said no again.

    Whichever loaded last won, so the answer was half-boxed at some window sizes
    and not others. It has no bubble -- the transcript is the reading surface --
    and that is said in one place.
    """
    for css_file in STYLES.glob("*.css"):
        if css_file.name == "11-conversation-composer.css":
            continue
        text = css_file.read_text(encoding="utf-8")
        if "\n.bubble-assistant {\n" not in text:
            continue
        block = text.split("\n.bubble-assistant {\n")[1].split("}")[0]
        # 03-chat.css and 11 both say "transparent, no border"; anything else is
        # a fourth opinion.
        assert "background: transparent" in block or "var(--assistant-bubble)" in block, (
            f"{css_file.name} gives the answer a surface again"
        )


def test_the_send_button_is_defined_once() -> None:
    """Five generations were stacked across five partials.

    Width went 70 -> 64 -> 78 -> 32 -> 34, radius 7 -> 8 -> 13 -> 8 -> 9 -> 12,
    background `--primary` -> `--text` -> an accent gradient. A reader tuning the
    most-pressed control in the app found six numbers per property and no way to
    tell which was live.

    One definition, in 04-composer.css.
    """
    owners = [
        f.name for f in STYLES.glob("*.css")
        if "\n.send-button {\n" in f.read_text(encoding="utf-8")
    ]
    assert owners == ["04-composer.css"], f"the send button is defined in {owners}"


def test_the_composer_footer_is_defined_once() -> None:
    """Four partials defined this row with four min-heights (38, 34, 38, 44) and
    three paddings; the last one loaded won."""
    owners = [
        f.name for f in STYLES.glob("*.css")
        if "\n.composer-footer {\n" in f.read_text(encoding="utf-8")
    ]
    assert owners == ["04-composer.css"], f"the footer is defined in {owners}"


def test_the_transcript_renders_gfm_tables() -> None:
    """A table used to arrive as a paragraph of pipe characters.

    The renderer was 92 lines of `String.replace` that understood fenced code,
    inline code, links, headings and `- ` lists -- and nothing else. A GFM table
    is not an exotic format; it is in the specification, and the model emits them
    whenever it compares things. What a reader saw was `| 工具 | 用途 |` and a row
    of dashes underneath.

    Markdown is a specification, not a format to re-derive. `marked` parses; the
    parts that are ours (the code-block card, session-scoped image URLs, links
    that leave the app) are renderer overrides.
    """
    lib = (STYLES.parent / "lib" / "markdown.ts").read_text(encoding="utf-8")

    assert "from 'marked'" in lib, "the renderer must parse, not pattern-match"
    # The three things a generic parser cannot know, still handled here.
    assert "markdownMediaHref" in lib, "images need the session and its token"
    assert 'target="_blank"' in lib, "links leave the app"
    assert "code-block" in lib, "code blocks keep the transcript's own card"

    # A table cannot scroll itself, so it is wrapped.
    assert "md-table-wrap" in lib
    css = (STYLES / "03-chat.css").read_text(encoding="utf-8")
    assert ".markdown .md-table-wrap" in css
    assert "overflow-x: auto" in css


def test_a_hover_card_does_not_cover_the_answer() -> None:
    """The rail's preview card sat on top of the text it described.

    It was `left: 40px` -- to the right of a 26px rail -- while the transcript
    column begins at 310px: a 340px card starting 40px in covered the answer.
    Seen in a screenshot, the card lay across a table.

    The rail sits at the transcript's left edge, so the room is on its left. The
    card is right-aligned to the rail and grows leftwards.
    """
    css = (STYLES / "12-sessions-scheduler.css").read_text(encoding="utf-8")
    section = css.split(".conversation-summary {")[1][:1200]

    assert "right: 40px" in section, "the card grows leftwards"
    assert "left: 40px" not in section, "the card must not start to the right of the rail"
    assert "transform-origin: right center" in section


def test_the_corner_scale_is_four_steps_and_the_stylesheets_use_it() -> None:
    """There was a `--radius-surface` token and 14 different literal radii.

    A token nobody reads is documentation, not a scale. The differences between 8
    and 10, or 12 and 14, are not perceptible; having all of them IS -- two cards
    side by side then disagree about how round a card is, and a reader cannot
    name the problem but sees it.
    """
    tokens = (STYLES / "01-theme-tokens.css").read_text(encoding="utf-8")
    for name in ("--radius-pill", "--radius-chip", "--radius-control",
                 "--radius-surface", "--radius-shell"):
        assert name in tokens, f"{name} missing from the scale"

    # The near-miss values must not come back as literals.
    for css_file in STYLES.glob("*.css"):
        if css_file.name == "01-theme-tokens.css":
            continue
        text = css_file.read_text(encoding="utf-8")
        for value in (4, 5, 7, 8, 9, 11, 14):
            assert f"border-radius: {value}px" not in text, (
                f"{css_file.name} uses border-radius: {value}px; "
                "the scale has no such step"
            )
        assert "border-radius: 50%" not in text, (
            f"{css_file.name} uses 50% where --radius-pill is the scale's name for it"
        )


def test_the_conversation_rail_keeps_its_distance_from_the_text() -> None:
    """The rail is a column of marks beside the transcript, not part of it.

    It has been wrong in both directions. Originally `left: 12px` in a full-width
    wrapper while the transcript is centred at 310px -- a 272px gap, far enough
    that the marks read as stray characters at the window edge. Then a first fix
    derived the inset from the column token and landed at 8px, which is worse: at
    that distance the marks sit against the first character of every line and read
    as punctuation that fell out of the paragraph.

    Measured at 26/34/42px: 42 is the first where the rail reads as its own
    column. The value is an offset from the column token, so it follows the column
    when the window resizes.
    """
    css = (STYLES / "12-sessions-scheduler.css").read_text(encoding="utf-8")
    section = css.split(".conversation-indicator {")[1][:600]

    assert "/ 2 - 68px" in section, "the rail sits 42px left of the transcript"
    # And the marks are marks, not specks.
    assert "var(--marker-width, 14px)" in section or "var(--marker-width, 14px)" in css
    chat = (STYLES.parent / "views" / "chat.tsx").read_text(encoding="utf-8")
    assert "? 14 : Math.max(14, 30" in chat, "the rest width is 14, not 11"



def test_every_workspace_view_uses_the_shared_page_frame() -> None:
    """The pages used to be 920, 960 and 1080px wide with five padding rules.

    One container owns width and inset; a view chooses only its contents.
    """
    for name in ("board", "memory", "automation", "extensions", "settings"):
        source = (VIEWS / f"{name}.tsx").read_text(encoding="utf-8")
        assert "<PageContainer>" in source, f"{name} bypasses the shared page frame"
        assert "<PageHeader" in source, f"{name} has no shared page header"

    shell = (STYLES / "15-shell.css").read_text(encoding="utf-8")
    assert shell.count("\n.page-view {") == 1
    assert shell.count("\n.page-container {") == 1
    assert "--topbar-height: 108px" in shell, "the mobile two-row bar changes the same token"


def test_workspace_navigation_has_one_source_and_no_sidebar() -> None:
    """A destination must not be present in the bar and absent from the menu.

    The old header listed 自动化/看板 as buttons and 记忆/设置 in a dropdown;
    the new bar renders one list, and the palette consumes that same list.
    """
    app = (STYLES.parent / "App.tsx").read_text(encoding="utf-8")
    shell = (STYLES.parent / "hooks" / "useShell.tsx").read_text(encoding="utf-8")
    nav = (STYLES.parent / "components" / "PageContainer.tsx").read_text(encoding="utf-8")

    assert "items={navItems}" in app
    assert "const navItems = [" in shell
    assert "...navItems.map" in shell, "the palette must consume the same destinations"
    assert "key: 'board'" in shell and "key: 'settings'" in shell
    assert "items.map" in nav
    assert "aria-label={label}" in nav and "title={label}" in nav
    assert ".app-sider" not in app
    assert "<Sider" not in app
    assert "header-board" not in app and "header-schedules" not in app


def test_workspace_breakpoints_release_the_fixed_control_column() -> None:
    """The settings control column cannot be wider than a phone's row."""
    polish = (STYLES / "16-polish.css").read_text(encoding="utf-8")
    mobile = polish.split("@media (max-width: 720px)")[1][:1800]
    assert ".settings-pref-control," in mobile
    assert "min-width: 0" in mobile
    assert ".capability-grid" in mobile

    # Capability cards are a real grid, not antd Row's negative gutters.
    assert ".capability-grid {" in polish
    assert "repeat(auto-fill, minmax(280px, 1fr))" in polish
    extensions = (VIEWS / "extensions.tsx").read_text(encoding="utf-8")
    assert "<Row" not in extensions and "<Col" not in extensions



def test_plugin_pages_have_one_back_affordance_and_one_title() -> None:
    """The shell names the plugin page; the body must not repeat the header."""
    app = (STYLES.parent / "App.tsx").read_text(encoding="utf-8")
    plugin = (VIEWS / "plugin_page.tsx").read_text(encoding="utf-8")

    assert app.count('className="topbar-back"') == 1
    assert "onClick={() => openPage(null)}" in app
    assert "plugin-page-head" not in plugin
    assert "ArrowLeftOutlined" not in plugin


def test_mobile_sticky_settings_header_compresses_to_the_actions() -> None:
    """A 140px sticky header consumes a sixth of a phone's screen.

    The page title and explanation remain in normal flow; the pinned state is
    the action row only, because the top bar already names the page.
    """
    polish = (STYLES / "16-polish.css").read_text(encoding="utf-8")
    mobile = polish.split("@media (max-width: 720px)")[1][:2200]
    sticky = mobile.split(".workspace-header.is-sticky {")[1]
    assert ".workspace-header-description" in sticky
    assert "display: none" in sticky
    assert "flex-wrap: nowrap" in sticky



def test_mobile_navigation_is_a_full_row_of_the_topbar() -> None:
    """At 390px the five destinations were trapped in a 179px action group.

    The mobile bar exposes .header-right's children into a two-row grid, and
    the navigation occupies the whole second row with its Chinese labels.
    """
    shell = (STYLES / "15-shell.css").read_text(encoding="utf-8")
    mobile = shell.split("@media (max-width: 720px)")[1]
    assert "grid-template-columns: minmax(0, 1fr) auto" in mobile
    assert ".header-right { display: contents; }" in mobile
    assert "grid-column: 1 / -1;" in mobile
    assert "grid-row: 2;" in mobile
    assert ".workspace-nav button span { display: inline; }" in mobile
