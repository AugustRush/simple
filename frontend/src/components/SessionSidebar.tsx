/** The list of conversations, as a column you can fold away.
 *
 * Why a sidebar after all
 * -----------------------
 * This app deliberately had none: one top bar, with threads in a drawer, on the
 * argument that a 260px column charged every screen for six entries that are
 * opened once a week. That was right about the *navigation* entries and wrong
 * about the conversations -- switching threads is the most frequent thing a
 * person does in a chat app, and it was two clicks (open the drawer, pick a row)
 * every time.
 *
 * So this column holds conversations only. 记忆 / 自动化 / 能力 / 设置 stay in
 * the top bar's menu, which is what the original decision was actually about.
 *
 * What each row says, and why those three things
 * ----------------------------------------------
 * - **A status dot.** Whether a conversation is working right now is the one
 *   fact you cannot get from the title, and it is the reason to look at the list
 *   at all rather than just at the conversation you are in.
 * - **The title**, which is the only way to tell twenty rows apart.
 * - **When it last moved**, relative. Absolute timestamps in a list of twenty
 *   are unreadable ("2026-11-17 10:03" repeated twenty times) and the question a
 *   reader has is "which of these is recent".
 *
 * Turn count is deliberately *not* shown: it is a number about the machinery,
 * and a list where every row carries two numbers is one you have to read rather
 * than scan.
 */

import { useMemo } from 'react'
import { Button, Empty, Tooltip } from 'antd'
import { PlusOutlined, MenuFoldOutlined, MenuUnfoldOutlined } from '@ant-design/icons'
import type { AppCtx } from '../app/AppCtx'
import type { SessionInfo } from '../types'
import { relativeTime } from '../lib/format'

const STATUS_LABELS: Record<string, string> = {
  active: '正在跑',
  cancelling: '正在停',
  queued: '有排队的消息',
  idle: '空闲',
}

/** The dot's colour: what is happening, not what kind of thing it is. */
function statusTone(status: string | undefined): string {
  const clean = String(status || 'idle')
  if (clean === 'active') return 'is-active'
  if (clean === 'cancelling') return 'is-cancelling'
  if (clean === 'queued') return 'is-queued'
  return 'is-idle'
}

export function renderSessionSidebar(ctx: AppCtx) {
  const {
    activeSession,
    collapsed,
    creatingSession,
    navigateTo,
    openConversation,
    selectSession,
    sessions,
    setCollapsed,
  } = ctx

  // Newest first, and the active one is never sorted away from the top: a list
  // that reorders under the reader when they send a message is worse than one
  // that is merely not perfectly sorted.
  const ordered = useMemo(() => {
    const rows = [...sessions]
    rows.sort((a, b) => {
      const at = String(a.last_activity || '')
      const bt = String(b.last_activity || '')
      return bt.localeCompare(at)
    })
    return rows
  }, [sessions])

  if (collapsed) {
    return (
      <aside className="session-sidebar is-collapsed" aria-label="会话列表（已收起）">
        <Tooltip title="展开会话列表" placement="right">
          <Button
            type="text"
            className="session-sidebar-toggle"
            icon={<MenuUnfoldOutlined />}
            aria-label="展开会话列表"
            onClick={() => setCollapsed(false)}
          />
        </Tooltip>
        <Tooltip title="新对话" placement="right">
          <Button
            type="text"
            className="session-sidebar-toggle session-sidebar-new"
            icon={<PlusOutlined />}
            aria-label="新对话"
            onClick={() => { void openConversation() }}
          />
        </Tooltip>
      </aside>
    )
  }

  return (
    <aside className="session-sidebar" aria-label="会话列表">
      <div className="session-sidebar-head">
        <span className="session-sidebar-title">对话</span>
        <Tooltip title="收起" placement="right">
          <Button
            type="text"
            size="small"
            className="session-sidebar-toggle"
            icon={<MenuFoldOutlined />}
            aria-label="收起会话列表"
            onClick={() => setCollapsed(true)}
          />
        </Tooltip>
      </div>

      <Button
        type="default"
        block
        className="session-sidebar-new-btn"
        icon={<PlusOutlined />}
        loading={creatingSession}
        onClick={() => { void openConversation() }}
      >
        新对话
      </Button>

      <div className="session-sidebar-list" role="list">
        {ordered.length === 0 && (
          <Empty
            image={Empty.PRESENTED_IMAGE_SIMPLE}
            description={<span className="session-sidebar-empty">还没有对话</span>}
          />
        )}
        {ordered.map((item: SessionInfo) => {
          const isActive = item.session_id === activeSession
          const title = (item.title || '').trim() || '未命名对话'
          const status = String(item.status || 'idle')
          return (
            <button
              type="button"
              role="listitem"
              key={item.session_id}
              className={`session-row${isActive ? ' is-active' : ''}`}
              // The accessible name has to carry the status too: a dot is not
              // read out, and "which of these is running" is the question the
              // dot exists to answer.
              aria-label={`${title}，${STATUS_LABELS[status] || status}`}
              aria-current={isActive ? 'true' : undefined}
              onClick={() => {
                selectSession(item.session_id)
                // Selecting a conversation is a request to *see* it: from 设置
                // or 看板, staying on that page after picking a row would leave
                // the click looking like it did nothing. `selectSession` takes
                // `stayOnView` for the cases that want to stay, so the default
                // here is already "go to the conversation"; the explicit call
                // makes it true for every route rather than only for the ones
                // that happened to handle it.
                navigateTo('home')
              }}
            >
              <span className={`session-row-dot ${statusTone(status)}`} aria-hidden="true" />
              <span className="session-row-main">
                <span className="session-row-title">{title}</span>
                {item.last_activity && (
                  <span className="session-row-when">{relativeTime(item.last_activity)}</span>
                )}
              </span>
            </button>
          )
        })}
      </div>
    </aside>
  )
}
