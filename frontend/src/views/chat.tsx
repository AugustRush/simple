/** The chat view. Rendered by the App container from its context object. */

import type { AppCtx } from '../app/AppCtx'
import { ApprovalBar } from '../components/ApprovalBar'
import { MessageList } from '../components/MessageList'
import { TASK_STATUS_LABELS } from '../constants'
import { compactWorkspacePath, formatTokens, truncate } from '../lib/format'
import { fileHref } from '../lib/media'
import {
  ApiOutlined,
  ArrowDownOutlined,
  ArrowUpOutlined,
  CheckCircleFilled,
  ClockCircleOutlined,
  CodeOutlined,
  CloseOutlined,
  FileTextOutlined,
  FolderOpenOutlined,
  PaperClipOutlined,
  RobotOutlined,
  SafetyCertificateOutlined,
  StopOutlined,
} from '@ant-design/icons'
import { Avatar, Button, Dropdown, Input, Select, Tooltip } from 'antd'
import React from 'react'

const { TextArea } = Input

export function renderChat(ctx: AppCtx) {
  const { activateTurnIndex, activeSession, activity, attachApprovalCommand, awayFromLatest, canRewind, editLastTurn, regenerateLastTurn, chatScrollRef, commandIndex, commandItemRefs, composerRef, composerSendable, confirmDetailOpen, confirmOverflowing, confirmRemaining, confirmReq, continueTask, conversationGap, conversationMarkerRefs, conversationRailRef, conversationTurns, copyMessage, creatingSession, currentModel, deliverMode, deliverModeLabel, dismissConfirm, dismissTaskGuidance, expandedTraces, fileDragActive, fileInputRef, filteredCommands, handleChatDragLeave, handleChatDragOver, handleChatDrop, handleChatScroll, handleComposerKeyDown, handleComposerPaste, handleFilesSelected, handleModelChange, handleRailMouseMove, hasMoreHistory, hoveredTurn, hoveredTurnIndex, inlineCommandEmpty, inlineCommandOpen, input, interrupting, isStreaming, jumpToLatest, keepTurnSummary, loadEarlierMessages, loadingHistory, messages, modelOptions, modelSelectPlaceholder, modelSelectWidth, pendingAttachments, permissionLabel, permissionLevel, pickWorkspace, queueView, resolvedComposerText, sandboxMode, scheduleHideTurnSummary, sendConfirm, sendMessage, sendShortcutLabel, sessionState, sessionUsage, setCommandDismissed, setCommandIndex, setCommandIndexPinned, setConfirmDetailOpen, setDeliverMode, setInput, setPendingAttachments, stopStreaming, taskGuidanceVisible, toggleTraceExpanded, token, turnRefs, turnVersions, switchTurnVersion, switchingVersion, updateMessage, updateSessionPermissions, withdrawQueuedMessages } = ctx


  return (
    <div
      className={`chat-view ${fileDragActive ? 'file-drag-active' : ''}`}
      onDragOver={handleChatDragOver}
      onDragLeave={handleChatDragLeave}
      onDrop={handleChatDrop}
    >
      {fileDragActive && (
        <div className="chat-drop-hint" aria-hidden="true">
          <PaperClipOutlined />
          <span>松开即可添加为附件</span>
        </div>
      )}
      {/* .chat-scroll-area spans only the message pane, so the conversation
       * rail is bounded by the composer in pure CSS — no JS height tracking
       * needed when banners or the composer resize. */}
      <div className="chat-scroll-area">
      {conversationTurns.length > 1 && (
        <div
          className="conversation-indicator"
          ref={conversationRailRef}
          aria-label="对话历史"
          onMouseEnter={keepTurnSummary}
          onMouseLeave={scheduleHideTurnSummary}
        >
          <div
            className="conversation-rail"
            role="list"
            style={{ '--conversation-gap': `${conversationGap}px` } as React.CSSProperties}
          >
            <div className="conversation-rail-hitbox" onMouseMove={handleRailMouseMove} onMouseLeave={scheduleHideTurnSummary} />
            {conversationTurns.map((item, index) => (
              <button
                type="button"
                key={item.id}
                ref={element => {
                  // Delete on unmount (React 18 passes null) so refs for
                  // removed turns don't accumulate forever.
                  if (element) conversationMarkerRefs.current[item.id] = element
                  else delete conversationMarkerRefs.current[item.id]
                }}
                className={`conversation-marker ${hoveredTurn?.id === item.id ? 'active' : ''}`}
                style={{
                  // The rail's marks grow as the pointer approaches the one it
                  // would jump to: a 14px mark at rest, up to 30px beside the
                  // hovered turn. The rest width used to be 11, which at 7px
                  // intervals read as punctuation rather than as a scale -- see
                  // `.conversation-marker-line` in 12-sessions-scheduler.css.
                  '--marker-width': `${hoveredTurnIndex === null || Math.abs(index - hoveredTurnIndex) > 5 ? 14 : Math.max(14, 30 - Math.abs(index - hoveredTurnIndex) * 4)}px`,
                } as React.CSSProperties}
                aria-label={`第 ${index + 1} 轮：${truncate(item.content || '附件', 40)}`}
                onMouseEnter={() => activateTurnIndex(index)}
                onFocus={() => activateTurnIndex(index)}
                onClick={() => turnRefs.current[item.id]?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
              >
                <span className="conversation-marker-line" />
              </button>
            ))}
          </div>
          {hoveredTurn && (() => {
            const item = conversationTurns.find(turn => turn.id === hoveredTurn.id)
            if (!item) return null
            const lines = (item.content || '附件').split(/\n+/).map(line => line.trim()).filter(Boolean)
            return (
              <div
                className="conversation-summary"
                style={{ top: hoveredTurn.top }}
                onMouseEnter={keepTurnSummary}
                onMouseLeave={scheduleHideTurnSummary}
              >
                <strong>{truncate(lines[0] || '附件', 52)}</strong>
                {lines.slice(1, 3).map((line, lineIndex) => <span key={`${item.id}-${lineIndex}`}>{truncate(line, 68)}</span>)}
                <small>第 {conversationTurns.findIndex(turn => turn.id === item.id) + 1} 轮 · 点击定位</small>
              </div>
            )
          })()}
        </div>
      )}
      <div
        className="chat-scroll"
        ref={chatScrollRef}
        onScroll={handleChatScroll}
      >
        <div className="chat-inner">
          {/* Reaching the beginning of a long conversation is a click, not an
              assumption: the server pages by sequence, so what is behind this
              window is reachable rather than simply absent. */}
          {hasMoreHistory && (
            <div className="chat-history-earlier">
              <Button
                size="small"
                icon={<ClockCircleOutlined rotate={180} />}
                loading={loadingHistory}
                onClick={() => { void loadEarlierMessages() }}
              >
                加载更早的消息
              </Button>
            </div>
          )}
          {messages.length === 0 ? (
            /* A thread with nothing in it. Not a second welcome screen: the
               landing page is where the app introduces itself, and a hero here
               repeated it one click inside a thread the reader had already
               chosen. This says the one thing that is true of an empty thread. */
            <div className="chat-empty chat-empty-bare">
              <p>还没有消息。说一句话，它就动起来。</p>
            </div>
          ) : (
            <>
              <MessageList
                messages={messages}
                activeSession={activeSession}
                token={token}
                expandedTraces={expandedTraces}
                turnRefs={turnRefs}
                updateMessage={updateMessage}
                copyMessage={copyMessage}
                toggleTraceExpanded={toggleTraceExpanded}
                canRewind={canRewind}
                onEditLast={editLastTurn}
                onRegenerateLast={regenerateLastTurn}
                turnVersions={turnVersions}
                onSwitchVersion={branchId => void switchTurnVersion(conversationTurns.length, branchId)}
                switchingVersion={switchingVersion}
              />
              {isStreaming && !messages.some(item => item.streaming) && (
                <div className="message-row message-row-assistant">
                  <Avatar className="message-avatar assistant" icon={<RobotOutlined />} />
                  <div className="message-stack">
                    <div className="message-meta">
                      <span className="message-author">Simple Agent</span>
                      <span className="message-streaming">
                        正在生成…
                      </span>
                    </div>
                    <div className="bubble bubble-assistant">
                      <span className="typing-dots" aria-label="正在输入">
                        <i /><i /><i />
                      </span>
                    </div>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
      {awayFromLatest && messages.length > 0 && (
        <button type="button" className="chat-jump-latest" onClick={jumpToLatest}>
          <ArrowDownOutlined />
          {isStreaming ? '回到正在生成的回复' : '回到最新'}
        </button>
      )}
      </div>

      <div className="composer-wrap">
        {queueView.length > 0 && (
          <div className="message-queue-banner">
            <div className="message-queue-head">
              <span className="message-queue-dot" />
              {/* The header counts, the rows say which. "按顺序处理" was true
                  but uninformative: an interjection is read by the turn running
                  now, a deferred message becomes its own turn afterwards, and
                  a person waiting on an answer needs to know which of the two
                  they just asked for. */}
              <span>
                {(() => {
                  const folded = queueView.filter(item => item.kind === 'interjection').length
                  const deferred = queueView.length - folded
                  if (folded && deferred) return `${folded} 条插话 · ${deferred} 条等本轮结束`
                  if (deferred) return `${deferred} 条消息等本轮结束后发送`
                  return `${folded} 条插话待本轮读到`
                })()}
              </span>
              {queueView.some(item => item.withdrawable) && (
                <button
                  type="button"
                  onClick={() => {
                    void withdrawQueuedMessages(
                      queueView.filter(item => item.withdrawable).map(item => item.id),
                    )
                  }}
                >
                  全部撤回
                </button>
              )}
            </div>
            <ul className="message-queue-list">
              {queueView.map((item, index) => (
                <li key={item.id || `queued-${index}`}>
                  <span className={`message-queue-kind is-${item.kind}`}>
                    {item.kind === 'interjection' ? '插话' : '排队'}
                  </span>
                  <span className="message-queue-text">
                    {truncate(item.text, 60) || '（无文字内容）'}
                  </span>
                  {item.withdrawable ? (
                    <button
                      type="button"
                      onClick={() => { void withdrawQueuedMessages([item.id]) }}
                    >
                      撤回
                    </button>
                  ) : (
                    <span className="message-queue-pending">发送中…</span>
                  )}
                </li>
              ))}
            </ul>
          </div>
        )}
        {/* Work recorded while a turn was running. Shown because a message that
            vanishes into a queue with no visible effect reads as being ignored
            -- and the promise being made ("recorded, will do it after this") is
            one the person has to be able to see. */}
        {Number(sessionState?.parked?.count || 0) > 0 && (
          <div className="parked-strip" role="status">
            <span className="parked-strip-label">
              记下了 {sessionState?.parked?.count} 件事，做完手头这个就办
            </span>
            <ul className="parked-strip-list">
              {(sessionState?.parked?.items || []).map((item: any) => (
                <li key={item.id}>
                  <span className="parked-strip-text">{truncate(item.text, 48)}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
        {taskGuidanceVisible && sessionState?.task?.active_goal && (
          // The rule itself -- recorded status, the server's snapshot, the
          // frames narrated since, this prompt already answered -- lives in the
          // hook, next to the state it reads. Rendering it here as a second
          // condition is how the card came to offer 继续任务 over a session the
          // agent was still working in.
          <div className="task-guidance-card">
            <div className="task-guidance-head">
              <span className="task-guidance-label">当前任务</span>
              {sessionState.task.status && (
                <span className="task-guidance-status">
                  {TASK_STATUS_LABELS[String(sessionState.task.status).toLowerCase()]
                    || sessionState.task.status}
                </span>
              )}
            </div>
            <strong>{truncate(sessionState.task.active_goal, 140)}</strong>
            {sessionState.task.progress && (
              <span>{truncate(sessionState.task.progress, 180)}</span>
            )}
            <div className="task-guidance-next">
              {/* ``next_action`` is the sentence the *model* is given
                  ("Recover from the last error and continue the active goal
                  if the user's next message is related.").  It used to be
                  printed here as 下一步, which put an English instruction to
                  the agent in front of the person.  What the person needs is
                  the state of the attempt, not the agent's next move. */}
              <span>上一轮没有完成。可以接着做，也可以让它不再提示。</span>
              <div className="task-guidance-actions">
                <Button
                  type="text"
                  size="small"
                  onClick={continueTask}
                >
                  继续任务
                </Button>
                <Button
                  type="text"
                  size="small"
                  onClick={dismissTaskGuidance}
                >
                  不再提示
                </Button>
              </div>
            </div>
          </div>
        )}
        {activity && (
          <div
            className={`composer-activity ${interrupting ? 'is-interrupting' : ''}`}
            role="status"
            aria-live="polite"
          >
            <span className="composer-activity-dot" />
            <span>{activity}</span>
          </div>
        )}
        {/* While an approval is pending, its bar covers the composer instead
            of stacking above it: the turn is waiting on a decision, not on
            the next message, so the input reads as unavailable rather than
            offering a box that is not the thing to answer.

            The cover is a sibling of the composer, never a child of it, and
            that is load-bearing: with the bar inside, taking the covered
            composer out of the tab order and the pointer path also reached
            the bar's own buttons, and 允许本次 stopped being clickable (a
            real page probe caught it; the unit tests and the type checker
            cannot see that). See .composer-stage in 04-composer.css. */}
        {/* The notice is a *sibling* of the stage, not a child: `.composer-stage`
            is a 1x1 grid whose children are all stacked in the same cell (that
            is how the approval cover lands on top of the composer), so a child
            would be drawn underneath the composer instead of above it. */}
        {sessionUsage?.budget.exhausted && (
          <div className="budget-notice" role="status">
            <span>
              本会话已用 {formatTokens(sessionUsage.budget.used)} /{' '}
              {formatTokens(sessionUsage.budget.limit)} tokens，达到预算上限。
              再发消息不会调用模型——调大 <code>budget.max_session_tokens</code>{' '}
              或开一个新会话即可继续。
            </span>
          </div>
        )}
        <div className="composer-stage">
          <div className={`composer${confirmReq ? ' approval-pending' : ''}`}>
            {pendingAttachments.length > 0 && (
              <div className="composer-attachments" aria-label="待发送附件">
                {pendingAttachments.map(item => {
                  const fileUrl = fileHref(item.path, activeSession, token)
                  const kindLabel = item.kind === 'image'
                    ? '图片'
                    : item.kind === 'document'
                      ? '文档'
                      : item.kind === 'archive'
                        ? '压缩包'
                        : '文件'
                  return (
                    <div className="composer-attachment" key={item.id}>
                      {item.kind === 'image' ? (
                        <img src={fileUrl} alt="" />
                      ) : (
                        <span className="composer-attachment-icon"><FileTextOutlined /></span>
                      )}
                      <span className="composer-attachment-main">
                        <strong title={item.filename}>{item.filename}</strong>
                        <small>{kindLabel}{item.size_bytes ? ` · ${Math.max(1, Math.round(item.size_bytes / 1024))} KB` : ''}</small>
                      </span>
                      <Tooltip title="移除附件">
                        <button
                          type="button"
                          className="composer-attachment-remove"
                          aria-label={`移除 ${item.filename}`}
                          onClick={() => setPendingAttachments(prev => prev.filter(attachment => attachment.id !== item.id))}
                        >
                          <CloseOutlined />
                        </button>
                      </Tooltip>
                    </div>
                  )
                })}
              </div>
            )}
            {(inlineCommandOpen || inlineCommandEmpty) && (
              <div className="command-popover" role="listbox" aria-label="可用命令">
                <div className="command-popover-head">
                  <span>可用命令</span>
                  <span>↑ ↓ 选择 · {sendShortcutLabel} 发送 · Tab 补全 · Esc 关闭</span>
                </div>
                {inlineCommandOpen ? filteredCommands.map((command, index) => (
                  <button
                    type="button"
                    key={command.name}
                    ref={element => {
                      if (element) commandItemRefs.current[command.name] = element
                      else delete commandItemRefs.current[command.name]
                    }}
                    className={`command-item ${index === commandIndex ? 'active' : ''}`}
                    role="option"
                    aria-selected={index === commandIndex}
                    onMouseEnter={() => {
                      setCommandIndex(index)
                      setCommandIndexPinned(true)
                    }}
                    onMouseDown={event => {
                      event.preventDefault()
                      setInput(`/${command.name} `)
                      setCommandIndex(0)
                    }}
                  >
                    {command.kind === 'skill' ? <ApiOutlined /> : <CodeOutlined />}
                    <span className="command-item-main">
                      <strong>{command.usage || `/${command.name}`}</strong>
                      <small>{command.kind === 'skill' ? '技能 · ' : ''}{command.description || '无描述'}</small>
                    </span>
                    <kbd>/</kbd>
                  </button>
                )) : (
                  <div className="command-empty">没有匹配的命令，{sendShortcutLabel} 将按原文发送</div>
                )}
              </div>
            )}
            <TextArea
              ref={composerRef}
              value={input}
              onChange={event => {
                setInput(event.target.value)
                // Any edit re-opens the popover if it was dismissed with Esc.
                setCommandDismissed(false)
              }}
              onKeyDown={handleComposerKeyDown}
              onPaste={handleComposerPaste}
              placeholder="给 Simple Agent 发送消息"
              autoSize={{ minRows: 1, maxRows: 6 }}
              variant="borderless"
              disabled={false}
            />
            <div className="composer-footer">
              <div className="composer-tools">
                <Tooltip title="添加图片或文件">
                  <Button type="text" className="composer-icon-button" aria-label="添加附件" icon={<PaperClipOutlined />} onClick={() => fileInputRef.current?.click()} />
                </Tooltip>
                <input ref={fileInputRef} type="file" multiple hidden onChange={handleFilesSelected} accept="image/*,.pdf,.txt,.csv,.doc,.docx,.xls,.xlsx,.ppt,.pptx,.zip" />
                <div className="composer-context-controls">
                  <Tooltip title={sessionState?.workspace_root ? `切换工作区：${sessionState.workspace_root}` : '选择 Agent 接下来工作的项目文件夹'}>
                    <button
                      type="button"
                      className={`workspace-picker ${sessionState?.workspace_status === 'missing' ? 'workspace-picker-missing' : ''}`}
                      aria-label={sessionState?.workspace_root
                        ? `当前工作区：${sessionState.workspace_root}，${sessionState.workspace_write ? '可写' : '只读'}，点击切换`
                        : '选择工作区'}
                      onClick={pickWorkspace}
                    >
                      <FolderOpenOutlined aria-hidden="true" />
                      {sessionState?.workspace_root ? (
                        <>
                          <strong title={sessionState.workspace_root}>{compactWorkspacePath(sessionState.workspace_root)}</strong>
                          <span className="workspace-status-dot" aria-hidden="true" />
                        </>
                      ) : (
                        <strong>选择工作区</strong>
                      )}
                    </button>
                  </Tooltip>
                  <Dropdown
                    trigger={['click']}
                    placement="topLeft"
                    menu={{
                    items: [
                      {
                        key: 'permission-title',
                        label: '当前会话权限',
                        disabled: true,
                      },
                      ...[
                        ['ask', '需确认', '敏感操作逐项确认'],
                        ['medium', '中权限', '高风险操作仍需确认'],
                        ['high', '高权限', '大多数操作自动执行'],
                        ['full', '完全访问', '最高权限，仍保留安全拦截'],
                      ].map(([key, label, description]) => ({
                        key: `level:${key}`,
                        label: (
                          <span className="permission-menu-item">
                            <span>
                              <strong>{label}</strong>
                              <small>{description}</small>
                            </span>
                            {permissionLevel === key && <CheckCircleFilled />}
                          </span>
                        ),
                        onClick: () => updateSessionPermissions({ level: key }),
                      })),
                      { type: 'divider' as const },
                      {
                        key: 'sandbox-title',
                        label: '文件沙箱',
                        disabled: true,
                      },
                      ...[
                        ['restricted', '工作区', '仅限当前工作区'],
                        ['read_all', '全盘可读', '读取范围更广，写入仍受限'],
                        ['none', '无沙箱', '整机访问，仅完全访问可用'],
                      ].map(([key, label, description]) => ({
                        key: `sandbox:${key}`,
                        disabled: key === 'none' && permissionLevel !== 'full',
                        label: (
                          <span className="permission-menu-item">
                            <span>
                              <strong>{label}</strong>
                              <small>{description}</small>
                            </span>
                            {sandboxMode === key && <CheckCircleFilled />}
                          </span>
                        ),
                        onClick: () => updateSessionPermissions({ sandbox: key }),
                      })),
                    ],
                    }}
                  >
                    <Button
                      type="text"
                      className="permission-button"
                      icon={<SafetyCertificateOutlined />}
                      aria-label={`当前权限：${permissionLabel}`}
                    >
                      <span className="permission-button-label">{permissionLabel}</span>
                    </Button>
                  </Dropdown>
                  {/* Where a message sent *now* will land. Only while a turn is
                      running, because that is the only moment the question
                      exists -- when the session is idle both choices start a
                      turn immediately, and a control offering a distinction
                      that does not apply is a control that teaches nothing.

                      A visible chip rather than a hidden split-button menu: the
                      choice has to be readable *before* pressing send, since
                      pressing send is the moment it takes effect. */}
                  {isStreaming && (
                    <Dropdown
                      trigger={['click']}
                      placement="topLeft"
                      menu={{
                        selectedKeys: [deliverMode],
                        items: [
                          {
                            key: 'interject',
                            icon: <ApiOutlined />,
                            label: (
                              <span className="deliver-mode-option">
                                <strong>插话</strong>
                                <small>本轮就读到，可能改变它正在做的事</small>
                              </span>
                            ),
                            onClick: () => setDeliverMode('interject'),
                          },
                          {
                            key: 'after',
                            icon: <ClockCircleOutlined />,
                            label: (
                              <span className="deliver-mode-option">
                                <strong>等回复后发送</strong>
                                <small>不打断本轮，结束后作为新一轮开始</small>
                              </span>
                            ),
                            onClick: () => setDeliverMode('after'),
                          },
                        ],
                      }}
                    >
                      <Button
                        type="text"
                        className={`deliver-mode-button is-${deliverMode}`}
                        icon={deliverMode === 'after' ? <ClockCircleOutlined /> : <ApiOutlined />}
                        aria-label={`发送方式：${deliverModeLabel}，点击更改`}
                      >
                        <span className="deliver-mode-label">{deliverModeLabel}</span>
                      </Button>
                    </Dropdown>
                  )}
                  <Select
                    value={currentModel || undefined}
                    placeholder={modelSelectPlaceholder}
                    onChange={handleModelChange}
                    options={modelOptions}
                    className="model-select"
                    style={{ width: modelSelectWidth }}
                    popupMatchSelectWidth={false}
                    variant="borderless"
                  />
                  {/* 用量的读数：只在有数的时候出现（新会话的第一轮之前它没有
                      意义），有上限时带上上限和一条进度。没有上限的部署只显示
                      "已用 N"，而不是"N / 0"——那会看起来像一个已经用完的预算。 */}
                  {sessionUsage && (
                    <Tooltip
                      title={
                        sessionUsage.budget.limit > 0
                          ? `本会话已用 ${formatTokens(sessionUsage.budget.used)} tokens，上限 ${formatTokens(sessionUsage.budget.limit)}（共 ${sessionUsage.calls} 次模型调用）`
                          : `本会话已用 ${formatTokens(sessionUsage.budget.used)} tokens（未设预算上限）`
                      }
                    >
                      <span
                        className={`usage-chip${sessionUsage.budget.exhausted ? ' is-exhausted' : ''}`}
                        aria-label={
                          sessionUsage.budget.limit > 0
                            ? `本会话用量 ${formatTokens(sessionUsage.budget.used)} / ${formatTokens(sessionUsage.budget.limit)} tokens`
                            : `本会话用量 ${formatTokens(sessionUsage.budget.used)} tokens`
                        }
                      >
                        {sessionUsage.budget.limit > 0 && (
                          <span className="usage-chip-bar" aria-hidden="true">
                            <span
                              style={{
                                width: `${Math.min(
                                  100,
                                  Math.round(
                                    (sessionUsage.budget.used /
                                      Math.max(1, sessionUsage.budget.limit)) *
                                      100,
                                  ),
                                )}%`,
                              }}
                            />
                          </span>
                        )}
                        {formatTokens(sessionUsage.budget.used)}
                        {sessionUsage.budget.limit > 0
                          ? ` / ${formatTokens(sessionUsage.budget.limit)}`
                          : ''}
                      </span>
                    </Tooltip>
                  )}
                </div>
              </div>
              <div className="composer-actions">
                {isStreaming && (
                  <Tooltip title={interrupting ? '正在中断…' : '终止生成'}>
                    <Button
                      type="default"
                      danger
                      className="send-button stop-button"
                      aria-label={interrupting ? '正在中断' : '终止生成'}
                      icon={<StopOutlined />}
                      loading={interrupting}
                      onClick={stopStreaming}
                    />
                  </Tooltip>
                )}
                <Tooltip
                  title={
                    isStreaming
                      ? deliverMode === 'after'
                        ? '等本轮回复结束后发送'
                        : `插话，本轮就读到 (${sendShortcutLabel})`
                      : `发送 (${sendShortcutLabel})`
                  }
                >
                  <Button
                    type="primary"
                    className="send-button"
                    aria-label={
                      isStreaming
                        ? deliverMode === 'after'
                          ? '等回复后发送'
                          : '插话发送'
                        : '发送'
                    }
                    icon={<ArrowUpOutlined />}
                    disabled={!isStreaming && (!composerSendable || creatingSession)}
                    onClick={() => sendMessage(resolvedComposerText)}
                  />
                </Tooltip>
              </div>
            </div>
          </div>
          {confirmReq && (
            <div className="approval-cover">
              <ApprovalBar
                confirmReq={confirmReq}
                remaining={confirmRemaining}
                detailOpen={confirmDetailOpen}
                overflowing={confirmOverflowing}
                commandRef={attachApprovalCommand}
                onToggleDetail={() => setConfirmDetailOpen(open => !open)}
                onDecide={sendConfirm}
                onDismiss={dismissConfirm}
              />
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
