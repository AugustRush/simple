/** The capability lists: plugins and skills, as a page of their own.
 *
 * Why a page after all
 * --------------------
 * This started as 扩展, a page; it was folded into 设置 as a card ("what it can do
 * is a question you have while changing a setting"); and it is a page again,
 * because folding it in made the settings page jump. Its two lists are taller
 * than every other settings panel combined, its search and switches load their
 * own data, and putting it behind a tab meant the page height, the scroll
 * position and the load state all changed when the tab changed -- three jumps
 * for one click.
 *
 * The honest split is by *question*: 设置 answers "how should it behave" (a
 * handful of fields, one save button); this page answers "what can it do" (two
 * lists you scan and switch). They are different activities and they were
 * sharing a shell.
 */

import type { AppCtx } from '../app/AppCtx'
import { PageContainer, PageHeader } from '../components/PageContainer'
import {
  ApiOutlined,
  AppstoreOutlined,
  CopyOutlined,
  DeleteOutlined,
  ExclamationCircleOutlined,
  SearchOutlined,
  ThunderboltOutlined,
} from '@ant-design/icons'
import { Button, Card, Empty, Input, Skeleton, Switch, Tag } from 'antd'

export function renderCapabilities(ctx: AppCtx) {
  const { copyMessage, deletePlugin, deleteSkill, extensionsTab, filteredPlugins, filteredSkills, loadingView, unavailablePlugins, pluginPages, openPage, pluginSearch, setExtensionsTab, setPluginSearch, setSkillFilter, setSkillSearch, skillFilter, skills, skillSearch, togglePlugin, toggleSkill } = ctx


  // The two bodies behind the merged 扩展 page.  Each keeps its own toolbar
  // and its own empty state; what they lose is their separate page shells,
  // which the tabs below the page head replace.
  const renderPluginsBody = () => (
    <>
      <div className="list-toolbar">
        <Input
          prefix={<SearchOutlined />}
          placeholder="搜索插件"
          value={pluginSearch}
          onChange={event => setPluginSearch(event.target.value)}
          allowClear
          className="workspace-search"
        />
      </div>

      {/* The plugins that never came up, before the list of those that did.
          A plugin waiting for a service and a plugin whose setup raised both used
          to be *absent* from this page, which reads exactly like "not installed"
          -- and the two need different fixes, so each says which it is. */}
      {unavailablePlugins.length > 0 && (
        <div className="plugin-unavailable" role="status">
          <ExclamationCircleOutlined className="plugin-unavailable-icon" />
          <div className="plugin-unavailable-body">
            <strong>{unavailablePlugins.length} 个插件没有启动</strong>
            <ul>
              {unavailablePlugins.map(item => (
                <li key={item.name}>
                  <span className="plugin-unavailable-name">{item.name}</span>
                  {item.state === 'pending' ? (
                    <span>在等：{item.missing.join('、') || '（未记录依赖）'}</span>
                  ) : (
                    <span className="plugin-unavailable-error">{item.error || '启动时出错'}</span>
                  )}
                </li>
              ))}
            </ul>
          </div>
        </div>
      )}

      {pluginPages.length > 0 && (
        <div className="plugin-pages" role="list">
          {pluginPages.map((page: any) => (
            <Card key={page.id} size="small" className="entity-card plugin-page-card">
              <div className="entity-card-head">
                <span className="entity-icon">
                  <AppstoreOutlined />
                </span>
                <strong>{page.title}</strong>
              </div>
              {page.description && (
                <span className="plugin-page-desc">{page.description}</span>
              )}
              <Button size="small" onClick={() => openPage(page.id)}>
                打开
              </Button>
            </Card>
          ))}
        </div>
      )}

      {loadingView ? (
        <Skeleton active paragraph={{ rows: 6 }} />
      ) : filteredPlugins.length === 0 ? (
        <Empty
          image={Empty.PRESENTED_IMAGE_SIMPLE}
          // An empty list that only says "empty" leaves the reader to guess how it
          // fills. Plugins arrive one of two ways, and both are one sentence away.
          description="还没有插件。可以让 agent 在对话里装一个（它知道从哪里找），或者把插件目录放进 ~/.agent/plugins/。"
          className="page-empty"
        />
      ) : (
        <div className="capability-grid">
          {filteredPlugins.map(item => (
            <div className="capability-grid-item" key={item.name}>
              <Card className="entity-card">
                <div className="entity-card-head">
                  <span className="entity-icon">
                    <ThunderboltOutlined />
                  </span>
                  <div className="entity-title">
                    <strong>{item.name}</strong>
                    <small>v{item.version || '—'}</small>
                  </div>
                  <Switch
                    size="small"
                    checked={item.enabled}
                    onChange={checked => togglePlugin(item, checked)}
                  />
                  {item.source === 'user' && <Button type="text" danger size="small" icon={<DeleteOutlined />} onClick={() => deletePlugin(item)} />}
                </div>
                <p className="entity-description">
                  {item.description || '暂无描述'}
                </p>
                <div className="entity-meta">
                  <span>来源</span>
                  <code>{item.source || '-'}</code>
                </div>
              </Card>
            </div>
          ))}
        </div>
      )}
    </>
  )

  const renderSkillsBody = () => (
    <>
      <div className="skills-summary">
        <span><strong>{skills.length}</strong> 全部</span>
        <span><strong>{skills.filter(item => item.enabled !== false).length}</strong> 已启用</span>
        <span><strong>{skills.filter(item => item.enabled === false).length}</strong> 已停用</span>
        <span><strong>{skills.filter(item => item.user_invocable).length}</strong> 可调用</span>
        <span><strong>{skills.filter(item => !item.user_invocable).length}</strong> 内部</span>
      </div>

      <div className="list-toolbar skills-toolbar">
        <Input
          prefix={<SearchOutlined />}
          placeholder="搜索技能"
          value={skillSearch}
          onChange={event => setSkillSearch(event.target.value)}
          allowClear
          className="workspace-search skills-search"
        />
        <div className="segmented-control" role="tablist" aria-label="技能筛选">
          {[
            ['all', '全部'],
            ['callable', '可调用'],
            ['internal', '内部'],
          ].map(([value, label]) => (
            <button
              key={value}
              type="button"
              role="tab"
              aria-selected={skillFilter === value}
              className={skillFilter === value ? 'active' : ''}
              onClick={() => setSkillFilter(value as 'all' | 'callable' | 'internal')}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {loadingView ? (
        <Skeleton active paragraph={{ rows: 6 }} />
      ) : filteredSkills.length === 0 ? (
        <Empty
          image={Empty.PRESENTED_IMAGE_SIMPLE}
          description="还没有技能。在对话里说「帮我做一个能……的技能」，agent 会建好并立刻可用。"
          className="page-empty"
        />
      ) : (
        <div className="skills-list">
          {filteredSkills.map(item => {
            // A skill that is off stays in this list on purpose: it is the
            // only place the switch can be found again, and the only place
            // that says why the skill the model was asked about is missing
            // from the turn it just took.
            const enabled = item.enabled !== false
            return (
            <div className={`skill-row ${enabled ? '' : 'skill-row-disabled'}`} key={item.id}>
              <span className="skill-row-icon"><ApiOutlined /></span>
              <div className="skill-row-main">
                <div className="skill-row-title">
                  <strong>{item.name || item.id}</strong>
                  <Tag>{item.user_invocable ? '可调用' : '内部'}</Tag>
                  {!enabled && <Tag color="default">已停用</Tag>}
                </div>
                <div className="skill-row-id">{item.id}</div>
                <p>{item.description || '暂无描述'}</p>
              </div>
              <div className="skill-row-side">
                <span className="skill-source">{item.source || '未知来源'}</span>
                <Switch
                  size="small"
                  checked={enabled}
                  aria-label={`${enabled ? '停用' : '启用'} ${item.name || item.id}`}
                  onChange={value => toggleSkill(item, value)}
                />
                <Button
                  type="text"
                  size="small"
                  icon={<CopyOutlined />}
                  onClick={() => copyMessage(item.id)}
                >复制 ID</Button>
                {item.source === 'user' && <Button type="text" danger size="small" icon={<DeleteOutlined />} onClick={() => deleteSkill(item)} />}
              </div>
            </div>
            )
          })}
        </div>
      )}
    </>
  )

  return (
    <div className="page-view capabilities-view">
      <PageContainer>
      <PageHeader
        title="能力"
        description="插件给它增加入口，技能决定这些入口怎么被调用。开关即时生效。"
      />
      {/* The same tab idiom as the 自动化 page, so the two multi-list screens
          read as one family. Counts on the tabs because that is where the
          reader decides which list to look at. */}
      <div className="schedule-tabs extensions-tabs" role="tablist" aria-label="能力">
        <button
          type="button"
          role="tab"
          aria-selected={extensionsTab === 'plugins'}
          className={extensionsTab === 'plugins' ? 'active' : ''}
          onClick={() => setExtensionsTab('plugins')}
        >
          插件<span className="tab-count">{filteredPlugins.length}</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={extensionsTab === 'skills'}
          className={extensionsTab === 'skills' ? 'active' : ''}
          onClick={() => setExtensionsTab('skills')}
        >
          技能<span className="tab-count">{skills.length}</span>
        </button>
      </div>
      {extensionsTab === 'plugins' ? renderPluginsBody() : renderSkillsBody()}
      </PageContainer>
    </div>
  )
}
