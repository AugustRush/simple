import type { ReactNode } from 'react'

/** The one content column every workspace page uses.
 *
 * Width and page padding belong to the shell, not to each view. Before this,
 * management pages were 960, 1080 and 920px wide depending on which partial won,
 * and every page invented its own top margin. A reader moving between them saw
 * the left edge move. This component is the structural contract: a view may
 * choose what goes inside the column, never how wide or where it starts.
 */
export function PageContainer({ children, className = '' }: { children: ReactNode; className?: string }) {
  return <div className={`page-container ${className}`.trim()}>{children}</div>
}

/** A page's name, purpose and actions.
 *
 * The top bar names the current screen for orientation. This header says what
 * the screen is *for* in one sentence, and owns the page's actions. Keeping both
 * avoids the two failure modes: a page with no introduction, and a top bar so
 * tall it competes with the work. Views no longer need their own lead paragraph.
 */
export function PageHeader({ title, description, actions, sticky = false }: {
  title?: string
  description?: ReactNode
  actions?: ReactNode
  sticky?: boolean
}) {
  return (
    <header className={`workspace-header${sticky ? ' is-sticky' : ''}`}>
      <div className="workspace-header-copy">
        <div className="workspace-header-title-row">
          {title && <h1>{title}</h1>}
          {actions && <div className="workspace-header-actions">{actions}</div>}
        </div>
        {description && <p className="workspace-header-description">{description}</p>}
      </div>
    </header>
  )
}

/** Primary workspace navigation, shared by every screen.
 *
 * These are destinations, not tools. They stay visible because a menu is for
 * infrequent utilities, and hiding the five places a person actually works makes
 * the product feel like a collection of hidden panels. The chat is reached
 * through the brand, so it does not need a sixth entry beside the work it owns.
 */
export function WorkspaceNav({ active, items, onNavigate }: {
  active: string
  items: { key: string; label: string; icon: ReactNode }[]
  onNavigate: (view: string) => void
}) {
  return (
    <nav className="workspace-nav" aria-label="工作区导航">
      {items.map(({ key, label, icon }) => (
        <button
          key={key}
          type="button"
          className={active === key ? 'active' : ''}
          aria-label={label}
          title={label}
          aria-current={active === key ? 'page' : undefined}
          onClick={() => onNavigate(key)}
        >
          {icon}
          <span>{label}</span>
        </button>
      ))}
    </nav>
  )
}
