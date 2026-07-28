'use client'

import Link from 'next/link'
import { usePathname } from 'next/navigation'
import { BookOpen, Database, MessagesSquare } from 'lucide-react'
import { useCollections } from '@/components/CollectionsProvider'
import { cn } from '@/lib/utils'

function CollectionSwitcher() {
  const { collections, collectionId, setCollectionId, loading } =
    useCollections()

  return (
    <label className="flex items-center gap-2">
      <BookOpen className="size-4 text-muted" aria-hidden />
      <span className="sr-only">Knowledge collection</span>
      <select
        className="max-w-[16rem] truncate rounded-lg border border-border bg-background-secondary px-3 py-1.5 text-sm text-primary outline-none focus-visible:ring-1 focus-visible:ring-brand disabled:opacity-50"
        value={collectionId ?? ''}
        disabled={loading || collections.length === 0}
        onChange={(event) => setCollectionId(event.target.value)}
      >
        {collections.length === 0 && <option value="">Loading…</option>}
        {collections.map((collection) => (
          <option key={collection.collection_id} value={collection.collection_id}>
            {collection.agent_name}
          </option>
        ))}
      </select>
    </label>
  )
}

const NAV = [
  { href: '/', label: 'Chat', icon: MessagesSquare },
  { href: '/knowledge', label: 'Knowledge base', icon: Database }
]

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname()

  return (
    <div className="flex h-dvh flex-col bg-background text-primary">
      <header className="flex shrink-0 items-center justify-between gap-4 border-b border-border px-4 py-2.5">
        <div className="flex items-center gap-3">
          <span className="text-sm font-semibold tracking-tight">
            Docu<span className="text-brand">Assist</span>
          </span>
          <CollectionSwitcher />
        </div>
        <nav className="flex items-center gap-1">
          {NAV.map(({ href, label, icon: Icon }) => (
            <Link
              key={href}
              href={href}
              className={cn(
                'flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm transition-colors',
                pathname === href
                  ? 'bg-background-secondary text-primary'
                  : 'text-muted hover:text-primary'
              )}
            >
              <Icon className="size-4" aria-hidden />
              {label}
            </Link>
          ))}
        </nav>
      </header>
      <main className="min-h-0 flex-1">{children}</main>
    </div>
  )
}
