'use client'

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState
} from 'react'
import { fetchCollections } from '@/lib/api'
import type { Collection } from '@/types/agent'

const STORAGE_KEY = 'manual-rag:collection'

interface CollectionsContextValue {
  collections: Collection[]
  collection: Collection | undefined
  collectionId: string | undefined
  setCollectionId: (id: string) => void
  loading: boolean
  error: string | null
}

const CollectionsContext = createContext<CollectionsContextValue | null>(null)

export function CollectionsProvider({
  children
}: {
  children: React.ReactNode
}) {
  const [collections, setCollections] = useState<Collection[]>([])
  const [collectionId, setSelected] = useState<string>()
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    fetchCollections()
      .then((data) => {
        if (cancelled) return
        setCollections(data.collections)
        const remembered =
          typeof window === 'undefined'
            ? null
            : window.localStorage.getItem(STORAGE_KEY)
        const known = data.collections.some(
          (c) => c.collection_id === remembered
        )
        setSelected(
          known && remembered ? remembered : data.default_collection_id
        )
      })
      .catch((e: Error) => !cancelled && setError(e.message))
      .finally(() => !cancelled && setLoading(false))
    return () => {
      cancelled = true
    }
  }, [])

  const setCollectionId = useCallback((id: string) => {
    setSelected(id)
    window.localStorage.setItem(STORAGE_KEY, id)
  }, [])

  const value = useMemo<CollectionsContextValue>(
    () => ({
      collections,
      collection: collections.find((c) => c.collection_id === collectionId),
      collectionId,
      setCollectionId,
      loading,
      error
    }),
    [collections, collectionId, setCollectionId, loading, error]
  )

  return (
    <CollectionsContext.Provider value={value}>
      {children}
    </CollectionsContext.Provider>
  )
}

export function useCollections() {
  const context = useContext(CollectionsContext)
  if (!context) {
    throw new Error('useCollections must be used inside CollectionsProvider')
  }
  return context
}
