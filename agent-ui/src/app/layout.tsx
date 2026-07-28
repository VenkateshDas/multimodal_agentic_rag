import type { Metadata } from 'next'
import { DM_Mono, Geist } from 'next/font/google'
import { Toaster } from '@/components/ui/sonner'
import { AppShell } from '@/components/AppShell'
import { CollectionsProvider } from '@/components/CollectionsProvider'
import './globals.css'

const geistSans = Geist({
  variable: '--font-geist-sans',
  weight: '400',
  subsets: ['latin']
})

const dmMono = DM_Mono({
  subsets: ['latin'],
  variable: '--font-dm-mono',
  weight: '400'
})

export const metadata: Metadata = {
  title: 'DocuAssist',
  description:
    'Grounded question answering over ingested manuals and textbooks, with verbatim citations, retrieved passages and figure crops.'
}

export default function RootLayout({
  children
}: Readonly<{
  children: React.ReactNode
}>) {
  return (
    <html lang="en" className="dark">
      <body className={`${geistSans.variable} ${dmMono.variable} antialiased`}>
        <CollectionsProvider>
          <AppShell>{children}</AppShell>
        </CollectionsProvider>
        <Toaster />
      </body>
    </html>
  )
}
