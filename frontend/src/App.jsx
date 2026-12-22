import React, { useEffect, useState, useCallback } from 'react'
import AuthBar from './components/AuthBar.jsx'
import VersionConsole from './components/VersionConsole.jsx'
import ChatPanel from './components/ChatPanel.jsx'
import ReviewsPanel from './components/ReviewsPanel.jsx'
import { getCurrentUser, createSession, getReviewCount } from './api.js'

export default function App() {
  const [currentUser, setCurrentUser] = useState(null)
  const [appMode, setAppMode] = useState('versioning')
  const [sessionId, setSessionId] = useState(null)
  const [pendingReviewCount, setPendingReviewCount] = useState(0)
  const [reviewsRefreshTick, setReviewsRefreshTick] = useState(0)

  const refreshReviewCount = useCallback(async () => {
    try {
      const data = await getReviewCount()
      setPendingReviewCount(data?.pending_count ?? 0)
    } catch {
      // Fail gracefully if reviews endpoint is unavailable
    }
  }, [])

  // Check authenticated user on initial load
  useEffect(() => {
    async function checkAuth() {
      try {
        const user = await getCurrentUser()
        if (user) {
          setCurrentUser(user)
          setAppMode('versioning')
        }
      } catch (e) {
        console.warn('No active auth session', e)
      }
    }
    checkAuth()
  }, [])

  useEffect(() => {
    if (!currentUser) {
      setSessionId(null)
      setPendingReviewCount(0)
      localStorage.removeItem('rag_session_id')
      return
    }

    refreshReviewCount()

    createSession()
      .then((data) => {
        setSessionId(data.session_id)
        localStorage.setItem('rag_session_id', data.session_id)
      })
      .catch((err) => console.error('Failed to initialize the chat session', err))
  }, [currentUser, refreshReviewCount])

  return (
    <div style={{ display: 'flex', flexDirection: 'column', minHeight: '100vh', backgroundColor: 'var(--paper)' }}>
      {/* Top Authentication Bar */}
      <AuthBar user={currentUser} onAuthChange={setCurrentUser} />

      {/* Mode Navigation Bar */}
      <div style={{
        display: 'flex',
        gap: '12px',
        padding: '10px 24px',
        backgroundColor: '#fff',
        borderBottom: '1px solid var(--line)',
        alignItems: 'center'
      }}>
        <span style={{ fontSize: '12px', fontWeight: 600, color: 'var(--muted)', textTransform: 'uppercase' }}>
          Workspace View:
        </span>
        <button
          className={appMode === 'versioning' ? 'btn btn-primary' : 'btn btn-secondary'}
          style={{ padding: '6px 14px', fontSize: '13px' }}
          onClick={() => setAppMode('versioning')}
        >
          📂 Version & Knowledge Graph Management
        </button>
        <button
          className={appMode === 'chat' ? 'btn btn-primary' : 'btn btn-secondary'}
          style={{ padding: '6px 14px', fontSize: '13px' }}
          onClick={() => setAppMode('chat')}
        >
          💬 Version-Aware Graph RAG Intelligence
        </button>
        <button
          className={appMode === 'reviews' ? 'btn btn-primary' : 'btn btn-secondary'}
          style={{ padding: '6px 14px', fontSize: '13px', display: 'inline-flex', alignItems: 'center', gap: '8px' }}
          onClick={() => setAppMode('reviews')}
        >
          <span>🛡️ Reviews</span>
          {pendingReviewCount > 0 && (
            <span style={{
              padding: '1px 7px',
              borderRadius: '999px',
              fontSize: '11px',
              fontWeight: 700,
              backgroundColor: appMode === 'reviews' ? '#fff' : '#dc2626',
              color: appMode === 'reviews' ? 'var(--ink)' : '#fff',
            }}>
              {pendingReviewCount}
            </span>
          )}
        </button>
      </div>

      {/* Main Content Area: preserve ChatPanel state across tab switches and persist user scope cleanly */}
      <main style={{
        display: appMode === 'versioning' ? 'block' : 'none',
        padding: '24px 32px',
        maxWidth: '1200px',
        margin: '0 auto',
        width: '100%',
        boxSizing: 'border-box',
      }}>
        <VersionConsole
          user={currentUser}
          onReviewFlagged={() => {
            refreshReviewCount()
            setReviewsRefreshTick((t) => t + 1)
          }}
        />
      </main>
      <main style={{
        display: appMode === 'chat' ? 'block' : 'none',
        padding: '24px 32px',
        maxWidth: '1040px',
        margin: '0 auto',
        width: '100%',
        boxSizing: 'border-box',
      }}>
        <ChatPanel
          key={currentUser?.user_id || 'anonymous'}
          sessionId={sessionId}
          userId={currentUser?.user_id || 'anonymous'}
        />
      </main>
      <main style={{
        display: appMode === 'reviews' ? 'block' : 'none',
        padding: '24px 32px',
        maxWidth: '1200px',
        margin: '0 auto',
        width: '100%',
        boxSizing: 'border-box',
      }}>
        <ReviewsPanel
          user={currentUser}
          refreshTrigger={reviewsRefreshTick}
          onCountChange={setPendingReviewCount}
        />
      </main>
    </div>
  )
}
