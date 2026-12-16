import React, { useEffect, useState } from 'react'
import AuthBar from './components/AuthBar.jsx'
import VersionConsole from './components/VersionConsole.jsx'
import ChatPanel from './components/ChatPanel.jsx'
import { getCurrentUser, createSession } from './api.js'

export default function App() {
  const [currentUser, setCurrentUser] = useState(null)
  const [appMode, setAppMode] = useState('versioning')
  const [sessionId, setSessionId] = useState(null)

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
      localStorage.removeItem('rag_session_id')
      return
    }

    createSession()
      .then((data) => {
        setSessionId(data.session_id)
        localStorage.setItem('rag_session_id', data.session_id)
      })
      .catch((err) => console.error('Failed to initialize the chat session', err))
  }, [currentUser])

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
        <VersionConsole user={currentUser} />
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
    </div>
  )
}
