import React, { useState, useEffect, useRef } from 'react';
import {
  Menu,
  Plus,
  Upload,
  FileText,
  Sparkles,
  ShieldAlert,
  Send,
  X,
  GitBranch,
  CheckCircle2,
  Scale,
  PanelRightOpen,
} from 'lucide-react';

const API_BASE = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api';
const SUGGESTED_PROMPTS = [
  'What are the auto-renewal & price hike terms?',
  'What is the maximum liability cap?',
  'How can this contract be terminated early?',
  'Who owns IP and customer data?',
];

function FormattedMessage({ text }) {
  const lines = (text || '').split('\n');
  const elements = [];
  let listItems = [];

  const renderInline = (str) => {
    const parts = str.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/g);
    return parts.map((part, idx) => {
      if (part.startsWith('**') && part.endsWith('**')) {
        return <strong key={idx}>{part.slice(2, -2)}</strong>;
      }
      if (part.startsWith('*') && part.endsWith('*')) {
        return <em key={idx}>{part.slice(1, -1)}</em>;
      }
      return part;
    });
  };

  const flushList = (keyPrefix) => {
    if (listItems.length > 0) {
      elements.push(
        <ul key={`ul-${keyPrefix}`}>
          {listItems.map((item, idx) => (
            <li key={idx}>{renderInline(item)}</li>
          ))}
        </ul>
      );
      listItems = [];
    }
  };

  lines.forEach((line, i) => {
    const trimmed = line.trim();
    if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
      listItems.push(trimmed.slice(2));
    } else {
      flushList(i);
      if (trimmed) {
        elements.push(<p key={`p-${i}`}>{renderInline(trimmed)}</p>);
      }
    }
  });
  flushList('end');

  return <>{elements}</>;
}

export default function App() {
  // Start closed on mobile (< 768px), open on desktop
  const [sidebarOpen, setSidebarOpen] = useState(() => window.innerWidth >= 768);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerTab, setDrawerTab] = useState('clauses'); // 'clauses' | 'audit'

  const [contracts, setContracts] = useState([]);
  const [selectedId, setSelectedId] = useState('');
  const [activeContract, setActiveContract] = useState(null);
  const [highlightedClauses, setHighlightedClauses] = useState([]);

  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState('');
  const [asking, setAsking] = useState(false);
  const [openTraces, setOpenTraces] = useState({});

  const [auditReport, setAuditReport] = useState(null);
  const [auditing, setAuditing] = useState(false);
  const [uploading, setUploading] = useState(false);

  const fileInputRef = useRef(null);
  const chatEndRef = useRef(null);

  useEffect(() => {
    fetchContracts();
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, asking]);

  const closeSidebarOnMobile = () => {
    if (window.innerWidth < 768) {
      setSidebarOpen(false);
    }
  };

  const fetchContracts = async (preferId = null) => {
    try {
      const res = await fetch(`${API_BASE}/contracts`);
      const data = await res.json();
      setContracts(data);
      const targetId = preferId || (data.length > 0 ? data[0].id : '');
      if (targetId) {
        selectContract(targetId);
      }
    } catch (err) {
      console.error('Failed to fetch contracts:', err);
    }
  };

  const selectContract = async (id) => {
    setSelectedId(id);
    setHighlightedClauses([]);
    setAuditReport(null);
    setMessages([]);
    setOpenTraces({});
    closeSidebarOnMobile();
    try {
      const res = await fetch(`${API_BASE}/contracts/${id}`);
      const detail = await res.json();
      setActiveContract(detail);
    } catch (err) {
      console.error('Failed to load contract:', err);
    }
  };

  const handleNewChat = () => {
    setMessages([]);
    setHighlightedClauses([]);
    setOpenTraces({});
    closeSidebarOnMobile();
  };

  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch(`${API_BASE}/upload`, {
        method: 'POST',
        body: formData,
      });
      const data = await res.json();
      if (res.ok && data.id) {
        await fetchContracts(data.id);
      } else {
        alert(data.detail || 'Upload failed');
      }
    } catch (err) {
      alert('Could not reach backend server.');
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  };

  const handleAsk = async (customQ = null) => {
    const queryText = (customQ ?? question).trim();
    if (!queryText || !selectedId || asking) return;

    setQuestion('');
    setMessages((prev) => [...prev, { role: 'user', text: queryText }]);
    setAsking(true);

    try {
      const res = await fetch(`${API_BASE}/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ contract_id: selectedId, question: queryText }),
      });
      const data = await res.json();
      const citedIds = (data.citations || []).map((c) => c.clause_id);
      setHighlightedClauses(citedIds);

      setMessages((prev) => [
        ...prev,
        {
          role: 'ai',
          text: data.answer,
          citations: data.citations || [],
          trace: data.trace || [],
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'ai',
          text: 'Unable to connect to Legal Buddy backend. Please try again shortly.',
          citations: [],
          trace: [],
        },
      ]);
    } finally {
      setAsking(false);
    }
  };

  const handleRunAudit = async () => {
    if (!selectedId || auditing) return;
    setDrawerOpen(true);
    setDrawerTab('audit');
    setAuditing(true);
    try {
      const res = await fetch(`${API_BASE}/audit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ contract_id: selectedId }),
      });
      const data = await res.json();
      setAuditReport(data);
    } catch (err) {
      console.error('Audit failed:', err);
    } finally {
      setAuditing(false);
    }
  };

  const openClauseInDrawer = (clauseId) => {
    setDrawerOpen(true);
    setDrawerTab('clauses');
    setHighlightedClauses([clauseId]);
    setTimeout(() => {
      const el = document.getElementById(`drawer-clause-${clauseId}`);
      if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }, 80);
  };

  const toggleTrace = (idx) => {
    setOpenTraces((prev) => ({ ...prev, [idx]: !prev[idx] }));
  };

  return (
    <div className="gemini-layout">
      {/* MOBILE DARK BACKDROP WHEN SIDEBAR IS OPEN */}
      {sidebarOpen && (
        <div
          className="mobile-sidebar-backdrop"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* LEFT GEMINI-STYLE SIDEBAR */}
      <aside className={`gemini-sidebar ${sidebarOpen ? 'open' : 'collapsed'}`}>
        <div className="sidebar-top-actions">
          <button className="new-chat-pill" onClick={handleNewChat}>
            <Plus size={18} /> New chat
          </button>

          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.txt,.md"
            style={{ display: 'none' }}
            onChange={handleUpload}
          />
          <button className="upload-pill" onClick={() => fileInputRef.current?.click()}>
            <Upload size={16} />
            {uploading ? 'Indexing PDF...' : 'Upload contract (PDF/TXT)'}
          </button>
        </div>

        <div className="sidebar-label">Contracts</div>
        <div className="contract-list">
          {contracts.map((c) => (
            <button
              key={c.id}
              className={`contract-nav-item ${c.id === selectedId ? 'active' : ''}`}
              onClick={() => selectContract(c.id)}
              title={c.title}
            >
              <FileText size={16} style={{ flexShrink: 0 }} />
              <span className="contract-nav-title">{c.title}</span>
            </button>
          ))}
        </div>

        <div className="sidebar-footer">
          <Scale size={14} /> Legal Buddy • LangGraph + FAISS
        </div>
      </aside>

      {/* CENTER CONVERSATIONAL STREAM */}
      <main className="gemini-main">
        <header className="gemini-topbar">
          <div className="topbar-left">
            <button
              className="icon-btn"
              onClick={() => setSidebarOpen((prev) => !prev)}
              title="Toggle sidebar"
            >
              <Menu size={20} />
            </button>
            <div className="brand-title">
              Legal Buddy <span className="brand-tag">2.0 Legal RAG</span>
            </div>
          </div>

          <div className="topbar-actions">
            <button
              className={`pill-action-btn ${drawerOpen && drawerTab === 'clauses' ? 'active' : ''}`}
              onClick={() => {
                setDrawerOpen(true);
                setDrawerTab('clauses');
              }}
            >
              <PanelRightOpen size={15} />
              <span>Clauses ({activeContract?.clauses?.length || 0})</span>
            </button>

            <button className="pill-action-btn danger" onClick={handleRunAudit} disabled={auditing}>
              <ShieldAlert size={15} />
              <span>{auditing ? 'Auditing...' : 'Risk Audit'}</span>
            </button>
          </div>
        </header>

        <div className="chat-scroll-area">
          <div className="chat-centered-column">
            {messages.length === 0 ? (
              <div className="welcome-hero">
                <div className="welcome-gradient">Hello, I’m Legal Buddy</div>
                <div className="welcome-sub">How can I help review your contract today?</div>
                {activeContract && (
                  <div className="active-doc-banner">
                    <FileText size={14} style={{ flexShrink: 0 }} />
                    <span>
                      Active Document: <strong>{activeContract.title}</strong> ({activeContract.clauses.length} clauses)
                    </span>
                  </div>
                )}
              </div>
            ) : (
              messages.map((m, idx) =>
                m.role === 'user' ? (
                  <div key={idx} className="msg-row-user">
                    <div className="user-pill-bubble">{m.text}</div>
                  </div>
                ) : (
                  <div key={idx} className="msg-row-ai">
                    <div className="ai-avatar">
                      <Sparkles size={16} color="#fff" />
                    </div>
                    <div className="ai-content">
                      <FormattedMessage text={m.text} />

                      {m.citations && m.citations.length > 0 && (
                        <div className="citation-row">
                          {m.citations.map((cit) => (
                            <button
                              key={cit.clause_id}
                              className="citation-chip"
                              onClick={() => openClauseInDrawer(cit.clause_id)}
                            >
                              {cit.clause_id} • {cit.header.slice(0, 28)}
                            </button>
                          ))}
                        </div>
                      )}

                      {m.trace && m.trace.length > 0 && (
                        <div>
                          <button className="trace-toggle" onClick={() => toggleTrace(idx)}>
                            <GitBranch size={13} />
                            {openTraces[idx] ? 'Hide reasoning trace' : 'Show LangGraph reasoning trace'}
                          </button>
                          {openTraces[idx] && (
                            <div className="trace-panel">
                              {m.trace.map((step, sIdx) => (
                                <div key={sIdx}>→ {step}</div>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                )
              )
            )}

            {asking && (
              <div className="msg-row-ai">
                <div className="ai-avatar">
                  <Sparkles size={16} color="#fff" />
                </div>
                <div className="ai-content" style={{ color: '#9aa0a6' }}>
                  Searching FAISS clauses and verifying legal citations...
                </div>
              </div>
            )}
            <div ref={chatEndRef} />
          </div>
        </div>

        {/* BOTTOM GEMINI PILL COMPOSER */}
        <div className="bottom-composer-wrap">
          <div className="composer-inner">
            <div className="suggestion-chips">
              {SUGGESTED_PROMPTS.map((prompt) => (
                <button key={prompt} className="chip-btn" onClick={() => handleAsk(prompt)}>
                  {prompt}
                </button>
              ))}
            </div>

            <div className="gemini-input-pill">
              <input
                type="text"
                placeholder="Ask Legal Buddy about clauses, risks, liability, or termination..."
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && handleAsk()}
              />
              <button
                className="gemini-send-btn"
                onClick={() => handleAsk()}
                disabled={asking || !question.trim()}
                title="Send"
              >
                <Send size={17} />
              </button>
            </div>

            <div className="disclaimer-text">
              Legal Buddy grounds every answer in your indexed contract clauses. Verify critical terms with qualified counsel.
            </div>
          </div>
        </div>
      </main>

      {/* RIGHT SLIDE-OVER DRAWER FOR CLAUSES & RISK AUDIT */}
      {drawerOpen && (
        <aside className="context-drawer">
          <div className="drawer-header">
            <div className="drawer-tabs">
              <button
                className={`drawer-tab ${drawerTab === 'clauses' ? 'active' : ''}`}
                onClick={() => setDrawerTab('clauses')}
              >
                Contract Clauses
              </button>
              <button
                className={`drawer-tab ${drawerTab === 'audit' ? 'active' : ''}`}
                onClick={() => setDrawerTab('audit')}
              >
                Risk Audit
              </button>
            </div>
            <button className="icon-btn" onClick={() => setDrawerOpen(false)} title="Close panel">
              <X size={18} />
            </button>
          </div>

          <div className="drawer-body">
            {drawerTab === 'clauses' ? (
              (activeContract?.clauses || []).map((cl) => {
                const isHit = highlightedClauses.includes(cl.clause_id);
                return (
                  <div
                    key={cl.clause_id}
                    id={`drawer-clause-${cl.clause_id}`}
                    className={`clause-card ${isHit ? 'highlighted' : ''}`}
                  >
                    <div className="clause-card-head">
                      {cl.clause_id} • {cl.header}
                    </div>
                    <div className="clause-card-body">{cl.content}</div>
                  </div>
                );
              })
            ) : auditing ? (
              <div style={{ color: '#9aa0a6', padding: 20, textAlign: 'center' }}>
                Scanning contract for high-risk clauses...
              </div>
            ) : auditReport ? (
              <div>
                <div className="clause-card">
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
                    <strong>Risk Score: {auditReport.overall_score}/100</strong>
                    <span style={{ color: '#f87171', fontSize: '0.8rem', fontWeight: 600 }}>
                      {auditReport.risk_level} Risk
                    </span>
                  </div>
                  <p style={{ fontSize: '0.82rem', color: '#cbd5e1' }}>{auditReport.summary}</p>
                </div>

                {(auditReport.findings || []).map((item, i) => (
                  <div key={i} className="risk-card">
                    <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                      <strong style={{ fontSize: '0.85rem' }}>{item.category}</strong>
                      <span style={{ color: '#f87171', fontSize: '0.75rem' }}>
                        {item.severity} • {item.clause}
                      </span>
                    </div>
                    <p style={{ fontSize: '0.8rem', color: '#9aa0a6' }}>{item.explanation}</p>
                    <div className="redline-pill">
                      <CheckCircle2 size={13} style={{ verticalAlign: 'middle', marginRight: 5 }} />
                      <strong>Redline:</strong> {item.recommendation}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div style={{ textAlign: 'center', padding: 28, color: '#9aa0a6' }}>
                <p style={{ fontSize: '0.85rem', marginBottom: 12 }}>
                  Run an automated risk audit to detect hidden traps and generate safer redlines.
                </p>
                <button className="pill-action-btn danger" style={{ margin: '0 auto' }} onClick={handleRunAudit}>
                  <ShieldAlert size={15} /> Run Risk Audit
                </button>
              </div>
            )}
          </div>
        </aside>
      )}
    </div>
  );
}