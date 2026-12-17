import { useState, useEffect, useCallback } from 'react';
import { Globe, FolderLock, Wand2, X, CheckCircle2, AlertTriangle, RefreshCw } from 'lucide-react';
import { getBase, authHeaders } from '../../lib/api';
import { useAppStore } from '../../lib/store';

interface BrowserTab {
  title: string;
  selected?: boolean;
  url?: string;
}

interface DomainPerm {
  domain: string;
  can_read: boolean;
  can_interact: boolean;
  can_form_fill: boolean;
  revoked: boolean;
}

interface FsPerms {
  read: boolean;
  create_write: boolean;
  rename_move: boolean;
  execute: boolean;
  delete: boolean;
  authorized_roots: string[];
  ask_before_external_sensitive: boolean;
}

export function PermissionCenterModal({
  open,
  initialTab = 'browser',
  onClose,
}: {
  open: boolean;
  initialTab?: 'browser' | 'filesystem' | 'setup';
  onClose: () => void;
}) {
  const [tab, setTab] = useState<'browser' | 'filesystem' | 'setup'>(initialTab);
  const [browserTabs, setBrowserTabs] = useState<BrowserTab[]>([]);
  const [connectedTab, setConnectedTab] = useState<{ title?: string; domain?: string } | null>(null);
  const [domainPerms, setDomainPerms] = useState<DomainPerm[]>([]);
  const [fsPerms, setFsPerms] = useState<FsPerms | null>(null);
  const [newRoot, setNewRoot] = useState('');
  const [omniUrl, setOmniUrl] = useState('http://100.111.123.3:20128');
  const [omniKey, setOmniKey] = useState('');
  const [setupResult, setSetupResult] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const settings = useAppStore((s) => s.settings);
  const updateSettings = useAppStore((s) => s.updateSettings);

  const loadAll = useCallback(async () => {
    const base = getBase();
    try {
      const [bRes, fRes] = await Promise.all([
        fetch(`${base}/v1/browser/status`, { headers: authHeaders() }).then((r) => (r.ok ? r.json() : null)),
        fetch(`${base}/v1/permissions/fs`, { headers: authHeaders() }).then((r) => (r.ok ? r.json() : null)),
      ]);
      if (bRes) {
        setBrowserTabs(bRes.open_tabs || []);
        setConnectedTab(bRes.connected_tab || null);
        setDomainPerms(bRes.permissions || []);
      }
      if (fRes) {
        setFsPerms(fRes);
      }
    } catch {
      // ignore offline
    }
  }, []);

  useEffect(() => {
    if (open) {
      setTab(initialTab);
      void loadAll();
    }
  }, [open, initialTab, loadAll]);

  if (!open) return null;

  const base = getBase();

  const handleConnectTab = async (t: BrowserTab) => {
    await fetch(`${base}/v1/browser/connect`, {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ title: t.title, url: t.url || '', can_interact: true }),
    });
    await loadAll();
  };

  const handleDisconnect = async () => {
    await fetch(`${base}/v1/browser/disconnect`, {
      method: 'POST',
      headers: authHeaders(),
    });
    await loadAll();
  };

  const handleToggleDomain = async (p: DomainPerm, field: 'can_read' | 'can_interact' | 'can_form_fill') => {
    await fetch(`${base}/v1/browser/permissions`, {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ ...p, [field]: !p[field], revoked: false }),
    });
    await loadAll();
  };

  const handleRevokeDomain = async (domain: string) => {
    await fetch(`${base}/v1/browser/revoke`, {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ domain }),
    });
    await loadAll();
  };

  const handleToggleFs = async (field: keyof FsPerms) => {
    if (!fsPerms) return;
    const res = await fetch(`${base}/v1/permissions/fs`, {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ [field]: !fsPerms[field] }),
    });
    if (res.ok) setFsPerms(await res.json());
  };

  const handleAddRoot = async () => {
    if (!fsPerms || !newRoot.trim()) return;
    const roots = Array.from(new Set([...fsPerms.authorized_roots, newRoot.trim()]));
    const res = await fetch(`${base}/v1/permissions/fs`, {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ authorized_roots: roots }),
    });
    if (res.ok) {
      setFsPerms(await res.json());
      setNewRoot('');
    }
  };

  const handleRemoveRoot = async (root: string) => {
    if (!fsPerms) return;
    const roots = fsPerms.authorized_roots.filter((r) => r !== root);
    if (roots.length === 0) return;
    const res = await fetch(`${base}/v1/permissions/fs`, {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ authorized_roots: roots }),
    });
    if (res.ok) setFsPerms(await res.json());
  };

  const handleTestSetup = async () => {
    setBusy(true);
    setSetupResult(null);
    try {
      const res = await fetch(`${base}/v1/setup/test-connectivity`, {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ omniroute_url: omniUrl, api_key: omniKey }),
      });
      const data = await res.json();
      if (data.connected) {
        if (omniKey.trim()) {
          updateSettings({ apiKey: omniKey.trim() });
        }
        setSetupResult(
          `Connected! Discovered ${data.model_count} capabilities. Auto-routing configured.`,
        );
      } else {
        setSetupResult(`Connection failed: ${data.error || 'Unable to reach OmniRoute'}`);
      }
    } catch (e: any) {
      setSetupResult(`Error: ${e?.message || 'Network error'}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ background: 'rgba(0,0,0,0.55)', backdropFilter: 'blur(4px)' }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Stewpid Permission & Connection Centre"
        className="w-full max-w-2xl rounded-2xl overflow-hidden shadow-2xl flex flex-col max-h-[85vh]"
        style={{ background: 'var(--color-bg)', border: '1px solid var(--color-border)' }}
      >
        <div
          className="flex items-center justify-between px-5 py-3.5"
          style={{ borderBottom: '1px solid var(--color-border)' }}
        >
          <div className="flex items-center gap-2">
            <span className="font-semibold text-sm" style={{ color: 'var(--color-text)' }}>
              Stewpid Permission & Connection Centre
            </span>
            <span
              className="text-[11px] px-2 py-0.5 rounded-full"
              style={{ background: 'var(--color-accent-subtle)', color: 'var(--color-accent)' }}
            >
              Gyan- Personal (Profile 1)
            </span>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            title="Close"
            className="p-1 rounded-lg cursor-pointer"
            style={{ color: 'var(--color-text-tertiary)' }}
          >
            <X size={16} />
          </button>
        </div>

        {/* Tabs */}
        <div className="flex gap-2 px-5 pt-3 pb-2" style={{ borderBottom: '1px solid var(--color-border)' }}>
          <button
            onClick={() => setTab('browser')}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
            style={{
              background: tab === 'browser' ? 'var(--color-accent-subtle)' : 'transparent',
              color: tab === 'browser' ? 'var(--color-accent)' : 'var(--color-text-secondary)',
            }}
          >
            <Globe size={14} /> Browser Control
          </button>
          <button
            onClick={() => setTab('filesystem')}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
            style={{
              background: tab === 'filesystem' ? 'var(--color-accent-subtle)' : 'transparent',
              color: tab === 'filesystem' ? 'var(--color-accent)' : 'var(--color-text-secondary)',
            }}
          >
            <FolderLock size={14} /> Filesystem Permissions
          </button>
          <button
            onClick={() => setTab('setup')}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
            style={{
              background: tab === 'setup' ? 'var(--color-accent-subtle)' : 'transparent',
              color: tab === 'setup' ? 'var(--color-accent)' : 'var(--color-text-secondary)',
            }}
          >
            <Wand2 size={14} /> Quick Setup
          </button>
          <button
            onClick={() => void loadAll()}
            className="ml-auto p-1.5 rounded-lg cursor-pointer"
            title="Refresh status"
            style={{ color: 'var(--color-text-tertiary)' }}
          >
            <RefreshCw size={14} />
          </button>
        </div>

        <div className="p-5 overflow-y-auto flex-1 space-y-4 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
          {tab === 'browser' && (
            <>
              <div
                className="p-3 rounded-xl flex items-center justify-between"
                style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)' }}
              >
                <div>
                  <div className="font-medium" style={{ color: 'var(--color-text)' }}>
                    {connectedTab ? `Connected: ${connectedTab.title}` : 'No tab explicitly connected'}
                  </div>
                  <div className="text-[11px]">
                    Uses your existing Brave Gyan- Personal session (never creates profiles or leaks cookies).
                  </div>
                </div>
                {connectedTab && (
                  <button
                    onClick={handleDisconnect}
                    className="px-2.5 py-1 rounded-lg cursor-pointer"
                    style={{ background: 'var(--color-bg-tertiary)', color: 'var(--color-text)' }}
                  >
                    Disconnect
                  </button>
                )}
              </div>

              <div>
                <div className="font-medium mb-2" style={{ color: 'var(--color-text)' }}>
                  Open Brave Tabs ({browserTabs.length})
                </div>
                <div className="space-y-1.5 max-h-40 overflow-y-auto">
                  {browserTabs.map((t, idx) => (
                    <div
                      key={`${t.title}-${idx}`}
                      className="flex items-center justify-between px-3 py-2 rounded-lg"
                      style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)' }}
                    >
                      <span className="truncate max-w-[420px]" style={{ color: 'var(--color-text)' }}>
                        {t.selected ? '● ' : ''}{t.title}
                      </span>
                      <button
                        onClick={() => void handleConnectTab(t)}
                        className="px-2 py-1 rounded text-[11px] cursor-pointer shrink-0"
                        style={{ background: 'var(--color-accent)', color: 'white' }}
                      >
                        Connect
                      </button>
                    </div>
                  ))}
                  {browserTabs.length === 0 && (
                    <div className="text-[11px] opacity-70">No open Brave tabs detected.</div>
                  )}
                </div>
              </div>

              <div>
                <div className="font-medium mb-2" style={{ color: 'var(--color-text)' }}>
                  Per-Domain Permissions
                </div>
                <div className="space-y-1.5">
                  {domainPerms.map((p) => (
                    <div
                      key={p.domain}
                      className="flex items-center gap-2 px-3 py-2 rounded-lg"
                      style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)' }}
                    >
                      <span className="font-medium flex-1" style={{ color: 'var(--color-text)' }}>
                        {p.domain} {p.revoked ? '(Revoked)' : ''}
                      </span>
                      {(['can_read', 'can_interact', 'can_form_fill'] as const).map((field) => (
                        <button
                          key={field}
                          onClick={() => void handleToggleDomain(p, field)}
                          className="px-2 py-0.5 rounded cursor-pointer"
                          style={{
                            background: p[field] ? 'var(--color-accent-subtle)' : 'var(--color-bg-tertiary)',
                            color: p[field] ? 'var(--color-accent)' : 'var(--color-text-tertiary)',
                          }}
                        >
                          {field.replace('can_', '')}
                        </button>
                      ))}
                      <button
                        onClick={() => void handleRevokeDomain(p.domain)}
                        className="px-2 py-0.5 rounded cursor-pointer"
                        style={{ color: 'var(--color-error)' }}
                      >
                        Revoke
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}

          {tab === 'filesystem' && fsPerms && (
            <>
              <div
                className="p-3 rounded-xl flex items-start gap-2"
                style={{ background: 'var(--color-accent-subtle)', border: '1px solid var(--color-border)' }}
              >
                <AlertTriangle size={15} style={{ color: 'var(--color-accent)' }} className="shrink-0 mt-0.5" />
                <span>
                  Windows, Program Files, Boot/EFI, registry hives, and credential files are always protected and require confirmation + UAC.
                </span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                {([
                  ['read', 'Read files'],
                  ['create_write', 'Create / Write'],
                  ['rename_move', 'Rename / Move'],
                  ['execute', 'Execute (confirm)'],
                  ['delete', 'Delete (confirm)'],
                  ['ask_before_external_sensitive', 'Ask before external PII'],
                ] as const).map(([key, label]) => (
                  <button
                    key={key}
                    onClick={() => void handleToggleFs(key)}
                    className="flex items-center justify-between px-3 py-2 rounded-lg cursor-pointer"
                    style={{
                      background: fsPerms[key] ? 'var(--color-accent-subtle)' : 'var(--color-surface)',
                      border: `1px solid ${fsPerms[key] ? 'var(--color-accent)' : 'var(--color-border)'}`,
                      color: fsPerms[key] ? 'var(--color-text)' : 'var(--color-text-tertiary)',
                    }}
                  >
                    <span>{label}</span>
                    <span>{fsPerms[key] ? 'ON' : 'OFF'}</span>
                  </button>
                ))}
              </div>
              <div>
                <div className="font-medium mb-1.5" style={{ color: 'var(--color-text)' }}>
                  Authorized Folders & Drives
                </div>
                <div className="flex gap-2 mb-2">
                  <input
                    value={newRoot}
                    onChange={(e) => setNewRoot(e.target.value)}
                    placeholder="e.g. D:\Projects or C:\Users\gione\Desktop"
                    className="flex-1 px-3 py-1.5 rounded-lg outline-none"
                    style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', color: 'var(--color-text)' }}
                  />
                  <button
                    onClick={() => void handleAddRoot()}
                    className="px-3 py-1.5 rounded-lg cursor-pointer"
                    style={{ background: 'var(--color-accent)', color: 'white' }}
                  >
                    Add
                  </button>
                </div>
                <div className="space-y-1">
                  {fsPerms.authorized_roots.map((r) => (
                    <div
                      key={r}
                      className="flex items-center justify-between px-3 py-1.5 rounded-lg"
                      style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)' }}
                    >
                      <span className="font-mono text-[11px]">{r}</span>
                      <button onClick={() => void handleRemoveRoot(r)} className="cursor-pointer opacity-70 hover:opacity-100">
                        <X size={13} />
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}

          {tab === 'setup' && (
            <div className="space-y-3">
              <div className="font-medium" style={{ color: 'var(--color-text)' }}>
                First-Run OmniRoute & Auto-Routing Setup
              </div>
              <label className="block">
                <span className="block mb-1">1. OmniRoute Address</span>
                <input
                  value={omniUrl}
                  onChange={(e) => setOmniUrl(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg outline-none"
                  style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', color: 'var(--color-text)' }}
                />
              </label>
              <label className="block">
                <span className="block mb-1">2. Device API Key (stored locally, optional if backend preconfigured)</span>
                <input
                  type="password"
                  value={omniKey || settings.apiKey}
                  onChange={(e) => setOmniKey(e.target.value)}
                  placeholder="Enter device-scoped API key..."
                  className="w-full px-3 py-2 rounded-lg outline-none"
                  style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', color: 'var(--color-text)' }}
                />
              </label>
              <button
                onClick={() => void handleTestSetup()}
                disabled={busy}
                className="px-4 py-2 rounded-lg font-medium cursor-pointer"
                style={{ background: 'var(--color-accent)', color: 'white' }}
              >
                {busy ? 'Testing & discovering capabilities...' : 'Test Connectivity & Configure Auto Routing'}
              </button>
              {setupResult && (
                <div
                  className="p-3 rounded-lg flex items-center gap-2"
                  style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', color: 'var(--color-text)' }}
                >
                  <CheckCircle2 size={15} style={{ color: 'var(--color-accent)' }} />
                  <span>{setupResult}</span>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
