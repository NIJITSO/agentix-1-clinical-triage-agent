import React from 'react';
import { AlertCircle, Inbox, Loader2 } from 'lucide-react';

export const EmptyState: React.FC<{
  title: string;
  description: string;
  action?: React.ReactNode;
}> = ({ title, description, action }) => (
  <div className="panel" style={{ padding: '28px 24px', textAlign: 'left' }}>
    <div style={{ display: 'flex', alignItems: 'flex-start', gap: '12px' }}>
      <Inbox size={20} color="var(--text-muted)" style={{ marginTop: 2, flexShrink: 0 }} />
      <div>
        <div style={{ fontWeight: 600, color: 'var(--text-primary)', marginBottom: 4 }}>{title}</div>
        <div style={{ fontSize: 13, color: 'var(--text-secondary)', maxWidth: 560 }}>{description}</div>
        {action && <div style={{ marginTop: 14 }}>{action}</div>}
      </div>
    </div>
  </div>
);

export const ErrorBanner: React.FC<{
  title?: string;
  message: string;
}> = ({ title = 'Operational Error', message }) => (
  <div className="alert-banner" role="alert">
    <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 600, color: '#fca5a5' }}>
      <AlertCircle size={16} aria-hidden="true" />
      <span>{title}</span>
    </div>
    <div style={{ marginTop: 4, fontSize: 13, color: 'var(--text-primary)' }}>{message}</div>
  </div>
);

export const LoadingState: React.FC<{ label?: string }> = ({ label = 'Loading clinical data...' }) => (
  <div className="panel" style={{ padding: '20px 18px', display: 'flex', alignItems: 'center', gap: 10 }}>
    <Loader2 size={16} color="var(--accent-primary)" />
    <span className="mono" style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
      {label}
    </span>
  </div>
);
