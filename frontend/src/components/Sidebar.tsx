import React from 'react';
import {
  Activity,
  Boxes,
  ClipboardPlus,
  FileText,
  LayoutGrid,
  Radio,
  ShieldCheck,
  X,
} from 'lucide-react';
import type { HealthStatus } from '../types';

export type NavRoute = 'dashboard' | 'intake' | 'results' | 'report' | 'models' | 'activity';

interface SidebarProps {
  activeRoute: NavRoute;
  onNavigate: (route: NavRoute) => void;
  health: HealthStatus | null;
  activeAlertsCount: number;
  pendingReviewsCount: number;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeRoute,
  onNavigate,
  health,
  activeAlertsCount,
  pendingReviewsCount,
  mobileOpen,
  onCloseMobile,
}) => {
  const navItems: Array<{
    id: NavRoute;
    label: string;
    icon: React.ReactNode;
    badge?: number;
    badgeCritical?: boolean;
  }> = [
    { id: 'dashboard', label: 'Overview', icon: <LayoutGrid size={15} />, badge: pendingReviewsCount || undefined },
    { id: 'intake', label: 'Patient Intake', icon: <ClipboardPlus size={15} /> },
    { id: 'results', label: 'Triage Results', icon: <Activity size={15} /> },
    { id: 'report', label: 'Clinical Reports', icon: <FileText size={15} /> },
    { id: 'models', label: 'Model Stack', icon: <Boxes size={15} /> },
    {
      id: 'activity',
      label: 'System Activity',
      icon: <Radio size={15} />,
      badge: activeAlertsCount || undefined,
      badgeCritical: activeAlertsCount > 0,
    },
  ];

  const handleSelect = (id: NavRoute) => {
    onNavigate(id);
    onCloseMobile();
  };

  return (
    <>
      <div className={`sidebar-backdrop ${mobileOpen ? 'open' : ''}`} onClick={onCloseMobile} />
      <aside className={`sidebar ${mobileOpen ? 'open' : ''}`} aria-label="Primary workstation navigation">
        <div>
          <div className="sidebar-brand">
            <div className="brand-mark" aria-hidden="true">
              <ShieldCheck size={16} />
            </div>
            <div style={{ flex: 1, minWidth: 0 }}>
              <div className="brand-title">AGENTIX_1</div>
              <div className="brand-subtitle">Clinical Triage</div>
            </div>
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={onCloseMobile}
              aria-label="Close navigation menu"
            >
              <X size={15} />
            </button>
          </div>

          <nav className="sidebar-nav">
            <div className="nav-section-label">Workstation</div>
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                className={`nav-item ${activeRoute === item.id ? 'active' : ''}`}
                onClick={() => handleSelect(item.id)}
              >
                <span className="nav-item-left">
                  {item.icon}
                  <span>{item.label}</span>
                </span>
                {item.badge !== undefined && (
                  <span className={`nav-count ${item.badgeCritical ? 'critical' : ''}`}>
                    {item.badge}
                  </span>
                )}
              </button>
            ))}
          </nav>
        </div>

        <div className="sidebar-footer">
          <div className="nav-section-label" style={{ padding: 0 }}>
            System Status
          </div>
          <div className="status-row">
            <span>
              <span className={`status-dot ${health?.status === 'ok' ? 'ok' : 'err'}`} />
              Orchestrator API
            </span>
            <span className="mono">{health?.status === 'ok' ? 'ONLINE' : 'UNREACHABLE'}</span>
          </div>
          <div className="status-row">
            <span>Reasoning Mode</span>
            <span className="mono">{health?.llm_mode ?? 'unknown'}</span>
          </div>
          <div className="status-row">
            <span>Tool Link</span>
            <span className="mono">{health?.mcp_enabled ? 'MCP' : 'DIRECT'}</span>
          </div>
          <div className="status-row">
            <span>Protocol Chunks</span>
            <span className="mono tabular">{health?.indexed_protocol_chunks ?? '—'}</span>
          </div>
          <div className="prototype-note">
            Prototype decision-support only. Human clinician validation required for every encounter.
          </div>
        </div>
      </aside>
    </>
  );
};
