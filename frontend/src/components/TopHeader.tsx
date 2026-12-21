import React, { useState } from 'react';
import { Menu, Plus, RefreshCw } from 'lucide-react';
import { getClinicianToken, setClinicianToken } from '../api/client';
import type { HealthStatus, TriageEncounterResult } from '../types';
import type { NavRoute } from './Sidebar';

interface TopHeaderProps {
  activeRoute: NavRoute;
  encounter: TriageEncounterResult | null;
  health: HealthStatus | null;
  onOpenMobileMenu: () => void;
  onRefresh: () => void;
  onNewIntake: () => void;
}

const ROUTE_TITLES: Record<NavRoute, string> = {
  dashboard: 'Overview',
  intake: 'Patient Intake',
  results: 'Triage Results',
  report: 'Clinical Reports',
  models: 'Model Stack',
  activity: 'System Activity',
};

export const TopHeader: React.FC<TopHeaderProps> = ({
  activeRoute,
  encounter,
  health,
  onOpenMobileMenu,
  onRefresh,
  onNewIntake,
}) => {
  const [token, setToken] = useState(() => getClinicianToken());
  const saveToken = () => {
    setClinicianToken(token.trim());
    onRefresh();
  };
  const reviewerId =
    encounter?.human_decision && typeof encounter.human_decision.reviewer_id === 'string'
      ? encounter.human_decision.reviewer_id
      : null;

  return (
    <header className="top-header">
      <div className="header-left">
        <button
          type="button"
          className="mobile-menu-btn"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
        >
          <Menu size={16} />
        </button>

        <div className="breadcrumb">
          <span style={{ color: 'var(--text-secondary)', fontWeight: 500 }}>Agentix_1</span>
          <span className="breadcrumb-sep">/</span>
          <span>{ROUTE_TITLES[activeRoute]}</span>
          {encounter && (
            <>
              <span className="breadcrumb-sep">/</span>
              <span className="mono" style={{ color: 'var(--accent-primary)', fontSize: 12 }}>
                {encounter.encounter_id} ({encounter.patient_id})
              </span>
            </>
          )}
        </div>
      </div>

      <div className="header-right">
        <input
          type="password"
          autoComplete="off"
          aria-label="Clinician access token"
          title="Clinician access token (AGENTIX_CLINICIAN_TOKENS)"
          className="input mono"
          style={{ width: 170, padding: '4px 8px', fontSize: 11.5 }}
          placeholder="Clinician token"
          value={token}
          onChange={(e) => setToken(e.target.value)}
          onBlur={saveToken}
          onKeyDown={(e) => {
            if (e.key === 'Enter') saveToken();
          }}
        />
        {health && <span className="env-chip">{health.demo_enabled ? 'DEMO' : 'STANDALONE WORKSTATION'}</span>}
        <span className={`env-chip ${health?.status === 'ok' ? 'accent' : ''}`}>
          API: {health?.status === 'ok' ? 'ONLINE' : 'OFFLINE'}
        </span>
        {reviewerId && <span className="env-chip">REVIEWER: {reviewerId}</span>}

        <button type="button" className="btn btn-sm" onClick={onRefresh} title="Refresh system state">
          <RefreshCw size={13} /> Sync
        </button>
        {activeRoute !== 'intake' && (
          <button type="button" className="btn btn-primary btn-sm" onClick={onNewIntake}>
            <Plus size={13} /> New Intake
          </button>
        )}
      </div>
    </header>
  );
};
