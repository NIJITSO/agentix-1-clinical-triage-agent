import React from 'react';
import { AlertOctagon, AlertTriangle, CheckCircle2, ShieldAlert } from 'lucide-react';
import type { EscalationAlert, SafetyStatus } from '../types';
import { SafetyStatusBadge } from './ui/StatusBadge';

interface AlertPanelProps {
  safetyStatus: SafetyStatus;
  alerts: EscalationAlert[];
  errors?: string[];
}

export const AlertPanel: React.FC<AlertPanelProps> = ({ safetyStatus, alerts, errors = [] }) => {
  return (
    <section className="panel" aria-labelledby="safety-escalation-heading">
      <div className="panel-header">
        <h2 id="safety-escalation-heading" className="panel-title">
          <ShieldAlert size={15} color={alerts.length > 0 ? 'var(--status-critical)' : 'var(--accent-secondary)'} />
          Deterministic Safety & Escalation Layer (TOOL_08)
        </h2>
        <SafetyStatusBadge status={safetyStatus} />
      </div>

      <div className="panel-body stack-sm">
        {alerts.length === 0 ? (
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, color: 'var(--text-secondary)' }}>
            {safetyStatus === 'elevated_attention' ? (
              <AlertTriangle size={15} color="var(--status-warning)" />
            ) : (
              <CheckCircle2 size={15} color="var(--status-success)" />
            )}
            <span>No deterministic critical escalation alerts triggered.</span>
          </div>
        ) : (
          alerts.map((alert) => (
            <div key={alert.alert_id} className="alert-banner" role="alert">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 600, color: '#fca5a5' }}>
                  <AlertOctagon size={15} aria-hidden="true" />
                  <span>
                    [{alert.severity}] {alert.alert_type}
                  </span>
                </div>
                <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                  {alert.alert_id}
                  {alert.patient_id && alert.encounter_id
                    ? ` · ${alert.patient_id} / ${alert.encounter_id}`
                    : ''}
                </span>
              </div>

              <ul style={{ margin: '8px 0', paddingLeft: 18, fontSize: 13, color: 'var(--text-primary)' }}>
                {alert.evidence.map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>

              <div className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                RECIPIENT: {alert.recipient_role} · STATUS: {alert.notification_status} · AUDIT: {alert.audit_reference}
              </div>
            </div>
          ))
        )}

        {errors.length > 0 && (
          <div className="alert-banner warning" role="status">
            <div style={{ fontWeight: 600, fontSize: 12, color: '#fcd34d', marginBottom: 4 }}>
              Tool / Workflow Failures Disclosed ({errors.length})
            </div>
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12, color: 'var(--text-primary)' }}>
              {errors.map((err, i) => (
                <li key={i} className="mono">
                  {err}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </section>
  );
};
