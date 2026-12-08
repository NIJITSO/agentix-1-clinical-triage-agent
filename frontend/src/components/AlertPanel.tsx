import React from 'react';
import { ShieldAlert } from 'lucide-react';
import type { EscalationAlert, SafetyStatus } from '../types';

interface AlertPanelProps {
  safetyStatus: SafetyStatus;
  alerts: EscalationAlert[];
  errors?: string[];
}

export const AlertPanel: React.FC<AlertPanelProps> = ({ safetyStatus, alerts, errors = [] }) => {
  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem' }}>
        <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
          <ShieldAlert size={18} /> Safety & Escalation Status
        </h3>
        <span
          className={`badge ${
            safetyStatus === 'urgent_human_assessment_required'
              ? 'badge-critical'
              : safetyStatus === 'elevated_attention'
              ? 'badge-warn'
              : 'badge-ok'
          }`}
        >
          {safetyStatus}
        </span>
      </div>

      {alerts.length === 0 ? (
        <p className="muted" style={{ margin: 0 }}>
          No deterministic critical escalation alerts triggered for this view.
        </p>
      ) : (
        alerts.map((alert) => (
          <div key={alert.alert_id} className="alert-box">
            <div style={{ display: 'flex', justifyContent: 'space-between', fontWeight: 700 }}>
              <span>
                [{alert.severity}] {alert.alert_type}
              </span>
              <span>{alert.alert_id}</span>
            </div>
            <ul style={{ margin: '0.4rem 0', paddingLeft: '1.2rem' }}>
              {alert.evidence.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
            <div className="muted" style={{ fontSize: '0.76rem' }}>
              Recipient: {alert.recipient_role} | Status: {alert.notification_status} | Audit: {alert.audit_reference}
            </div>
          </div>
        ))
      )}

      {errors.length > 0 && (
        <div style={{ marginTop: '0.75rem' }}>
          <strong style={{ color: '#991b1b', fontSize: '0.85rem' }}>Tool / Workflow Errors Reported:</strong>
          <ul style={{ margin: '0.3rem 0', paddingLeft: '1.2rem', color: '#991b1b', fontSize: '0.85rem' }}>
            {errors.map((err, i) => (
              <li key={i}>{err}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
};
