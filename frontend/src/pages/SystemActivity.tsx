import React, { useEffect, useState } from 'react';
import { Radio, RefreshCw } from 'lucide-react';
import { apiClient, getClinicianToken } from '../api/client';
import { AgentExecutionTrace } from '../components/AgentExecutionTrace';
import { AlertPanel } from '../components/AlertPanel';
import { EmptyState, ErrorBanner } from '../components/ui/FeedbackStates';
import type { AuditEvent, EscalationAlert, TriageEncounterResult } from '../types';

interface SystemActivityProps {
  encounter: TriageEncounterResult | null;
  alerts: EscalationAlert[];
  onRefresh: () => void;
  onAlertUpdated: (alert: EscalationAlert) => void;
}

export const SystemActivity: React.FC<SystemActivityProps> = ({
  encounter,
  alerts,
  onRefresh,
  onAlertUpdated,
}) => {
  const [auditEvents, setAuditEvents] = useState<AuditEvent[]>([]);
  const [wsAlerts, setWsAlerts] = useState<EscalationAlert[] | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [auditError, setAuditError] = useState<string | null>(null);
  const [auditRevision, setAuditRevision] = useState(0);
  const token = getClinicianToken();

  useEffect(() => {
    let active = true;
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/api/triage/ws/alerts${token ? `?token=${encodeURIComponent(token)}` : ''}`;
    let socket: WebSocket | null = null;

    if (!token) return;
    try {
      socket = new WebSocket(wsUrl);
      socket.onopen = () => {
        if (active) setWsConnected(true);
      };
      socket.onmessage = (event) => {
        if (!active) return;
        try {
          const parsed = JSON.parse(event.data) as { alerts?: EscalationAlert[] };
          if (Array.isArray(parsed.alerts)) {
            setWsAlerts(parsed.alerts);
          }
        } catch {
          // Ignore malformed frame
        }
      };
      socket.onclose = () => {
        if (active) setWsConnected(false);
      };
      socket.onerror = () => {
        if (active) setWsConnected(false);
      };
    } catch {
      setWsConnected(false);
    }

    const timer = window.setInterval(() => {
      if (socket?.readyState === WebSocket.OPEN) {
        socket.send('refresh');
      } else {
        void apiClient.getAlerts()
          .then((result) => { if (active) setWsAlerts(result.alerts); })
          .catch(() => { if (active) setWsAlerts(null); });
      }
    }, 5000);
    return () => {
      active = false;
      window.clearInterval(timer);
      if (socket && socket.readyState < WebSocket.CLOSING) {
        socket.close();
      }
    };
  }, [token]);

  useEffect(() => {
    if (!encounter) {
      setAuditEvents([]);
      return;
    }
    let cancelled = false;
    setAuditError(null);
    apiClient
      .getAuditTrail(encounter.encounter_id)
      .then((res) => {
        if (!cancelled) setAuditEvents(res.events);
      })
      .catch((err) => {
        if (!cancelled) {
          setAuditError(err instanceof Error ? err.message : 'Unable to fetch audit trail');
        }
      });
    return () => {
      cancelled = true;
    };
  }, [encounter, auditRevision, token]);

  const effectiveAlerts = wsAlerts ?? alerts;

  return (
    <div className="stack-md">
      <div className="page-header">
        <div>
          <h1 className="page-title">System Activity & Audit Telemetry</h1>
          <p className="page-desc">
            Real-time escalation feed, WebSocket alert stream status, tool execution trace, and audit records.
          </p>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span className={`status-badge ${wsConnected ? 'success' : 'warning'}`}>
            <Radio size={11} /> WS ALERTS: {wsConnected ? 'CONNECTED' : 'POLLING FALLBACK'}
          </span>
          <button type="button" className="btn btn-sm" onClick={onRefresh}>
            <RefreshCw size={13} /> Refresh
          </button>
        </div>
      </div>

      <AlertPanel
        safetyStatus={effectiveAlerts.length > 0 ? 'urgent_human_assessment_required' : 'routine'}
        alerts={effectiveAlerts}
        onAlertUpdated={(updated) => {
          setWsAlerts(effectiveAlerts.map((alert) => alert.audit_reference === updated.audit_reference ? updated : alert));
          setAuditRevision((revision) => revision + 1);
          onAlertUpdated(updated);
        }}
      />

      {encounter ? (
        <>
          <AgentExecutionTrace
            executionPlan={encounter.execution_plan}
            toolTrace={encounter.tool_trace}
          />

          <section className="panel" aria-labelledby="audit-log-heading">
            <div className="panel-header">
              <h2 id="audit-log-heading" className="panel-title">
                Encounter Audit Trail ({encounter.encounter_id})
              </h2>
              <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                {auditEvents.length} EVENT{auditEvents.length === 1 ? '' : 'S'}
              </span>
            </div>
            {auditError ? (
              <div className="panel-body">
                <ErrorBanner title="Audit Query Error" message={auditError} />
              </div>
            ) : auditEvents.length === 0 ? (
              <div className="panel-body" style={{ fontSize: 13, color: 'var(--text-muted)' }}>
                No audit events available for this encounter.
              </div>
            ) : (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Audit ID</th>
                      <th>Timestamp (UTC)</th>
                      <th>Actor</th>
                      <th>Event Type</th>
                      <th>Details</th>
                    </tr>
                  </thead>
                  <tbody>
                    {auditEvents.map((ev) => (
                      <tr key={ev.audit_id}>
                        <td className="mono" style={{ color: 'var(--accent-primary)' }}>{ev.audit_id}</td>
                        <td className="mono tabular" style={{ fontSize: 11.5 }}>
                          {new Date(ev.timestamp).toISOString().replace('T', ' ').slice(0, 19)}Z
                        </td>
                        <td className="mono" style={{ fontSize: 12 }}>
                          {ev.actor_id} ({ev.actor_role})
                        </td>
                        <td className="mono" style={{ fontSize: 12 }}>{ev.event_type}</td>
                        <td className="mono" style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                          {JSON.stringify(ev.details)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      ) : (
        <EmptyState
          title="No Encounter Selected for Trace Inspection"
          description="Run an intake or select an encounter from Overview to inspect its LangGraph tool trace and audit trail."
        />
      )}
    </div>
  );
};
